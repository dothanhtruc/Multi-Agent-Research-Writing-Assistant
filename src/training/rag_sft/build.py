"""M6c — dựng dữ liệu SFT dạng RAG từ phần train của Vietnamese_RAG. Chỉ chạy ở máy local.

    records (train) → bỏ đoạn thuộc bộ dev/test → ngữ cảnh → render bằng chính Writer → câu trả lời mục tiêu

| Loại                 | Ngữ cảnh `given` (như bộ eval)                 | Ngữ cảnh `retrieved` (retriever M2)            |
|----------------------|------------------------------------------------|------------------------------------------------|
| expert               | mọi claim; một nửa thêm 1–2 claim của câu khác  | –                                              |
| bkai, legal, viquad  | gold + 2–4 đoạn nhiễu (luật của eval/eval_set)  | 5 chunk đầu                                    |
| missing (từ chối)    | bỏ đoạn gold, các đoạn còn lại không có đáp án  | 5 chunk đầu sau khi bỏ chunk của gold/có đáp án |
| adversarial (từ chối)| câu is_impossible, đã đọc tay (review.py)       | 5 chunk đầu                                    |

- Prompt = đúng cặp system + user mà `Writer.run` gửi (fit_and_render: cùng đánh số, cùng cắt ngân sách).
- Mọi ngữ cảnh được xáo theo seed. Riêng `retrieved` khác lúc chạy ở điểm này: giữ thứ tự hạng thì 70–83% trích dẫn đầu
  tiên là [1], model dễ học mẹo "luôn trích [1]".
- Mỗi câu hỏi dùng tối đa một lần cho nhóm trả lời và một lần cho `missing` (cặp đối chiếu: có đoạn gold → trả lời,
  bỏ đoạn gold → từ chối).
- `holdout` (chọn checkpoint bằng eval loss) lấy từ train, chọn trước, không chung nhóm đoạn (group_key M1) với `train`.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from agents.common import REFUSAL_TEXT, bigram_coverage, syllables
from agents.writer import Writer
from core.config import Config
from core.llm import FakeLLM
from core.schemas import Passage, Query
from data.schemas import RagRecord
from data.vietnamese_rag import group_key
from eval.eval_set import (GOLD_OVERLAP_MIN, MISSING_OVERLAP_MAX, SUBTYPE_BY_NAME, candidates, contains_answer,
                           load_eval_set)
from training.rag_sft.review import EXCLUDED
from training.rag_sft.targets import cite_answer, cite_viquad, source_passage_id, usable_answer

DATASET = "m6c_rag_sft"
RETRIEVE_K = 10            # lấy dư để còn đủ top_k sau khi bỏ chunk thuộc dev/test
LEGAL_RETRIEVED_MIN = 0.5  # LegalRAG với retriever: đáp án phải khớp gold rõ hơn (nhãn nhiễu, mục 6.7)
CITE_MIN_GIVEN = 0.4
CITE_MIN_RETRIEVED = 0.5
MIN_MISSING_CHUNKS = 4
DISTRACTOR_MIN_CHARS = 40  # claim lạ thêm vào ngữ cảnh expert (= MIN_CLAIM_CHARS của bộ eval)

# (loại, ngữ cảnh) → (số mẫu train, số mẫu holdout). Tổng 2.600 + 150, ~28% là từ chối. Đề xuất ban đầu là 300 mẫu
# adversarial; sau khi đọc tay chỉ còn 203/448 câu dùng được nên phần thiếu chuyển sang missing, giữ nguyên tổng từ chối. legal/retrieved bớt 30 (nhiều câu chung một đoạn
# gold nên không đủ câu ngoài holdout), chuyển sang bkai/retrieved.
QUOTAS: dict[tuple[str, str], tuple[int, int]] = {
    ("expert", "given"): (380, 16),
    ("bkai", "given"): (200, 12),
    ("bkai", "retrieved"): (330, 18),
    ("legal", "given"): (150, 9),
    ("legal", "retrieved"): (270, 18),
    ("viquad", "given"): (250, 15),
    ("viquad", "retrieved"): (300, 18),
    ("missing", "given"): (340, 20),
    ("missing", "retrieved"): (215, 14),
    ("adversarial", "given"): (85, 5),
    ("adversarial", "retrieved"): (80, 5),
}
REFUSALS = ("missing", "missing_bkai", "missing_legal", "adversarial")  # hai loại giữa chỉ có ở bản 2 (v2.py)
SUBSET_OF = {"expert": "expert", "bkai": "BKAI_RAG", "legal": "LegalRAG", "viquad": "viQuAD", "missing": "viQuAD",
             "missing_bkai": "BKAI_RAG", "missing_legal": "LegalRAG", "adversarial": "viQuAD"}
GIVEN_RULE = {"expert": "integration_expert", "bkai": "noise_bkai", "legal": "noise_legal", "viquad": "noise_viquad",
              "missing": "refusal_missing", "missing_bkai": "refusal_missing", "missing_legal": "refusal_missing", "adversarial": "refusal_adversarial"}


@dataclass
class Sample:
    """Một mẫu SFT. `instruction`/`input`/`output` theo khuôn bản ghi của training.sft_data (lượt user = instruction)."""

    id: str
    kind: str
    mode: str
    query_id: str
    question: str
    system: str
    instruction: str
    output: str
    passages: list[Passage]          # đúng danh sách truyền cho Writer
    n_tokens: int = 0
    group: str = field(default="", repr=False)

    def to_record(self) -> dict[str, Any]:
        return {"id": self.id, "instruction": self.instruction, "input": "", "output": self.output, "kind": self.kind,
                "mode": self.mode, "query_id": self.query_id, "n_tokens": self.n_tokens}

    def to_context(self) -> dict[str, Any]:
        """Sidecar để test render lại bằng Writer; không đưa lên Colab."""
        return {"id": self.id, "query_id": self.query_id, "question": self.question,
                "passages": [{"id": p.id, "text": p.text, "source": p.source, "metadata": p.metadata}
                             for p in self.passages]}


# ---------------------------------------------------------------- chống rò rỉ


def eval_passage_ids(paths: Iterable[str | Path]) -> frozenset[str]:
    """Id mọi đoạn trong ngữ cảnh cho sẵn (và đoạn gold đã bỏ) của các bộ eval dev/test."""
    out: set[str] = set()
    for path in paths:
        for item in load_eval_set(path)[1]:
            out |= {*item.passage_ids, *item.removed_ids, *item.gold_ids}
    return frozenset(out)


def drop_passages(rec: RagRecord, banned: frozenset[str]) -> RagRecord | None:
    """Bỏ đoạn thuộc bộ eval khỏi bản ghi. None nếu đoạn đầu (gold/chủ đề) bị cấm, hoặc expert mất một claim."""
    if rec.passages[0].id in banned:
        return None
    kept = [p for p in rec.passages if p.id not in banned]
    if len(kept) == len(rec.passages):
        return rec
    if rec.subset == "expert":
        return None
    return rec.model_copy(update={"passages": kept,
                                  "gold_passage_ids": [g for g in rec.gold_passage_ids if g not in banned]})


# ---------------------------------------------------------------- truy xuất (một lần, lưu lại)


def needs_retrieval(rec: RagRecord) -> bool:
    if rec.subset == "expert":
        return False
    return rec.subset != "LegalRAG" or bigram_coverage(rec.answer, rec.passages[0].text) >= LEGAL_RETRIEVED_MIN


def visible_hits(hits: Sequence[Passage], banned: frozenset[str]) -> list[Passage]:
    return [h for h in hits if source_passage_id(h) not in banned]


# ---------------------------------------------------------------- ngữ cảnh


Context = tuple[RagRecord, list[Passage]]


def _shuffled(passages: Sequence[Passage], seed: int, key: str) -> list[Passage]:
    out = list(passages)
    random.Random(f"{seed}:m6c:{key}").shuffle(out)
    return out


def given_contexts(kind: str, records: Sequence[RagRecord], cfg: Config) -> Iterator[Context]:
    rule = replace(SUBTYPE_BY_NAME[GIVEN_RULE[kind]], subset=SUBSET_OF[kind])
    for rec, (ctx, _) in candidates(rule, records, cfg):
        yield rec, [Passage(id=p.id, text=p.text, source=rec.source) for p in ctx]


def add_foreign_claims(contexts: Sequence[Context], seed: int, share: float = 0.5) -> list[Context]:
    """Một nửa (share) số câu expert: thêm 1–2 claim của câu khác, ưu tiên cùng lĩnh vực, để model phải chọn đoạn liên quan."""
    by_field: dict[str, list[tuple[str, Passage]]] = defaultdict(list)
    for rec, ctx in contexts:
        by_field[rec.metadata.get("field", "")] += [(rec.id, p) for p in ctx if len(p.text) >= DISTRACTOR_MIN_CHARS]
    everything = [x for f in sorted(by_field) for x in by_field[f]]
    out = []
    for rec, ctx in contexts:
        rng = random.Random(f"{seed}:m6c:foreign:{rec.id}")
        if rng.random() < share:
            pool = [p for q, p in by_field[rec.metadata.get("field", "")] if q != rec.id]
            pool = pool if len(pool) >= 10 else [p for q, p in everything if q != rec.id]
            have = {p.id for p in ctx}
            ctx = ctx + [p for p in rng.sample(pool, rng.choice((1, 2))) if p.id not in have]
        out.append((rec, ctx))
    return out


def retrieved_contexts(kind: str, records: Sequence[RagRecord], hits: Mapping[str, Sequence[Passage]],
                       banned: frozenset[str], cfg: Config) -> Iterator[Context]:
    k = cfg.retriever.top_k
    for rec in records:
        if rec.subset != SUBSET_OF[kind] or rec.answerable == (kind == "adversarial") or not needs_retrieval(rec):
            continue
        found = visible_hits(hits[rec.id], banned)
        if kind.startswith("missing"):
            gold = rec.passages[0]
            if len(syllables(rec.answer)) < 2 or bigram_coverage(rec.answer, gold.text) < GOLD_OVERLAP_MIN:
                continue
            found = [h for h in found if source_passage_id(h) != gold.id and not contains_answer(rec.answer, h.text)
                     and bigram_coverage(rec.answer, h.text) < MISSING_OVERLAP_MAX]
            if len(found) < MIN_MISSING_CHUNKS:
                continue
        yield rec, list(found[:k])


# ---------------------------------------------------------------- render + mục tiêu


def make_target(kind: str, mode: str, rec: RagRecord, shown: Sequence[Passage]) -> str | None:
    """Câu trả lời mục tiêu, trích theo các đoạn Writer thật sự đưa vào prompt (`shown`). None → bỏ mẫu."""
    if kind in REFUSALS:
        return REFUSAL_TEXT
    if kind == "viquad":
        return cite_viquad(rec, shown)
    if not usable_answer(rec.answer, by_chatbot=kind == "expert"):
        return None
    gold = frozenset() if kind == "expert" else frozenset({rec.passages[0].id})
    return cite_answer(rec.answer, shown, CITE_MIN_GIVEN if mode == "given" else CITE_MIN_RETRIEVED, gold)


def covers_all_claims(rec: RagRecord) -> bool:
    """expert: đáp án phải nêu đủ mọi claim, nếu không thì mẫu dạy model bỏ sót ý."""
    return all(bigram_coverage(p.text, rec.answer) >= 0.5 for p in rec.passages)


def make_sample(writer: Writer, kind: str, mode: str, rec: RagRecord, ctx: Sequence[Passage], seed: int) -> Sample | None:
    ctx = _shuffled(ctx, seed, f"{kind}:{mode}:{rec.id}")
    prompt, shown = writer.fit_and_render(writer.tpl, ctx, {}, question=rec.question.strip(), refusal=REFUSAL_TEXT)
    output = make_target(kind, mode, rec, shown)
    if output is None:
        return None
    return Sample(id=f"{rec.id}-{kind}-{mode}", kind=kind, mode=mode, query_id=rec.id, question=rec.question,
                  system=prompt.system, instruction=prompt.user, output=output, passages=ctx, group=group_key(rec))


# ---------------------------------------------------------------- chọn mẫu


def build_pools(records: Sequence[RagRecord], hits: Mapping[str, Sequence[Passage]], banned: frozenset[str],
                cfg: Config, seed: int, excluded: Mapping[str, str] = EXCLUDED) -> dict[tuple[str, str], list[Sample]]:
    """Mọi mẫu hợp lệ của từng (loại, ngữ cảnh), theo thứ tự xáo bằng seed. Chưa lọc độ dài token."""
    clean = sorted((c for r in records if (c := drop_passages(r, banned)) is not None), key=lambda r: r.id)
    writer = Writer(FakeLLM(), cfg=cfg)
    pools = {}
    for kind, mode in QUOTAS:
        if mode == "given":
            contexts = list(given_contexts(kind, clean, cfg))
            if kind == "expert":
                contexts = add_foreign_claims([c for c in contexts if covers_all_claims(c[0])], seed)
        else:
            contexts = list(retrieved_contexts(kind, clean, hits, banned, cfg))
        if kind == "adversarial":
            contexts = [c for c in contexts if c[0].id not in excluded]
        samples = [s for rec, ctx in contexts if (s := make_sample(writer, kind, mode, rec, ctx, seed)) is not None]
        random.Random(f"{seed}:m6c:pool:{kind}:{mode}").shuffle(samples)
        pools[kind, mode] = samples
    return pools


def select(pools: Mapping[tuple[str, str], Sequence[Sample]],
           quotas: Mapping[tuple[str, str], tuple[int, int]] | None = None) -> dict[str, list[Sample]]:
    """holdout chọn trước, rồi train bỏ mọi nhóm đoạn của holdout. Trong mỗi loại, một câu hỏi chỉ dùng một lần
    (missing tính riêng với nhóm trả lời). Thiếu mẫu thì báo lỗi, không âm thầm lấy ít hơn."""
    quotas = QUOTAS if quotas is None else quotas
    out: dict[str, list[Sample]] = {"train": [], "holdout": []}
    used: set[tuple[str, str]] = set()
    held: set[str] = set()
    for split, idx in (("holdout", 1), ("train", 0)):
        # given trước: ứng viên ít hơn retrieved
        for key in sorted(quotas, key=lambda k: (k[1] != "given", list(quotas).index(k))):
            need, picked = quotas[key][idx], []
            for s in pools[key]:
                if len(picked) == need:
                    break
                if (s.kind, s.query_id) in used or (split == "train" and s.group in held):
                    continue
                used.add((s.kind, s.query_id))
                picked.append(s)
            if len(picked) < need:
                raise ValueError(f"{split} {key}: chỉ có {len(picked)}/{need} mẫu (ứng viên {len(pools[key])})")
            out[split] += picked
        if split == "holdout":
            held = {s.group for s in out["holdout"]}
    return {k: sorted(v, key=lambda s: s.id) for k, v in out.items()}


def apply_token_limit(pools: Mapping[tuple[str, str], list[Sample]], count: Callable[[list[Sample]], list[int]],
                      max_len: int) -> tuple[dict[tuple[str, str], list[Sample]], dict[str, int]]:
    """Ghi n_tokens và bỏ (không cắt) mẫu dài hơn max_len. Trả về (pools còn lại, số mẫu bỏ theo loại)."""
    kept, dropped = {}, {}
    for key, samples in pools.items():
        for s, n in zip(samples, count(samples)):
            s.n_tokens = n
        kept[key] = [s for s in samples if s.n_tokens <= max_len]
        dropped["/".join(key)] = len(samples) - len(kept[key])
    return kept, dropped


# ---------------------------------------------------------------- file truy xuất


def hits_fingerprint(hits: Mapping[str, Sequence[Passage]]) -> str:
    raw = json.dumps({q: [h.id for h in hs] for q, hs in hits.items()}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def write_hits(path: Path, hits: Mapping[str, Sequence[Passage]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for q in sorted(hits):
            f.write(json.dumps({"id": q, "hits": [h.model_dump(mode="json") for h in hits[q]]}, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_hits(path: Path) -> dict[str, list[Passage]]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["id"]: [Passage.model_validate(h) for h in r["hits"]] for r in rows}


def composition(samples: Sequence[Sample]) -> dict[str, int]:
    return dict(sorted(Counter(f"{s.kind}/{s.mode}" for s in samples).items()))


def context_query(row: Mapping[str, Any]) -> tuple[Query, list[Passage]]:
    """Dòng của contexts.jsonl → đúng tham số của Writer.run."""
    return Query(id=row["query_id"], text=row["question"]), [Passage.model_validate(p) for p in row["passages"]]
