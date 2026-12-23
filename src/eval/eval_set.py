"""Bộ eval M6: 100 câu tiếng Việt, 3 nhóm năng lực theo khuôn AITeamVN/EvalRAGData, câu hỏi và ngữ cảnh lấy
từ phần test của sailor2/Vietnamese_RAG (docs/design-decisions.md mục 10).

| Nhóm        | Loại con             | Nguồn và quy tắc                                                           | Số câu |
|-------------|----------------------|-----------------------------------------------------------------------------|-------:|
| refusal     | refusal_adversarial  | viQuAD is_impossible (câu hỏi đánh lừa), đã kiểm tay                         | 17 |
| refusal     | refusal_missing      | viQuAD trả lời được, BỎ đoạn gold; các đoạn còn lại cùng bài không có đáp án | 16 |
| noise       | noise_viquad         | viQuAD trả lời được, đáp án chỉ có ở gold, nhiễu cùng bài                    | 12 |
| noise       | noise_bkai           | BKAI_RAG, nhiễu là tin tức khác                                              | 11 |
| noise       | noise_legal          | LegalRAG có overlap(đáp án, gold) ≥ 0,3 (mục 6.7), nhiễu là điều luật khác   | 11 |
| integration | integration_expert   | expert có 3–6 claim, claim nào cũng ≥ 40 ký tự; ý chính = các claim           | 33 |

Quy tắc chung:
- Mỗi câu một "nhóm" của M1 (đoạn đầu tiên; expert: chính câu đó): không có hai câu cùng một đoạn văn gốc.
  Chọn theo thứ tự bảng trên (loại hẹp chọn trước).
- Trong mỗi loại con: lọc theo quy tắc → sắp theo id → xáo bằng random.Random("<seed>:m6:<loại con>") → lấy lần
  lượt, bỏ câu trong danh sách loại tay (eval/review.py) và câu trùng nhóm, tới khi đủ.
- Ngữ cảnh cho sẵn vừa ngân sách agents.max_passage_tokens ngay từ lúc dựng (pipeline không phải cắt), rồi xáo
  bằng random.Random("<seed>:<id câu>") như M3/M4 (mục 8.10); vị trí gold được ghi lại.
- Nhãn (đáp án, gold, nhóm) chỉ nằm trong EvalItem; input của pipeline chỉ có Query + Passage.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from agents.common import bigram_coverage, estimate_tokens, fit_passages, normalize_for_match
from core.config import Config
from core.schemas import Passage, Query
from data.schemas import RagPassage, RagRecord
from data.vietnamese_rag import group_key
from pipeline.batch import PipelineInput, write_inputs

Group = Literal["noise", "refusal", "integration"]
Mode = Literal["given", "retrieved", "closedbook"]
MODES: tuple[str, ...] = ("given", "retrieved", "closedbook")
GROUPS: tuple[str, ...] = ("noise", "refusal", "integration")
GROUP_LABELS = {
    "noise": "chống nhiễu",
    "refusal": "từ chối khi thiếu thông tin",
    "integration": "tích hợp nhiều tài liệu",
}

GOLD_OVERLAP_MIN = 0.3      # đoạn gold thật sự chứa đáp án (mục 6.7)
NOISE_OVERLAP_MAX = 0.3     # đoạn nhiễu không chứa đáp án
MISSING_OVERLAP_MAX = 0.1   # thiếu tài liệu: các đoạn còn lại gần như không có chữ nào của đáp án
MIN_DISTRACTORS = 2
MAX_DISTRACTORS = 4
MIN_CLAIMS, MAX_CLAIMS = 3, 6
MIN_CLAIM_CHARS = 40        # claim ngắn hơn là tiêu đề/mảnh câu ("Thay đổi dung môi", ".")


class KeyPoint(BaseModel):
    id: str
    text: str


class EvalItem(BaseModel):
    """Một câu của bộ eval. id = id câu trong Vietnamese_RAG (mỗi câu dùng một lần)."""

    id: str
    group: Group
    subtype: str
    source: str
    question: str
    reference: str = ""                                       # chống nhiễu: đáp án tham chiếu
    key_points: list[KeyPoint] = Field(default_factory=list)  # tích hợp: ý chính = claim, thứ tự của dataset
    plausible_answer: str = ""                                # đối kháng: đáp án gần đúng (sai) có trong tài liệu
    hidden_answer: str = ""                                   # thiếu tài liệu: đáp án thật, nằm ở đoạn đã bỏ
    removed_ids: list[str] = Field(default_factory=list)      # thiếu tài liệu: đoạn gold đã bỏ
    passage_ids: list[str]                                    # ngữ cảnh cho sẵn, đúng thứ tự đưa cho model
    gold_ids: list[str] = Field(default_factory=list)
    gold_positions: list[int] = Field(default_factory=list)   # vị trí (1-based) của gold trong passage_ids
    est_tokens: int                                           # ước lượng token của ngữ cảnh cho sẵn
    modes: list[Mode]


# ---------------------------------------------------------------- dựng ngữ cảnh


def context_cost(passages: Sequence[RagPassage | Passage], chars_per_token: float) -> int:
    """Token ước lượng khi đánh số [1..n] như format_passages/fit_passages của M3."""
    return sum(estimate_tokens(f"[{k}] {p.text.strip()}\n\n", chars_per_token)
               for k, p in enumerate(passages, start=1))


def fill_context(first: Sequence[RagPassage], rest: Iterable[RagPassage], cfg: Config,
                 max_extra: int) -> list[RagPassage]:
    """first luôn có; thêm lần lượt các đoạn của rest (thứ tự gốc) nếu còn vừa ngân sách, tối đa max_extra đoạn."""
    out = list(first)
    budget, cpt = cfg.agents.max_passage_tokens, cfg.agents.chars_per_token
    if context_cost(out, cpt) > budget:
        return out
    for p in rest:
        if len(out) - len(first) >= max_extra:
            break
        if context_cost([*out, p], cpt) <= budget:
            out.append(p)
    return out


def contains_answer(answer: str, text: str) -> bool:
    """Đáp án (đã chuẩn hoá) có nằm nguyên văn trong text không, theo ranh giới từ."""
    a = normalize_for_match(answer)
    return bool(a) and f" {a} " in f" {normalize_for_match(text)} "


def answer_absent(answer: str, passages: Iterable[RagPassage], max_overlap: float) -> bool:
    """Không đoạn nào chứa nguyên văn đáp án, và overlap bigram của đáp án với từng đoạn < max_overlap."""
    return all(not contains_answer(answer, p.text) and bigram_coverage(answer, p.text) < max_overlap
               for p in passages)


Built = tuple[list[RagPassage], list[str]]  # (ngữ cảnh trước khi xáo, id gold)


def _noise(rec: RagRecord, cfg: Config) -> Built | None:
    if not rec.answerable:
        return None
    gold, distractors = rec.passages[0], rec.passages[1:]
    if bigram_coverage(rec.answer, gold.text) < GOLD_OVERLAP_MIN:
        return None
    if not answer_absent(rec.answer, distractors, NOISE_OVERLAP_MAX):
        return None
    ctx = fill_context([gold], distractors, cfg, MAX_DISTRACTORS)
    if len(ctx) - 1 < MIN_DISTRACTORS or context_cost(ctx, cfg.agents.chars_per_token) > cfg.agents.max_passage_tokens:
        return None
    return ctx, [gold.id]


def _adversarial(rec: RagRecord, cfg: Config) -> Built | None:
    if rec.answerable or not rec.metadata.get("plausible_answers"):
        return None
    ctx = fill_context([rec.passages[0]], rec.passages[1:], cfg, MAX_DISTRACTORS)
    if len(ctx) < 1 + MIN_DISTRACTORS or context_cost(ctx, cfg.agents.chars_per_token) > cfg.agents.max_passage_tokens:
        return None
    return ctx, []


def _missing(rec: RagRecord, cfg: Config) -> Built | None:
    if not rec.answerable:
        return None
    gold, rest = rec.passages[0], rec.passages[1:]
    if bigram_coverage(rec.answer, gold.text) < GOLD_OVERLAP_MIN:  # đáp án thật sự nằm ở đoạn bị bỏ
        return None
    if not answer_absent(rec.answer, rest, MISSING_OVERLAP_MAX):
        return None
    ctx = fill_context([], rest, cfg, MAX_DISTRACTORS)
    return (ctx, []) if len(ctx) >= MIN_DISTRACTORS else None


def _integration(rec: RagRecord, cfg: Config) -> Built | None:
    ps = rec.passages
    if not MIN_CLAIMS <= len(ps) <= MAX_CLAIMS or any(len(p.text) < MIN_CLAIM_CHARS for p in ps):
        return None
    if context_cost(ps, cfg.agents.chars_per_token) > cfg.agents.max_passage_tokens:
        return None
    return list(ps), [p.id for p in ps]


@dataclass(frozen=True)
class Subtype:
    name: str
    group: Group
    subset: str
    n: int
    modes: tuple[Mode, ...]
    build: Callable[[RagRecord, Config], Built | None]
    description: str


# Thứ tự = thứ tự chọn (loại hẹp trước, vì một đoạn văn gốc chỉ dùng cho một câu).
SUBTYPES: tuple[Subtype, ...] = (
    Subtype("refusal_adversarial", "refusal", "viQuAD", 17, ("given", "retrieved"), _adversarial,
            "viQuAD is_impossible: câu hỏi đổi đối tượng/vai/phủ định so với đoạn văn; ngữ cảnh = đoạn văn đó "
            "+ các đoạn cùng bài. Đã kiểm tay, loại nhãn gượng"),
    Subtype("refusal_missing", "refusal", "viQuAD", 16, ("given",), _missing,
            "viQuAD trả lời được, bỏ đoạn gold; ngữ cảnh = 2–3 đoạn cùng bài không chứa đáp án "
            f"(không có nguyên văn, overlap < {MISSING_OVERLAP_MAX}). Chỉ chạy với ngữ cảnh cho sẵn"),
    Subtype("noise_viquad", "noise", "viQuAD", 12, ("given", "retrieved", "closedbook"), _noise,
            f"viQuAD trả lời được; gold + 2–3 đoạn nhiễu cùng bài, đoạn nhiễu không chứa đáp án "
            f"(không có nguyên văn, overlap < {NOISE_OVERLAP_MAX})"),
    Subtype("noise_bkai", "noise", "BKAI_RAG", 11, ("given", "retrieved", "closedbook"), _noise,
            f"BKAI_RAG, overlap(đáp án, gold) ≥ {GOLD_OVERLAP_MIN}; gold + 2–4 tin tức khác, thêm theo thứ tự gốc "
            "tới khi đầy ngân sách"),
    Subtype("noise_legal", "noise", "LegalRAG", 11, ("given", "retrieved", "closedbook"), _noise,
            f"LegalRAG, overlap(đáp án, gold) ≥ {GOLD_OVERLAP_MIN} (nhãn gold đáng tin, mục 6.7); gold + 2–4 "
            "điều luật khác"),
    Subtype("integration_expert", "integration", "expert", 33, ("given", "retrieved", "closedbook"), _integration,
            f"expert có {MIN_CLAIMS}–{MAX_CLAIMS} claim, claim nào cũng ≥ {MIN_CLAIM_CHARS} ký tự; ngữ cảnh = mọi "
            "claim; ý chính để chấm = các claim"),
)
SUBTYPE_BY_NAME = {s.name: s for s in SUBTYPES}


# ---------------------------------------------------------------- chọn câu


@dataclass
class PoolStats:
    candidates: int = 0        # qua quy tắc lọc
    distinct_groups: int = 0   # số đoạn văn gốc khác nhau trong số đó
    excluded_seen: int = 0     # bị loại tay khi duyệt theo thứ tự xáo
    skipped_used: int = 0      # bỏ qua vì đoạn văn gốc đã dùng cho câu khác


def candidates(st: Subtype, records: Iterable[RagRecord], cfg: Config) -> list[tuple[RagRecord, Built]]:
    out = []
    for rec in sorted((r for r in records if r.subset == st.subset), key=lambda r: r.id):
        built = st.build(rec, cfg)
        if built is not None:
            out.append((rec, built))
    return out


def make_item(st: Subtype, rec: RagRecord, built: Built, cfg: Config, seed: int) -> EvalItem:
    ctx, gold_ids = built
    ctx = list(ctx)
    random.Random(f"{seed}:{rec.id}").shuffle(ctx)
    # pipeline cắt ngữ cảnh cho sẵn bằng đúng hàm này: phải không cắt, không bỏ gì
    shown, info = fit_passages([Passage(id=p.id, text=p.text, source=rec.source) for p in ctx],
                               cfg.agents.max_passage_tokens, cfg.agents.chars_per_token)
    if info["truncated"] or info["dropped"] or len(shown) != len(ctx):
        raise AssertionError(f"{rec.id}: ngữ cảnh không vừa ngân sách: {info}")
    item: dict[str, Any] = dict(
        id=rec.id, group=st.group, subtype=st.name, source=rec.source, question=rec.question,
        passage_ids=[p.id for p in ctx], gold_ids=list(gold_ids),
        gold_positions=[k for k, p in enumerate(ctx, start=1) if p.id in set(gold_ids)],
        est_tokens=context_cost(ctx, cfg.agents.chars_per_token), modes=list(st.modes),
    )
    if st.group == "noise":
        item["reference"] = rec.answer
    elif st.group == "integration":
        item["key_points"] = [KeyPoint(id=p.id, text=p.text) for p in rec.passages]
    elif st.name == "refusal_adversarial":
        item["plausible_answer"] = rec.metadata["plausible_answers"][0]
    else:
        item["hidden_answer"] = rec.answer
        item["removed_ids"] = [rec.passages[0].id]
    return EvalItem(**item)


def select_items(
    records: Sequence[RagRecord],
    cfg: Config,
    *,
    counts: dict[str, int] | None = None,
    excluded: dict[str, str] | None = None,
    seed: int | None = None,
) -> tuple[list[EvalItem], dict[str, PoolStats]]:
    """Chọn câu theo SUBTYPES. counts ghi đè số câu từng loại con (vd. bộ val nhỏ); excluded = {id: lý do}."""
    from eval.review import EXCLUDED

    seed = cfg.seed if seed is None else seed
    excluded = EXCLUDED if excluded is None else excluded
    counts = {s.name: s.n for s in SUBTYPES} if counts is None else counts
    used: set[str] = set()
    items: list[EvalItem] = []
    stats: dict[str, PoolStats] = {}
    for st in SUBTYPES:
        n = counts.get(st.name, 0)
        pool = candidates(st, records, cfg)
        ps = stats[st.name] = PoolStats(candidates=len(pool), distinct_groups=len({group_key(r) for r, _ in pool}))
        if n <= 0:
            continue
        random.Random(f"{seed}:m6:{st.name}").shuffle(pool)
        picked: list[EvalItem] = []
        for rec, built in pool:
            if len(picked) == n:
                break
            if rec.id in excluded:
                ps.excluded_seen += 1
                continue
            if group_key(rec) in used:
                ps.skipped_used += 1
                continue
            picked.append(make_item(st, rec, built, cfg, seed))
            used.add(group_key(rec))
        if len(picked) < n:
            raise ValueError(f"{st.name}: chỉ chọn được {len(picked)}/{n} câu (ứng viên {len(pool)})")
        items.extend(sorted(picked, key=lambda it: it.id))
    return items, stats


# ---------------------------------------------------------------- fingerprint, file


def fingerprint(items: Sequence[EvalItem]) -> str:
    """sha256 của JSON chuẩn hoá (sort_keys) của mọi câu: id, nhóm, câu hỏi, tham chiếu, id passages theo thứ tự
    (id = sha1 nội dung, nên cũng khoá cả text), vị trí gold."""
    data = [it.model_dump(mode="json") for it in items]
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def eval_set_doc(items: Sequence[EvalItem], stats: dict[str, PoolStats], *, split: str, seed: int,
                 cfg: Config, excluded: dict[str, str], revision: str | None) -> dict[str, Any]:
    from collections import Counter

    return {
        "description": "Bộ eval M6 (scripts/m6_build_eval_set.py). Nhãn chỉ nằm ở đây, không đưa vào input "
                       "của pipeline. Không có text passages: dựng lại từ data/processed bằng script.",
        "split": split,
        "seed": seed,
        "dataset": {"repo_id": "sailor2/Vietnamese_RAG", "revision": revision},
        "budget_tokens": cfg.agents.max_passage_tokens,
        "chars_per_token": cfg.agents.chars_per_token,
        "fingerprint": fingerprint(items),
        "counts": dict(Counter(it.group for it in items)),
        "subtypes": {
            st.name: {"group": st.group, "subset": st.subset, "n": sum(it.subtype == st.name for it in items),
                      "modes": list(st.modes), "description": st.description, **vars(stats[st.name])}
            for st in SUBTYPES
        },
        "excluded": {k: excluded[k] for k in sorted(excluded)},
        "items": [it.model_dump(mode="json") for it in items],
    }


def load_eval_set(path: str | Path) -> tuple[dict[str, Any], list[EvalItem]]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    items = [EvalItem.model_validate(x) for x in doc["items"]]
    if fingerprint(items) != doc["fingerprint"]:
        raise ValueError(f"{path}: fingerprint không khớp nội dung (file bị sửa tay?)")
    return doc, items


# ---------------------------------------------------------------- input cho pipeline


def item_query(item: EvalItem, rec: RagRecord, split: str) -> Query:
    q = rec.to_query()  # không mang đáp án/gold/nhóm
    q.metadata.update(split=split, eval_set="m6")
    return q


def build_inputs(items: Sequence[EvalItem], records: dict[str, RagRecord], mode: str,
                 split: str) -> list[PipelineInput]:
    """given: Query + passages đã xáo; retrieved/closedbook: chỉ Query (các câu có chế độ đó)."""
    out = []
    for it in items:
        if mode not in it.modes:
            continue
        rec = records[it.id]
        query = item_query(it, rec, split)
        if mode != "given":
            out.append(PipelineInput(query=query))
            continue
        texts = {p.id: p.text for p in rec.passages}
        out.append(PipelineInput(query=query, passages=[Passage(id=i, text=texts[i], source=rec.source)
                                                        for i in it.passage_ids]))
    return out


def write_mode_inputs(items: Sequence[EvalItem], records: dict[str, RagRecord], split: str,
                      inputs_dir: Path, eval_fingerprint: str) -> dict[str, int]:
    """Ghi <inputs_dir>/<chế độ>.jsonl + meta.json (fingerprint bộ câu để m6_generate kiểm tra)."""
    inputs_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for mode in MODES:
        inputs = build_inputs(items, records, mode, split)
        write_inputs(inputs_dir / f"{mode}.jsonl", inputs)
        counts[mode] = len(inputs)
    (inputs_dir / "meta.json").write_text(
        json.dumps({"eval_fingerprint": eval_fingerprint, "split": split, "counts": counts}, indent=2),
        encoding="utf-8")
    return counts
