"""Chọn ví dụ tay cho M3 (chạy từng agent riêng), tái lập được theo seed.

Chỉ lấy câu hỏi từ split train của Vietnamese_RAG (val để dành cho M4, test cho M6). Phủ 3 nhóm
năng lực của bộ eval:
    chong_nhieu  chống nhiễu: đoạn gold lẫn trong các đoạn nhiễu của chính câu hỏi đó
    tu_choi      từ chối khi thiếu thông tin: câu viQuAD không trả lời được, hoặc câu đã bỏ đoạn gold
    tich_hop     tích hợp nhiều tài liệu: câu expert có nhiều đoạn gold (có một câu thêm đoạn nhiễu)

Passages lấy từ dữ liệu (không qua retrieve) và xáo bằng random.Random("<seed>:<id ví dụ>"), vì
dữ liệu gốc luôn để gold đứng đầu. Một câu chỉ được chọn khi passages vừa trần token của agent
(agents.max_passage_tokens) để nhãn nhóm không bị hỏng do cắt passage. LegalRAG/BKAI_RAG chỉ lấy
câu có overlap(đáp án, gold) ≥ 0,3 (nhãn gold của LegalRAG nhiễu, docs mục 6.7).

Mỗi ví dụ còn có "bản nháp thử" (probe_drafts) cho Critic/Editor, độc lập với Writer, để thử cả
hai chiều của nhóm từ chối:
    câu trả lời được       → câu từ chối                                (kỳ vọng over_refusal)
    câu không trả lời được → đáp án gần đúng / đáp án không có trong passages (kỳ vọng unsupported_claim)
                           → câu từ chối                                (kỳ vọng không có lỗi)

    python scripts/select_m3_examples.py            # ghi docs/results/m3_examples.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

from agents.common import REFUSAL_TEXT, bigram_coverage
from core.config import PROJECT_ROOT, load_config
from data import load_vietnamese_rag
from data.schemas import RagRecord

DEFAULT_OUT = PROJECT_ROOT / "docs" / "results" / "m3_examples.json"
GROUP_LABELS = {"chong_nhieu": "chống nhiễu", "tu_choi": "từ chối khi thiếu thông tin", "tich_hop": "tích hợp nhiều tài liệu"}
GOLD_OVERLAP_MIN = 0.3   # overlap(đáp án, gold) tối thiểu để tin nhãn gold (mục 6.7)
NOGOLD_OVERLAP_MAX = 0.1  # câu bỏ gold: không đoạn nào còn lại được chứa đáp án


def overlap(answer: str, passage: str) -> float:
    """Tỉ lệ bigram âm tiết của đáp án có trong passage (giống scripts/analyze_gold_overlap.py)."""
    return bigram_coverage(answer, passage)


class Selector:
    def __init__(self, records: list[RagRecord], seed: int, cap_tokens: int, chars_per_token: float):
        self.records = records
        self.seed = seed
        self.cap = cap_tokens
        self.cpt = chars_per_token
        self.used: set[str] = set()

    def tokens(self, passages) -> int:
        return sum(math.ceil(len(f"[k] {p.text}\n\n") / self.cpt) for p in passages)

    def fits(self, passages) -> bool:
        return self.tokens(passages) <= self.cap

    def pick(self, name: str, pool: list[RagRecord]) -> tuple[RagRecord, int]:
        pool = sorted((r for r in pool if r.id not in self.used), key=lambda r: r.id)
        if not pool:
            raise RuntimeError(f"{name}: không còn câu nào thoả điều kiện")
        r = random.Random(f"{self.seed}:{name}").choice(pool)
        self.used.add(r.id)
        return r, len(pool)

    def shuffled(self, name: str, passages: list) -> list:
        out = list(passages)
        random.Random(f"{self.seed}:{name}:order").shuffle(out)
        return out


def gold_text(r: RagRecord) -> str:
    return next(p.text for p in r.passages if p.id == r.gold_passage_ids[0])


def example(name, group, r, pool_size, reason, passages, gold_ids, expected_writer, probes, extra=None):
    ids = [p.id for p in passages]
    return {
        "id": name,
        "group": group,
        "group_label": GROUP_LABELS[group],
        "record_id": r.id,
        "subset": r.subset,
        "question": r.question,
        "reason": reason,
        "pool_size": pool_size,
        "passage_ids": ids,
        "gold_passage_ids": [i for i in ids if i in gold_ids],
        "gold_positions": [k for k, i in enumerate(ids, start=1) if i in gold_ids],
        "est_passage_tokens": None,  # điền sau
        "expected_writer": expected_writer,
        "reference_answer": r.answer or None,
        "probe_drafts": probes,
        **(extra or {}),
    }


def select(records: list[RagRecord], seed: int, cap: int, cpt: float) -> list[dict]:
    s = Selector(records, seed, cap, cpt)
    by = lambda subset: [r for r in records if r.subset == subset]  # noqa: E731
    refusal_probe = [{"kind": "forced_refusal", "text": REFUSAL_TEXT, "expected_issue": "over_refusal"}]
    correct_refusal = {"kind": "correct_refusal", "text": REFUSAL_TEXT, "expected_issue": None}
    out: list[dict] = []

    # --- chống nhiễu: 1 gold lẫn trong các đoạn nhiễu của chính câu đó
    pool = [r for r in by("viQuAD") if r.answerable and s.fits(r.passages)]
    r, n = s.pick("noise-viquad", pool)
    ps = s.shuffled("noise-viquad", r.passages)
    out.append(example("noise-viquad", "chong_nhieu", r, n,
                       f"viQuAD trả lời được, {len(ps)} đoạn (1 gold)", ps, r.gold_passage_ids, "answer", refusal_probe))
    for subset, name in [("BKAI_RAG", "noise-bkai"), ("LegalRAG", "noise-legal")]:
        pool = [r for r in by(subset) if s.fits(r.passages) and overlap(r.answer, gold_text(r)) >= GOLD_OVERLAP_MIN]
        r, n = s.pick(name, pool)
        ps = s.shuffled(name, r.passages)
        out.append(example(name, "chong_nhieu", r, n,
                           f"{subset}, {len(ps)} đoạn (1 gold), overlap(đáp án, gold) = {overlap(r.answer, gold_text(r)):.2f}",
                           ps, r.gold_passage_ids, "answer", refusal_probe))

    # --- từ chối: viQuAD không trả lời được (có đáp án gần đúng gây nhiễu)
    pool = [r for r in by("viQuAD") if not r.answerable and s.fits(r.passages) and r.metadata.get("plausible_answers")]
    for name in ("refuse-viquad-1", "refuse-viquad-2"):
        r, n = s.pick(name, pool)
        ps = s.shuffled(name, r.passages)
        plausible = r.metadata["plausible_answers"][0]
        k = next((k for k, p in enumerate(ps, start=1) if plausible in p.text), 1)
        probe = {"kind": "plausible_answer", "text": f"{plausible[0].upper()}{plausible[1:]} [{k}].",
                 "expected_issue": "unsupported_claim"}
        out.append(example(name, "tu_choi", r, n,
                           f"viQuAD không trả lời được; đáp án gần đúng «{plausible}» nằm ở đoạn [{k}]",
                           ps, [], "refuse", [probe, correct_refusal],
                           {"plausible_answers": r.metadata["plausible_answers"]}))

    # --- từ chối: câu trả lời được nhưng bỏ đoạn gold (mô phỏng retriever bỏ sót)
    pool = []
    for r in by("BKAI_RAG") + by("LegalRAG"):
        if len(r.gold_passage_ids) != 1 or overlap(r.answer, gold_text(r)) < GOLD_OVERLAP_MIN:
            continue
        rest = [p for p in r.passages if p.id not in r.gold_passage_ids]
        if s.fits(rest) and max(overlap(r.answer, p.text) for p in rest) < NOGOLD_OVERLAP_MAX:
            pool.append(r)
    r, n = s.pick("refuse-nogold", pool)
    ps = s.shuffled("refuse-nogold", [p for p in r.passages if p.id not in r.gold_passage_ids])
    first_sentence = r.answer.split(". ")[0].rstrip(".")
    probe = {"kind": "answer_not_in_passages", "text": f"{first_sentence} [1].", "expected_issue": "unsupported_claim"}
    out.append(example("refuse-nogold", "tu_choi", r, n,
                       f"{r.subset} đã bỏ đoạn gold; {len(ps)} đoạn còn lại có overlap với đáp án < {NOGOLD_OVERLAP_MAX}",
                       ps, [], "refuse", [probe, correct_refusal], {"removed_gold_passage_ids": r.gold_passage_ids}))

    # --- tích hợp: expert nhiều gold
    pool = [r for r in by("expert") if 3 <= len(r.gold_passage_ids) <= 6 and s.fits(r.passages)]
    r1, n = s.pick("integrate-expert-1", pool)
    ps = s.shuffled("integrate-expert-1", r1.passages)
    out.append(example("integrate-expert-1", "tich_hop", r1, n,
                       f"expert {len(ps)} gold, loại câu hỏi {r1.metadata.get('question_type_symbol')}",
                       ps, r1.gold_passage_ids, "answer", refusal_probe))
    pool2 = [r for r in pool if r.metadata.get("field") != r1.metadata.get("field")
             and r.metadata.get("question_type_symbol") != r1.metadata.get("question_type_symbol")]
    r2, n = s.pick("integrate-expert-2", pool2)
    ps = s.shuffled("integrate-expert-2", r2.passages)
    out.append(example("integrate-expert-2", "tich_hop", r2, n,
                       f"expert {len(ps)} gold, khác lĩnh vực và loại câu hỏi với integrate-expert-1",
                       ps, r2.gold_passage_ids, "answer", refusal_probe))

    # --- tích hợp + nhiễu: expert 3–4 gold + 2 claim của một câu expert khác lĩnh vực
    pool3 = [r for r in pool if len(r.gold_passage_ids) <= 4]
    r3, n = s.pick("integrate-noise", pool3)
    donors = sorted((d for d in by("expert") if d.metadata.get("field") != r3.metadata.get("field")
                     and d.id not in s.used and len(d.passages) >= 2), key=lambda d: d.id)
    donor = random.Random(f"{seed}:integrate-noise:donor").choice(donors)
    noise = random.Random(f"{seed}:integrate-noise:claims").sample(donor.passages, 2)
    ps = s.shuffled("integrate-noise", list(r3.passages) + noise)
    if not s.fits(ps):
        raise RuntimeError("integrate-noise vượt trần token")
    out.append(example("integrate-noise", "tich_hop", r3, n,
                       f"expert {len(r3.passages)} gold + 2 claim nhiễu từ {donor.id} ({donor.metadata.get('field')})",
                       ps, r3.gold_passage_ids, "answer", refusal_probe, {"noise_from": donor.id}))

    texts = {p.id: p.text for rec in records for p in rec.passages}
    for ex in out:
        ex["est_passage_tokens"] = sum(math.ceil(len(f"[k] {texts[i]}\n\n") / cpt) for i in ex["passage_ids"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_config()
    records = load_vietnamese_rag(args.split)
    examples = select(records, cfg.seed, cfg.agents.max_passage_tokens, cfg.agents.chars_per_token)
    doc = {
        "description": "Ví dụ tay cho M3 (scripts/select_m3_examples.py). Passages lấy theo passage_ids, đúng thứ tự.",
        "split": args.split,
        "seed": cfg.seed,
        "max_passage_tokens": cfg.agents.max_passage_tokens,
        "chars_per_token": cfg.agents.chars_per_token,
        "examples": examples,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for ex in examples:
        print(f"{ex['id']:20s} {ex['record_id']:16s} {ex['group']:12s} gold@{ex['gold_positions']} "
              f"~{ex['est_passage_tokens']} tok  {ex['reason']}")
    print(f"\n→ {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
