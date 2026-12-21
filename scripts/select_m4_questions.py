"""Chọn câu hỏi chạy thử pipeline M4 (retriever thật), tái lập được theo seed.

Gồm:
- 9 câu train của M3 (docs/results/m3_examples.json), để so sánh với kết quả chạy riêng từng agent;
- 12 câu val (val để dành cho M4; test để dành cho M6), chọn ngẫu nhiên theo seed trong từng nhóm:
    viquad_answerable    3  viQuAD trả lời được
    viquad_unanswerable  3  viQuAD không trả lời được (nhóm "từ chối")
    bkai                 2  BKAI_RAG
    legal                2  LegalRAG có overlap(đáp án, gold) ≥ 0,3 (nhãn gold đáng tin, docs mục 6.7)
    expert               2  expert (nhiều gold, gần nhóm "tích hợp nhiều tài liệu")

Không phải bộ eval của M6 và không dùng để chấm điểm; chỉ để đo latency, số vòng, tỉ lệ từ chối, trích dẫn
và gold có được truy xuất không.

Ghi ra:
    docs/results/m4_questions.json    danh sách câu + nhóm + lý do (đọc bằng mắt, dùng cho summarize_m4.py)
    docs/results/m4_questions.jsonl   input cho scripts/run_pipeline.py --input (mỗi dòng một Query, không nhãn)

    python scripts/select_m4_questions.py
"""

from __future__ import annotations

import json
import random
import sys

from agents.common import bigram_coverage
from core.config import PROJECT_ROOT, load_config
from data import load_vietnamese_rag
from pipeline import write_inputs

OUT_JSON = PROJECT_ROOT / "docs" / "results" / "m4_questions.json"
OUT_JSONL = PROJECT_ROOT / "docs" / "results" / "m4_questions.jsonl"
M3_EXAMPLES = PROJECT_ROOT / "docs" / "results" / "m3_examples.json"
GOLD_OVERLAP_MIN = 0.3

VAL_GROUPS = [  # (nhóm, số câu, mô tả)
    ("viquad_answerable", 3, "viQuAD trả lời được"),
    ("viquad_unanswerable", 3, "viQuAD không trả lời được"),
    ("bkai", 2, "BKAI_RAG"),
    ("legal", 2, "LegalRAG, overlap(đáp án, gold) ≥ 0,3"),
    ("expert", 2, "expert (nhiều gold)"),
]


def gold_overlap(rec) -> float:
    gold = {p.id: p.text for p in rec.passages if p.id in set(rec.gold_passage_ids)}
    return max((bigram_coverage(rec.answer, t) for t in gold.values()), default=0.0)


def candidates(group: str, records) -> list:
    if group == "viquad_answerable":
        return [r for r in records if r.subset == "viQuAD" and r.answerable]
    if group == "viquad_unanswerable":
        return [r for r in records if r.subset == "viQuAD" and not r.answerable]
    if group == "bkai":
        return [r for r in records if r.subset == "BKAI_RAG"]
    if group == "legal":
        return [r for r in records if r.subset == "LegalRAG" and gold_overlap(r) >= GOLD_OVERLAP_MIN]
    if group == "expert":
        return [r for r in records if r.subset == "expert"]
    raise ValueError(group)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    questions = []

    m3 = json.loads(M3_EXAMPLES.read_text(encoding="utf-8"))
    train = {r.id: r for r in load_vietnamese_rag(m3["split"], cfg=cfg)}
    for ex in m3["examples"]:
        rec = train[ex["record_id"]]
        questions.append({"id": rec.id, "split": m3["split"], "subset": rec.subset, "group": f"m3:{ex['id']}",
                          "question": rec.question})

    val = sorted(load_vietnamese_rag("val", cfg=cfg), key=lambda r: r.id)
    for group, n, desc in VAL_GROUPS:
        pool = sorted(candidates(group, val), key=lambda r: r.id)
        picked = sorted(random.Random(f"{cfg.seed}:m4:{group}").sample(pool, n), key=lambda r: r.id)
        print(f"{group:<20} {n}/{len(pool)}: {[r.id for r in picked]}")
        questions.extend({"id": r.id, "split": "val", "subset": r.subset, "group": group, "question": r.question}
                         for r in picked)

    doc = {
        "description": "Câu hỏi chạy thử pipeline M4 (scripts/select_m4_questions.py). Không phải bộ eval M6.",
        "seed": cfg.seed,
        "val_groups": {g: {"n": n, "description": d} for g, n, d in VAL_GROUPS},
        "questions": questions,
    }
    OUT_JSON.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    by_split = {s: {r.id: r for r in load_vietnamese_rag(s, cfg=cfg)} for s in ("train", "val")}
    queries = []
    for q in questions:
        query = by_split[q["split"]][q["id"]].to_query()  # không mang đáp án/gold
        query.metadata.update(split=q["split"])
        queries.append(query)
    write_inputs(OUT_JSONL, queries)
    print(f"{len(questions)} câu → {OUT_JSON}\n→ {OUT_JSONL}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
