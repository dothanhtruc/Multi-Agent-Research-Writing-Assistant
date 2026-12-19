"""Phân tích nhãn gold (M2): retriever "trượt" vì truy xuất kém hay vì nhãn gold sai?

Với mỗi câu có đúng một gold (viQuAD, LegalRAG, BKAI_RAG), tính overlap = tỉ lệ bigram âm tiết
của đáp án xuất hiện trong đoạn gold, rồi tính hit@k theo nhóm overlap:
    < 0,1      đáp án gần như không có trong gold → nhãn gần như chắc sai
    0,1 – 0,3  không rõ
    ≥ 0,3      gold chứa đáp án → nhãn đáng tin
Overlap chỉ dùng để chẩn đoán, KHÔNG dùng để chọn cấu hình (tiêu chí chọn vẫn là mục 6.5).

Chạy (sau scripts/eval_retriever.py, đọc xếp hạng từng câu trong outputs/retriever/raw/):
    python scripts/analyze_gold_overlap.py --raw outputs/retriever/raw/val-<index>-dense.jsonl \\
        --out docs/results/m2_gold_overlap_val.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from data import load_vietnamese_rag
from retriever.bm25 import tokenize_vi

BINS = [("<0.1", 0.0, 0.1), ("0.1-0.3", 0.1, 0.3), (">=0.3", 0.3, 1.01)]
SUBSETS = ("viQuAD", "LegalRAG", "BKAI_RAG")  # một gold mỗi câu


def bigram_overlap(answer: str, passage: str) -> float:
    a, p = tokenize_vi(answer), tokenize_vi(passage)
    ab = set(zip(a, a[1:]))
    return len(ab & set(zip(p, p[1:]))) / len(ab) if ab else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="file xếp hạng từng câu của eval_retriever.py")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    split = args.raw.name.split("-", 1)[0]
    records = {r.id: r for r in load_vietnamese_rag(split)}
    rows_by_subset: dict[str, list[tuple[float, bool]]] = {s: [] for s in SUBSETS}
    with open(args.raw, encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            if x["subset"] not in rows_by_subset or len(x["gold"]) != 1:
                continue
            rec = records[x["id"]]
            gold = x["gold"][0]
            gold_text = next(p.text for p in rec.passages if p.id == gold)
            top = {c.split("#")[0] for c in x["chunks"][: args.k]}
            rows_by_subset[x["subset"]].append((bigram_overlap(rec.answer, gold_text), gold in top))

    out = []
    print(f"{args.raw.name} — hit@{args.k} theo overlap(đáp án, gold)\n")
    print("| Bộ con | Nhóm overlap | Số câu | Tỉ lệ | hit@k |")
    print("|---|---|---:|---:|---:|")
    for s, rows in rows_by_subset.items():
        if not rows:
            continue
        for name, lo, hi in [*BINS, ("tất cả", 0.0, 1.01)]:
            sel = [h for o, h in rows if lo <= o < hi]
            row = {"split": split, "raw": args.raw.stem, "subset": s, "overlap_bin": name, "n": len(sel),
                   "share": round(len(sel) / len(rows), 4),
                   f"hit@{args.k}": round(sum(sel) / len(sel), 4) if sel else None}
            out.append(row)
            hit = f"{100 * sum(sel) / len(sel):.1f}" if sel else "–"
            print(f"| {s} | {name} | {len(sel)} | {100 * row['share']:.0f}% | {hit} |")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        print(f"\nĐã ghi → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
