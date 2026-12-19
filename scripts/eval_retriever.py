"""Đo chất lượng retriever (M2): hit@k, recall@k, MRR@10 theo bộ con, macro, micro.

Chạy:
    python scripts/eval_retriever.py --index greennode-embedding-large-vn-mixed-v1-c256-o32 \\
        --methods dense bm25 hybrid --device cuda --out docs/results/m2_retriever_val.csv
    python scripts/eval_retriever.py --split train ...          # kiểm tra thêm khi hai cấu hình sát nhau
    python scripts/eval_retriever.py --split test --final ...   # CHỈ MỘT LẦN, sau khi đã chốt cấu hình

- Chỉ câu hỏi có gold (bỏ viQuAD không trả lời được).
- Dense và BM25 được xếp hạng một lần (top `hybrid_candidates`); hybrid = RRF của hai danh sách
  đó (cùng hàm rrf_fuse với Retriever). Kết quả tất định: không có bước ngẫu nhiên, hoà điểm thì
  theo thứ tự chunk.
- Bảng tóm tắt → --out (CSV nhỏ, commit vào docs/results/); xếp hạng từng câu → outputs/retriever/raw/
  (không commit).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

from core.config import PROJECT_ROOT, load_config, set_seed
from data import load_vietnamese_rag
from retriever.index import META_FILE, index_dir
from retriever.metrics import KS, MRR_K, QueryResult, aggregate
from retriever.retriever import METHODS, Retriever, rrf_fuse

RAW_DIR = PROJECT_ROOT / "outputs" / "retriever" / "raw"
SHOW = [f"hit@{k}" for k in KS] + [f"recall@{k}" for k in KS] + [f"mrr@{MRR_K}"]


def _fmt_table(rows: list[dict]) -> str:
    head = "| group | n | " + " | ".join(SHOW) + " |"
    sep = "|---|---:|" + "---:|" * len(SHOW)
    lines = [head, sep]
    for r in rows:
        lines.append(f"| {r['group']} | {r['n']} | " + " | ".join(f"{100 * r[c]:.1f}" for c in SHOW) + " |")
    return "\n".join(lines)


def _release(ret: Retriever | None) -> None:
    if ret is None:
        return
    ret.embedder = ret.dense = ret.bm25 = None
    gc.collect()
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", nargs="+", help="tên index trong data/processed/retriever (mặc định theo config)")
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--split", choices=["train", "val", "test"], default="val")
    ap.add_argument("--final", action="store_true", help="bắt buộc khi --split test (chỉ chạy một lần)")
    ap.add_argument("--device", help="device encode câu hỏi (mặc định: retriever.device)")
    ap.add_argument("--out", type=Path, help="ghi bảng tóm tắt ra CSV (ghi đè)")
    ap.add_argument("--append", action="store_true", help="nối vào --out thay vì ghi đè")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.split == "test" and not args.final:
        ap.error("split test để dành cho lần đo cuối cùng: thêm --final nếu đã chốt cấu hình")

    cfg = load_config()
    set_seed(cfg.seed)
    records = [r for r in load_vietnamese_rag(args.split, cfg=cfg) if r.gold_passage_ids]
    n_all = len(load_vietnamese_rag(args.split, cfg=cfg))
    print(f"split={args.split}: {len(records)} câu có gold / {n_all} câu (bỏ {n_all - len(records)} câu không trả lời được)")
    queries = [r.question for r in records]
    n_rank = max(max(KS), MRR_K)

    out_rows: list[dict] = []
    ret = None
    for name in args.index or [None]:
        need_dense = any(m in ("dense", "hybrid") for m in args.methods)
        need_bm25 = any(m in ("bm25", "hybrid") for m in args.methods)
        load_method = "hybrid" if need_dense and need_bm25 else ("dense" if need_dense else "bm25")
        _release(ret)  # nhả model của index trước: GPU 4 GB không chứa nổi hai model cùng lúc
        ret = None
        t0 = time.perf_counter()
        ret = Retriever.from_config(cfg, method=load_method, device=args.device, index_name=name)
        load_s = time.perf_counter() - t0
        path = index_dir(cfg, name)
        meta = json.loads((path / META_FILE).read_text(encoding="utf-8"))
        index_name = path.name
        cand = max(n_rank, ret.hybrid_candidates)
        print(f"\n== index {index_name}: {len(ret.chunks)} chunk, nạp {load_s:.1f}s")

        ranked: dict[str, list[list[tuple[int, float]]]] = {}
        secs: dict[str, float] = {}
        if need_dense:
            t0 = time.perf_counter()
            ranked["dense"] = ret.dense_rank(queries, cand)
            secs["dense"] = time.perf_counter() - t0
        if need_bm25:
            t0 = time.perf_counter()
            ranked["bm25"] = ret.bm25_rank(queries, cand)
            secs["bm25"] = time.perf_counter() - t0
        if "hybrid" in args.methods:
            t0 = time.perf_counter()
            ranked["hybrid"] = [
                rrf_fuse([[i for i, _ in d], [i for i, _ in b]], ret.rrf_k, n_rank)
                for d, b in zip(ranked["dense"], ranked["bm25"])
            ]
            secs["hybrid"] = secs["dense"] + secs["bm25"] + time.perf_counter() - t0

        RAW_DIR.mkdir(parents=True, exist_ok=True)
        for method in args.methods:
            results = []
            raw_path = RAW_DIR / f"{args.split}-{index_name}-{method}.jsonl"
            with open(raw_path, "w", encoding="utf-8", newline="\n") as f:
                for rec, hits in zip(records, ranked[method]):
                    top = hits[:n_rank]
                    pids = tuple(ret.chunks[i].passage_id for i, _ in top)
                    results.append(QueryResult(rec.id, rec.subset, frozenset(rec.gold_passage_ids), pids))
                    f.write(json.dumps({
                        "id": rec.id, "subset": rec.subset, "gold": rec.gold_passage_ids,
                        "chunks": [ret.chunks[i].id for i, _ in top], "scores": [round(s, 5) for _, s in top],
                    }, ensure_ascii=False) + "\n")
            rows = aggregate(results)
            ms_per_q = 1000 * secs[method] / len(queries)
            print(f"\n### {method}  ({ms_per_q:.1f} ms/câu khi chạy theo lô, device={args.device or cfg.retriever.device})\n")
            print(_fmt_table(rows))
            for r in rows:
                out_rows.append({
                    "split": args.split,
                    "index": index_name,
                    "model": meta["model"],
                    "chunk_size": meta["chunk_size"],
                    "chunk_overlap": meta["chunk_overlap"],
                    "method": method,
                    **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()},
                    "batch_ms_per_query": round(ms_per_q, 2),
                })

    if args.out and out_rows:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if args.append and args.out.exists() else "w"
        with open(args.out, mode, encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
            if mode == "w":
                w.writeheader()
            w.writerows(out_rows)
        print(f"\nĐã ghi {len(out_rows)} dòng → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
