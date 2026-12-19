"""Dựng dense index cho retriever (M2) và lưu vào data/processed/retriever/<tên index>/.

Chạy:
    python scripts/build_index.py                                   # theo configs/default.yaml
    python scripts/build_index.py --model BAAI/bge-m3 --chunk-size 384 --overlap 48
    python scripts/build_index.py --limit 200 --name smoke          # chạy thử trên 200 passage
    python scripts/build_index.py --summary docs/results/m2_index_build.csv   # tổng hợp các index đã dựng

Nên dựng khi Ollama đã nhả model (`ollama stop <model>`) để GPU đủ chỗ.
Model tải vào data/raw/hub (ổ của project), revision ghim trong src/retriever/models.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from core.config import load_config


def _warn_if_ollama_on_gpu(base_url: str) -> None:
    """GPU 4 GB không chứa nổi cả LLM (~2,2 GB) lẫn model embedding lúc dựng index → cảnh báo sớm."""
    import requests

    try:
        models = requests.get(base_url.rstrip("/") + "/api/ps", timeout=3).json().get("models", [])
    except Exception:
        return
    for m in models:
        if m.get("size_vram"):
            print(f"CẢNH BÁO: Ollama đang giữ {m['name']} trên GPU ({m['size_vram'] / 2**30:.1f} GB), dễ hết VRAM. "
                  f"Nhả bằng: ollama stop {m['name']}", file=sys.stderr)


def summarize(out: Path) -> int:
    """Một dòng mỗi index (bỏ index chạy thử --limit): model, chunking, số chunk, thời gian, RAM/VRAM."""
    from retriever.index import META_FILE, index_root

    rows = []
    for meta_path in sorted(index_root().glob(f"*/{META_FILE}")):
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        if m.get("limit"):
            continue
        b = m["build"]
        rows.append({
            "index": meta_path.parent.name,
            "model": m["model"],
            "revision": m["revision"][:7],
            "license": m.get("license"),
            "chunk_size": m["chunk_size"],
            "chunk_overlap": m["chunk_overlap"],
            "n_passages": m["n_passages"],
            "n_chunks": m["n_chunks"],
            **{f"chunks_{s}": n for s, n in m["chunks_per_subset"].items()},
            "max_chunk_tokens": m["max_chunk_tokens"],
            "truncated_chunks": m["truncated_chunks"],
            "tokens_encoded": m["tokens_encoded"],
            "device": b["device"],
            "fp16": b["fp16"],
            "batch_size": b["batch_size"],
            "chunking_s": b["chunking_s"],
            "model_load_s": b["model_load_s"],
            "encode_s": b["encode_s"],
            "peak_rss_mb": b["peak_rss_mb"],
            "cuda_peak_allocated_mb": (b.get("cuda_peak_mb") or {}).get("allocated"),
            "cuda_peak_reserved_mb": (b.get("cuda_peak_mb") or {}).get("reserved"),
            "embeddings_mb": round(m["n_chunks"] * m["dim"] * 4 / 2**20, 1),
        })
    if not rows:
        print("chưa có index nào")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Đã ghi {len(rows)} index → {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="embedding model (mặc định: retriever.embedding_model)")
    ap.add_argument("--chunk-size", type=int)
    ap.add_argument("--overlap", type=int)
    ap.add_argument("--device", help="mặc định: retriever.build_device")
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--name", help="tên thư mục index (mặc định tự đặt theo model + chunk size)")
    ap.add_argument("--limit", type=int, help="chỉ dùng N passage đầu (chạy thử)")
    ap.add_argument("--summary", type=Path, metavar="CSV",
                    help="không dựng; tổng hợp meta.json của mọi index đã dựng ra CSV (cho báo cáo)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.summary:
        return summarize(args.summary)

    over: dict = {}
    if args.model:
        over["embedding_model"] = args.model
        over["embedding_revision"] = None  # lấy revision ghim của model này trong MODEL_REVISIONS
    if args.chunk_size:
        over["chunk_size"] = args.chunk_size
    if args.overlap is not None:
        over["chunk_overlap"] = args.overlap
    if args.batch_size:
        over["batch_size"] = args.batch_size
    cfg = load_config(overrides={"retriever": over} if over else None)

    device = args.device or cfg.retriever.build_device
    if device.startswith("cuda"):
        _warn_if_ollama_on_gpu(cfg.llm.base_url)

    from retriever.build import build_index

    index, path = build_index(cfg, device=device, name=args.name, limit=args.limit)
    print(f"== Đã lưu {len(index)} chunk → {path}")
    print(json.dumps({k: v for k, v in index.meta.items() if k != "versions"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
