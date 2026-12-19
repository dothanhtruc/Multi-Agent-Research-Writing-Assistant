"""Dựng dense index cho retriever (M2) và lưu vào data/processed/retriever/<tên index>/.

Chạy:
    python scripts/build_index.py                                   # theo configs/default.yaml
    python scripts/build_index.py --model BAAI/bge-m3 --chunk-size 384 --overlap 48
    python scripts/build_index.py --limit 200 --name smoke          # chạy thử trên 200 passage

Nên dựng khi Ollama đã nhả model (`ollama stop <model>`) để GPU đủ chỗ.
Model tải vào data/raw/hub (ổ của project), revision ghim trong src/retriever/models.py.
"""

from __future__ import annotations

import argparse
import json
import sys

from core.config import load_config


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="embedding model (mặc định: retriever.embedding_model)")
    ap.add_argument("--chunk-size", type=int)
    ap.add_argument("--overlap", type=int)
    ap.add_argument("--device", help="mặc định: retriever.build_device")
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--name", help="tên thư mục index (mặc định tự đặt theo model + chunk size)")
    ap.add_argument("--limit", type=int, help="chỉ dùng N passage đầu (chạy thử)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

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

    from retriever.build import build_index

    index, path = build_index(cfg, device=args.device, name=args.name, limit=args.limit)
    print(f"== Đã lưu {len(index)} chunk → {path}")
    print(json.dumps({k: v for k, v in index.meta.items() if k != "versions"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
