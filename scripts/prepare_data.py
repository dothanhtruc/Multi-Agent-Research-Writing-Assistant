"""Dựng dữ liệu đã xử lý cho M1: data/processed/<dataset>/{train,val,test}.jsonl + meta.json.

Chạy:
    python scripts/prepare_data.py                         # cả 3 dataset
    python scripts/prepare_data.py --only vietnamese_rag   # vi_alpaca | vietnamese_rag | eval_rag_data
"""

from __future__ import annotations

import argparse
import json
import sys

from core.config import load_config
from data.hub import configure_hub_cache
from data.prepare import BUILDERS, prepare


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=list(BUILDERS), help="chỉ dựng các dataset này")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_config()
    configure_hub_cache(cfg)  # trước khi import datasets
    metas = prepare(args.only, cfg)
    for name, meta in metas.items():
        print(f"== {name} → {cfg.paths.data_processed / name}")
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
