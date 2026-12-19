"""Khám phá schema thật của các dataset đã chốt (M1, bước 1).

Với mỗi dataset / config (bộ con) / split, in: config name, split, số dòng,
tên cột + kiểu dữ liệu, và vài dòng mẫu (chuỗi dài bị cắt).
Dữ liệu được cache vào cfg.paths.data_raw (mặc định data/raw/, đã gitignore).

Chạy:
    python scripts/inspect_datasets.py                      # cả 3 dataset
    python scripts/inspect_datasets.py --only vi-alpaca     # lọc theo tên (chuỗi con)
    python scripts/inspect_datasets.py --samples 3 --max-chars 300
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

from core.config import load_config

# datasets >= 3 tải file gốc qua huggingface_hub vào ~/.cache/huggingface/hub, bất kể
# cache_dir (cache_dir chỉ giữ bản Arrow). Đặt HF_HUB_CACHE trước khi import datasets
# để file gốc cũng nằm trong data/raw/. setdefault: biến môi trường người dùng đặt vẫn được ưu tiên.
_cfg = load_config()
os.environ.setdefault("HF_HUB_CACHE", str(_cfg.paths.data_raw / "hub"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from datasets import get_dataset_config_names, load_dataset  # noqa: E402

DATASETS = [
    "bkai-foundation-models/vi-alpaca",
    "sailor2/Vietnamese_RAG",
    "AITeamVN/EvalRAGData",
]


def truncate(value: Any, max_chars: int, max_items: int = 3) -> Any:
    """Cắt chuỗi dài và list dài để in mẫu cho gọn; giữ nguyên cấu trúc lồng nhau."""
    if isinstance(value, str):
        return value if len(value) <= max_chars else value[:max_chars] + f"... [+{len(value) - max_chars} ký tự]"
    if isinstance(value, list):
        head = [truncate(v, max_chars, max_items) for v in value[:max_items]]
        if len(value) > max_items:
            head.append(f"... [+{len(value) - max_items} phần tử, tổng {len(value)}]")
        return head
    if isinstance(value, dict):
        return {k: truncate(v, max_chars, max_items) for k, v in value.items()}
    return value


def print_sample(row: dict[str, Any], max_chars: int) -> None:
    for col, val in truncate(row, max_chars).items():
        print(f"      {col}: {val!r}")


def inspect(repo_id: str, cache_dir: str, n_samples: int, max_chars: int) -> None:
    print("=" * 100)
    print(f"DATASET {repo_id}")
    try:
        configs = get_dataset_config_names(repo_id)
    except Exception as e:  # repo không khai báo config → dùng mặc định
        print(f"  (không lấy được danh sách config: {e}; dùng config mặc định)")
        configs = [None]
    print(f"  configs: {configs}")

    for config in configs:
        ds_dict = load_dataset(repo_id, config, cache_dir=cache_dir)
        for split, ds in ds_dict.items():
            print("-" * 100)
            print(f"  config={config!s:<10} split={split:<8} num_rows={ds.num_rows}")
            print("  columns:")
            for col, feat in ds.features.items():
                print(f"    - {col}: {feat}")
            for i in range(min(n_samples, ds.num_rows)):
                print(f"    [mẫu {i}]")
                print_sample(ds[i], max_chars)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", help="chỉ inspect dataset có tên chứa chuỗi này")
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--max-chars", type=int, default=200)
    args = parser.parse_args()

    # Console Windows mặc định không phải UTF-8 → in tiếng Việt bị lỗi
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cache_dir = str(_cfg.paths.data_raw)
    print(f"cache_dir = {cache_dir} | HF_HUB_CACHE = {os.environ['HF_HUB_CACHE']}")

    for repo_id in DATASETS:
        if args.only and args.only.lower() not in repo_id.lower():
            continue
        inspect(repo_id, cache_dir, args.samples, args.max_chars)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
