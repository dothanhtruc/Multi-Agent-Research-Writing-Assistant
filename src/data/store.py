"""Lưu/đọc dữ liệu đã xử lý: data/processed/<dataset>/<split>.jsonl + meta.json."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from core.config import Config, load_config

M = TypeVar("M", bound=BaseModel)

META_FILE = "meta.json"


def dataset_dir(name: str, cfg: Config | None = None) -> Path:
    cfg = cfg or load_config()
    return Path(cfg.paths.data_processed) / name


def write_jsonl(path: Path, records: Iterable[BaseModel]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec.model_dump(mode="json"), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path, model: type[M]) -> list[M]:
    with open(path, encoding="utf-8") as f:
        return [model.model_validate_json(line) for line in f if line.strip()]


def save_dataset(
    name: str,
    splits: dict[str, list[BaseModel]],
    meta: dict[str, Any],
    cfg: Config | None = None,
) -> Path:
    """Ghi mỗi split ra một file JSONL và meta.json (nguồn, revision, seed, số dòng)."""
    out = dataset_dir(name, cfg)
    for split, records in splits.items():
        write_jsonl(out / f"{split}.jsonl", records)
    with open(out / META_FILE, "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return out


def load_split(name: str, split: str, model: type[M], cfg: Config | None = None) -> list[M]:
    path = dataset_dir(name, cfg) / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Chưa có {path}. Chạy: python scripts/prepare_data.py --only {name}"
        )
    return read_jsonl(path, model)


def read_meta(name: str, cfg: Config | None = None) -> dict[str, Any]:
    with open(dataset_dir(name, cfg) / META_FILE, encoding="utf-8") as f:
        return json.load(f)
