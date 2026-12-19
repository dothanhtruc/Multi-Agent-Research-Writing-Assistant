"""vi-alpaca (bkai-foundation-models/vi-alpaca): dữ liệu SFT cho M5.

Gốc chỉ có split train (50.006 dòng) → tự chia: val 1.000, test 1.000, còn lại train.
Tiền xử lý: NFC + strip, bỏ dòng instruction/output rỗng, bỏ dòng trùng hoàn toàn.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from core.config import Config, load_config
from data.hub import REVISIONS, load_hf_split
from data.schemas import AlpacaRecord, clean_text
from data.splits import SPLITS, split_by_group
from data.store import load_split

REPO_ID = "bkai-foundation-models/vi-alpaca"
NAME = "vi_alpaca"
N_VAL = 1000
N_TEST = 1000


def normalize_alpaca(rows: Iterable[dict[str, Any]]) -> tuple[list[AlpacaRecord], dict[str, int]]:
    """Dòng thô → AlpacaRecord. id theo số dòng gốc nên ổn định dù có dòng bị bỏ."""
    records: list[AlpacaRecord] = []
    seen: set[tuple[str, str, str]] = set()
    stats = {"raw": 0, "dropped_empty": 0, "dropped_duplicate": 0}
    for i, row in enumerate(rows):
        stats["raw"] += 1
        instruction = clean_text(row.get("instruction"))
        inp = clean_text(row.get("input"))
        output = clean_text(row.get("output"))
        if not instruction or not output:
            stats["dropped_empty"] += 1
            continue
        key = (instruction, inp, output)
        if key in seen:
            stats["dropped_duplicate"] += 1
            continue
        seen.add(key)
        records.append(AlpacaRecord(id=f"alpaca-{i:05d}", instruction=instruction, input=inp, output=output))
    stats["kept"] = len(records)
    return records, stats


def split_vi_alpaca(records: list[AlpacaRecord], seed: int) -> dict[str, list[AlpacaRecord]]:
    return split_by_group(records, lambda r: r.id, n_val=N_VAL, n_test=N_TEST, seed=seed)


def build_vi_alpaca(cfg: Config | None = None) -> tuple[dict[str, list[AlpacaRecord]], dict[str, Any]]:
    """Tải từ Hub (cache data/raw) → chuẩn hoá → chia split. Trả về (splits, meta)."""
    cfg = cfg or load_config()
    ds = load_hf_split(REPO_ID, None, "train", cfg)
    records, stats = normalize_alpaca(ds)
    splits = split_vi_alpaca(records, cfg.seed)
    meta = {
        "repo_id": REPO_ID,
        "revision": REVISIONS[REPO_ID],
        "license": "không ghi trên trang dataset — cần kiểm tra trước khi dùng công khai",
        "seed": cfg.seed,
        "split_rule": f"theo dòng, val={N_VAL}, test={N_TEST}, còn lại train",
        "stats": stats,
        "counts": {s: len(splits[s]) for s in SPLITS},
    }
    return splits, meta


def load_vi_alpaca(split: str = "train", cfg: Config | None = None) -> list[AlpacaRecord]:
    """Đọc vi-alpaca đã xử lý từ data/processed/vi_alpaca/<split>.jsonl."""
    if split not in SPLITS:
        raise ValueError(f"split phải thuộc {SPLITS}, nhận {split!r}")
    return load_split(NAME, split, AlpacaRecord, cfg)
