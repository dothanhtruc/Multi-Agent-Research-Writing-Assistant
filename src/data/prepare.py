"""Dựng toàn bộ dữ liệu đã xử lý: tải (cache data/raw) → chuẩn hoá → chia split → ghi data/processed."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from core.config import Config, load_config
from data import eval_rag, vi_alpaca, vietnamese_rag
from data.store import save_dataset

BUILDERS: dict[str, Callable[[Config], tuple[dict[str, list[Any]], dict[str, Any]]]] = {
    vi_alpaca.NAME: vi_alpaca.build_vi_alpaca,
    vietnamese_rag.NAME: vietnamese_rag.build_vietnamese_rag,
    eval_rag.NAME: eval_rag.build_eval_rag_data,
}


def prepare(names: Iterable[str] | None = None, cfg: Config | None = None) -> dict[str, dict[str, Any]]:
    """Dựng các dataset trong `names` (mặc định: tất cả). Trả về meta của từng dataset."""
    import datasets

    cfg = cfg or load_config()
    names = list(names or BUILDERS)
    unknown = set(names) - set(BUILDERS)
    if unknown:
        raise ValueError(f"dataset không tồn tại: {sorted(unknown)}; có {list(BUILDERS)}")
    metas = {}
    for name in names:
        splits, meta = BUILDERS[name](cfg)
        meta["datasets_version"] = datasets.__version__
        save_dataset(name, splits, meta, cfg)
        metas[name] = meta
    return metas
