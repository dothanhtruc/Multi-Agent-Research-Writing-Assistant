"""Fixture cho test M5: tokenizer Qwen2.5 thật (chỉ đọc cache trong data/raw/hub, không tải mạng)."""

from __future__ import annotations

import pytest

from core.config import load_config
from training.train_config import BASE_MODEL, BASE_REVISION


@pytest.fixture(scope="session")
def qwen_tokenizer():
    """Tokenizer ở đúng revision ghim. Skip nếu chưa có transformers hoặc chưa có cache
    (tải bằng `python scripts/m5_data_stats.py`)."""
    transformers = pytest.importorskip("transformers")
    from data.hub import configure_hub_cache

    configure_hub_cache(load_config())
    try:
        return transformers.AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, local_files_only=True)
    except OSError as e:  # chưa có trong cache
        pytest.skip(f"chưa có tokenizer {BASE_MODEL}@{BASE_REVISION[:7]} trong data/raw/hub: {e}")
