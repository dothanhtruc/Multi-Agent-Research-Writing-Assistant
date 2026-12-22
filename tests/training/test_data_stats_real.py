"""Fingerprint split vi-alpaca đã commit (docs/results/m5_data_fingerprint.json) phải khớp dữ liệu M1 hiện tại.

Notebook Colab so dữ liệu trong bundle với chính file này; nếu test này hỏng thì phải chạy lại
scripts/m5_data_stats.py và đóng gói lại bundle. Tự skip nếu chưa có data/processed/vi_alpaca.
"""

from __future__ import annotations

import importlib.util
import json

import pytest

from core.config import PROJECT_ROOT, load_config
from data.store import dataset_dir

pytestmark = pytest.mark.data

CFG = load_config()
RESULTS = PROJECT_ROOT / "docs" / "results"


def _script():
    spec = importlib.util.spec_from_file_location("m5_data_stats", PROJECT_ROOT / "scripts" / "m5_data_stats.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def saved_fingerprint():
    if not (dataset_dir("vi_alpaca", CFG) / "train.jsonl").exists():
        pytest.skip("chưa có data/processed/vi_alpaca (chạy scripts/prepare_data.py)")
    return json.loads((RESULTS / "m5_data_fingerprint.json").read_text(encoding="utf-8"))


def test_fingerprint_matches_processed_data(saved_fingerprint):
    assert _script().fingerprint(CFG) == saved_fingerprint


def test_fingerprint_counts_match_m1(saved_fingerprint):
    counts = {s: v["count"] for s, v in saved_fingerprint["splits"].items()}
    assert counts == {"train": 48005, "val": 1000, "test": 1000}
    assert saved_fingerprint["revision"].startswith("77fd8f9")
    assert saved_fingerprint["seed"] == 42


def test_token_stats_consistent_with_fingerprint(saved_fingerprint):
    stats = json.loads((RESULTS / "m5_token_stats.json").read_text(encoding="utf-8"))
    assert stats["train"]["ids_sha256"] == saved_fingerprint["splits"]["train"]["ids_sha256"]
    assert stats["val"]["ids_sha256"] == saved_fingerprint["splits"]["val"]["ids_sha256"]
    assert stats["train"]["n_kept"] + len(stats["train"]["dropped_ids"]) == stats["train"]["n"]
    assert stats["subset"]["n"] == stats["subset"]["n_requested"] == 12_000
    assert stats["val"]["dropped_ids"] == []
    assert stats["chat_template_check"]["mismatches"] == 0
