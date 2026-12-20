"""Ví dụ tay của M3 (scripts/select_m3_examples.py): tái lập theo seed, khớp file đã commit, đúng
điều kiện từng nhóm. Cần data/processed/vietnamese_rag (tự skip nếu chưa có)."""

from __future__ import annotations

import importlib.util
import json

import pytest

from core.config import PROJECT_ROOT, load_config
from data.store import dataset_dir

pytestmark = pytest.mark.data

CFG = load_config()
SCRIPT = PROJECT_ROOT / "scripts" / "select_m3_examples.py"
EXAMPLES = PROJECT_ROOT / "docs" / "results" / "m3_examples.json"


@pytest.fixture(scope="module")
def selected():
    if not (dataset_dir("vietnamese_rag", CFG) / "train.jsonl").is_file():
        pytest.skip("chưa có data/processed/vietnamese_rag (chạy scripts/prepare_data.py)")
    spec = importlib.util.spec_from_file_location("select_m3_examples", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from data import load_vietnamese_rag

    records = load_vietnamese_rag("train")
    args = (CFG.seed, CFG.agents.max_passage_tokens, CFG.agents.chars_per_token)
    return records, mod.select(records, *args), mod.select(records, *args)


def test_reproducible_and_matches_committed_file(selected):
    _, first, second = selected
    assert first == second
    committed = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    assert committed["split"] == "train" and committed["seed"] == CFG.seed
    assert committed["examples"] == first


def test_groups_and_conditions(selected):
    records, examples, _ = selected
    by_id = {r.id: r for r in records}
    assert 5 <= len(examples) <= 10
    assert {e["group"] for e in examples} == {"chong_nhieu", "tu_choi", "tich_hop"}
    assert len({e["record_id"] for e in examples}) == len(examples)
    for e in examples:
        rec = by_id[e["record_id"]]  # chỉ lấy câu của split train
        assert e["est_passage_tokens"] <= CFG.agents.max_passage_tokens
        assert e["probe_drafts"]
        if e["group"] == "tu_choi":
            assert e["gold_passage_ids"] == [] and e["expected_writer"] == "refuse"
        else:
            assert rec.answerable and e["gold_passage_ids"] and e["expected_writer"] == "answer"
        if e["group"] == "chong_nhieu":
            assert len(e["passage_ids"]) - len(e["gold_passage_ids"]) >= 2  # có đoạn nhiễu
        if e["group"] == "tich_hop":
            assert len(e["gold_passage_ids"]) >= 3
