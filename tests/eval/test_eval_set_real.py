"""Bộ eval M6 trên dữ liệu thật: dựng lại từ data/processed phải ra đúng file đã commit (fingerprint), và các
bất biến của bộ câu. Tự skip nếu chưa có data/processed/vietnamese_rag (chạy scripts/prepare_data.py).

Nếu test fingerprint hỏng: dữ liệu M1, quy tắc chọn, seed hoặc danh sách loại tay đã đổi. Không được dựng lại bộ
test sau khi đã chạy model trên nó (docs/design-decisions.md mục 10).
"""

from __future__ import annotations

import pytest

from agents.common import fit_passages
from core.config import load_config
from core.schemas import Passage
from data import load_vietnamese_rag
from data.store import dataset_dir
from data.vietnamese_rag import group_key
from eval import eval_set as es
from eval.layout import layout
from eval.review import EXCLUDED

pytestmark = pytest.mark.data

CFG = load_config()


@pytest.fixture(scope="module")
def test_records():
    if not (dataset_dir("vietnamese_rag", CFG) / "test.jsonl").exists():
        pytest.skip("chưa có data/processed/vietnamese_rag (chạy scripts/prepare_data.py)")
    return {r.id: r for r in load_vietnamese_rag("test", cfg=CFG)}


@pytest.fixture(scope="module")
def built(test_records):
    return es.select_items(list(test_records.values()), CFG)


def test_rebuild_matches_committed_eval_set(built):
    items, _ = built
    doc, saved = es.load_eval_set(layout("test", CFG).eval_set)
    assert es.fingerprint(items) == doc["fingerprint"]
    assert items == saved
    assert doc["excluded"] == dict(sorted(EXCLUDED.items()))


def test_counts_per_subtype(built):
    items, _ = built
    assert len(items) == 100
    for st in es.SUBTYPES:
        assert sum(it.subtype == st.name for it in items) == st.n
    assert {g: sum(it.group == g for it in items) for g in es.GROUPS} == {"noise": 34, "refusal": 33,
                                                                          "integration": 33}


def test_invariants(built, test_records):
    items, _ = built
    assert not {it.id for it in items} & set(EXCLUDED)
    keys = [group_key(test_records[it.id]) for it in items]
    assert len(set(keys)) == len(keys), "hai câu dùng chung một đoạn văn gốc"
    for it in items:
        rec = test_records[it.id]
        texts = {p.id: p.text for p in rec.passages}
        ctx = [Passage(id=i, text=texts[i], source=rec.source) for i in it.passage_ids]
        shown, info = fit_passages(ctx, CFG.agents.max_passage_tokens, CFG.agents.chars_per_token)
        assert not info["truncated"] and not info["dropped"] and len(shown) == len(ctx), it.id
        assert [it.passage_ids[k - 1] for k in it.gold_positions] == [i for i in it.passage_ids if i in it.gold_ids]
        if it.group == "noise":
            assert len(it.gold_ids) == 1 and len(it.passage_ids) >= 1 + es.MIN_DISTRACTORS
            assert es.answer_absent(it.reference, [p for p in rec.passages if p.id in set(it.passage_ids)
                                                   and p.id not in it.gold_ids], es.NOISE_OVERLAP_MAX)
        elif it.subtype == "refusal_missing":
            assert not set(it.removed_ids) & set(it.passage_ids)
            assert es.answer_absent(it.hidden_answer, [p for p in rec.passages if p.id in set(it.passage_ids)],
                                    es.MISSING_OVERLAP_MAX)
        elif it.subtype == "refusal_adversarial":
            assert not rec.answerable and it.plausible_answer
        else:
            assert es.MIN_CLAIMS <= len(it.key_points) <= es.MAX_CLAIMS


def test_val_eval_set_builds(test_records):
    val = load_vietnamese_rag("val", cfg=CFG)
    items, _ = es.select_items(val, CFG, counts={st.name: 3 for st in es.SUBTYPES}, excluded={})
    assert len(items) == 18 and not {it.id for it in items} & set(test_records)
