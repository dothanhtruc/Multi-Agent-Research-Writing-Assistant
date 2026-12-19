"""Metric truy xuất trên ví dụ tính tay."""

from __future__ import annotations

import pytest

from retriever.metrics import (
    QueryResult,
    aggregate,
    hit_at_k,
    mrr_at_k,
    recall_at_k,
    recall_max_at_k,
    unique_in_order,
)


def test_unique_in_order():
    assert unique_in_order(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]


def test_hit_recall_mrr_by_hand():
    # top-5 chunk thuộc passage a, b, a, c, d; gold = {c, x}
    ranked = ["a", "b", "a", "c", "d"]
    gold = {"c", "x"}
    assert hit_at_k(ranked, gold, 1) == 0.0
    assert hit_at_k(ranked, gold, 3) == 0.0
    assert hit_at_k(ranked, gold, 5) == 1.0
    assert recall_at_k(ranked, gold, 3) == 0.0
    assert recall_at_k(ranked, gold, 5) == 0.5
    assert mrr_at_k(ranked, gold, 10) == pytest.approx(1 / 4)  # chunk thứ 4
    assert mrr_at_k(ranked, gold, 3) == 0.0


def test_many_chunks_of_one_passage_count_once():
    ranked = ["g", "g", "g"]
    assert recall_at_k(ranked, {"g", "h"}, 3) == 0.5
    assert hit_at_k(ranked, {"g", "h"}, 3) == 1.0


def test_recall_empty_gold_raises():
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), 1)


def test_recall_max():
    assert recall_max_at_k(6, 1) == pytest.approx(1 / 6)
    assert recall_max_at_k(6, 5) == pytest.approx(5 / 6)
    assert recall_max_at_k(6, 10) == 1.0
    assert recall_max_at_k(1, 1) == 1.0


def test_aggregate_macro_micro_and_excludes_unanswerable():
    results = [
        QueryResult("expert-1", "expert", frozenset({"e1", "e2"}), ("e1", "z", "e2")),
        QueryResult("viQuAD-1", "viQuAD", frozenset({"v"}), ("v", "z", "y")),
        QueryResult("viQuAD-2", "viQuAD", frozenset({"v2"}), ("z", "z", "v2")),
        QueryResult("viQuAD-3", "viQuAD", frozenset(), ("v", "z", "y")),  # không trả lời được → bỏ
    ]
    rows = {r["group"]: r for r in aggregate(results, ks=(1, 3))}
    assert list(rows) == ["expert", "viQuAD", "macro", "micro"]
    assert rows["expert"]["n"] == 1 and rows["viQuAD"]["n"] == 2 and rows["micro"]["n"] == 3

    assert rows["expert"]["hit@1"] == 1.0
    assert rows["expert"]["recall@1"] == 0.5
    assert rows["expert"]["recall@3"] == 1.0
    assert rows["expert"]["recall_max@1"] == 0.5
    assert rows["viQuAD"]["hit@1"] == 0.5
    assert rows["viQuAD"]["hit@3"] == 1.0
    assert rows["viQuAD"]["mrr@10"] == pytest.approx((1 + 1 / 3) / 2)

    assert rows["macro"]["hit@1"] == pytest.approx((1.0 + 0.5) / 2)
    assert rows["micro"]["hit@1"] == pytest.approx(2 / 3)
    assert rows["macro"]["recall@1"] == pytest.approx(0.5)
    assert rows["micro"]["recall@1"] == pytest.approx((0.5 + 1 + 0) / 3)


def test_aggregate_empty():
    assert aggregate([QueryResult("q", "viQuAD", frozenset(), ("a",))]) == []
