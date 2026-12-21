"""Bước lấy ngữ cảnh: dựng truy vấn từ Plan, gộp xoay vòng, khử trùng, trần top_k, ngân sách token."""

from __future__ import annotations

import pytest
from pipeline_testkit import P1, P2, P3, FakeRetriever, chunk

from agents.common import fit_passages
from core.schemas import Plan, Query, SubQuery
from pipeline.retrieval import (
    build_queries,
    given_context,
    merge_round_robin,
    retrieve_context,
    validate_given,
)


def _plan(query, *subs):
    return Plan(query_id=query.id, sub_queries=[SubQuery(id=i, text=t, depends_on=d) for i, t, d in subs])


# ---------------------------------------------------------------- build_queries


def test_no_plan_uses_question_only(query):
    qs = build_queries(query, None, include_question=False)
    assert [(q.source, q.text) for q in qs] == [("question", query.text)]


def test_plan_same_as_question_is_deduplicated(query):
    plan = _plan(query, ("s1", "  đồng hồ cát được dùng trên biển từ thế kỷ nào ", []))
    assert [q.source for q in build_queries(query, plan)] == ["question"]


def test_question_first_then_execution_order(query):
    # s2 phụ thuộc s3 → execution_order: s1, s3, s2
    plan = _plan(query, ("s1", "Đồng hồ cát là gì?", []), ("s2", "Ai dùng đồng hồ cát?", ["s3"]),
                 ("s3", "Thế kỷ 14 có sự kiện gì?", []))
    qs = build_queries(query, plan)
    assert [q.source for q in qs] == ["question", "s1", "s3", "s2"]


def test_include_question_false_keeps_sub_queries_only(query):
    plan = _plan(query, ("s1", "Đồng hồ cát là gì?", []), ("s2", "Ai dùng đồng hồ cát?", []))
    assert [q.source for q in build_queries(query, plan, include_question=False)] == ["s1", "s2"]


# ---------------------------------------------------------------- merge_round_robin


def test_round_robin_order_dedup_and_limit():
    a = [chunk("a", "a1", 0), chunk("a", "a2", 1), chunk("x", "x")]
    b = [chunk("b", "b1", 0), chunk("x", "x"), chunk("b", "b2", 1)]
    selected, dup = merge_round_robin([a, b], limit=5)
    assert [(p.id, qi, rank) for p, qi, rank in selected] == [
        ("a#0", 0, 1), ("b#0", 1, 1), ("a#1", 0, 2), ("x#0", 1, 2), ("b#1", 1, 3)]
    assert dup == 1  # x#0 của truy vấn a ở hạng 3
    selected, _ = merge_round_robin([a, b], limit=3)
    assert [p.id for p, _, _ in selected] == ["a#0", "b#0", "a#1"]


def test_round_robin_keeps_different_chunks_of_same_passage():
    # khử trùng theo chunk id, không theo passage gốc
    selected, dup = merge_round_robin([[chunk("p", "c0", 0), chunk("p", "c1", 1)]], limit=5)
    assert [p.id for p, _, _ in selected] == ["p#0", "p#1"] and dup == 0


def test_round_robin_empty():
    assert merge_round_robin([[], []], limit=5) == ([], 0)


# ---------------------------------------------------------------- retrieve_context


def test_retrieve_context_one_batch_call_and_total_cap(cfg, query):
    k = cfg.retriever.top_k
    table = {
        query.text: [chunk(f"q{i}", f"Câu hỏi gốc đoạn {i}.") for i in range(k)],
        "Đồng hồ cát là gì?": [chunk(f"s{i}", f"Truy vấn con đoạn {i}.") for i in range(k)],
    }
    r = FakeRetriever(table)
    plan = _plan(query, ("s1", "Đồng hồ cát là gì?", []))
    passages, info = retrieve_context(r, query, plan, cfg)
    assert r.calls == [([query.text, "Đồng hồ cát là gì?"], k)]  # một lần, k mỗi truy vấn
    assert len(passages) == k  # trần TỔNG = top_k
    assert [p.id for p in passages] == ["q0#0", "s0#0", "q1#0", "s1#0", "q2#0"]
    assert [h["query"] for h in info.hits] == ["question", "s1", "question", "s1", "question"]
    assert [h["rank"] for h in info.hits] == [1, 1, 2, 2, 3]
    assert info.source == "retriever" and info.k == k and info.n_candidates == 2 * k
    assert [q.source for q in info.queries] == ["question", "s1"]


def test_retrieve_context_records_passage_id_and_score(cfg, query, retriever):
    passages, info = retrieve_context(retriever, query, None, cfg)
    assert [p.id for p in passages] == ["pa#0", "pb#0", "pc#0"]  # giữ thứ tự của retriever, không xáo
    assert info.hits[0] == {"chunk_id": "pa#0", "passage_id": "pa", "score": 0.9, "query": "question",
                            "rank": 1, "source": "Vietnamese_RAG/viQuAD"}
    assert info.truncated == [] and info.dropped == [] and info.passage_tokens_est > 0


def test_retrieve_context_fits_token_budget_and_agents_see_same_list(cfg, query):
    long = "Câu dài về đồng hồ cát và biển cả. " * 60  # ~2.100 ký tự ≈ 700 token ước lượng
    r = FakeRetriever(default=[chunk(f"p{i}", long) for i in range(5)])
    passages, info = retrieve_context(r, query, None, cfg)
    assert info.passage_tokens_est <= cfg.agents.max_passage_tokens
    assert info.truncated == ["p2#0"] and info.dropped == ["p3#0", "p4#0"]
    assert passages[-1].text.endswith(" …")
    # agent cắt lại với cùng trần → không đổi gì: Writer/Critic/Editor thấy cùng một danh sách
    again, fit_info = fit_passages(passages, cfg.agents.max_passage_tokens, cfg.agents.chars_per_token)
    assert again == passages and fit_info == {"truncated": [], "dropped": []}


def test_retrieve_context_empty_and_error(cfg, query):
    passages, info = retrieve_context(FakeRetriever(), query, None, cfg)
    assert passages == [] and info.hits == []
    with pytest.raises(RuntimeError, match="index hỏng"):
        retrieve_context(FakeRetriever(error=RuntimeError("index hỏng")), query, None, cfg)


def test_retrieve_context_with_real_retriever_class(cfg):
    """Retriever của M2 (HashEmbedder, corpus nhỏ) thoả interface pipeline cần."""
    from retriever.chunking import WhitespaceTokenCounter, chunk_corpus
    from retriever.corpus import CorpusPassage
    from retriever.embedder import HashEmbedder
    from retriever.index import DenseIndex
    from retriever.retriever import Retriever

    corpus = [CorpusPassage(id="p1", subset="viQuAD", text=P1), CorpusPassage(id="p2", subset="viQuAD", text=P2),
              CorpusPassage(id="p3", subset="expert", text=P3)]
    chunks = chunk_corpus(corpus, WhitespaceTokenCounter(), size=64, overlap=8)
    emb = HashEmbedder(dim=256)
    dense = DenseIndex(emb.encode_passages([c.text for c in chunks]), chunks, {"model": emb.name, "revision": "-"})
    r = Retriever(chunks, method="dense", dense=dense, embedder=emb, default_k=2)
    passages, info = retrieve_context(r, Query(id="q", text="đồng hồ cát ở biển"), None, cfg)
    assert len(passages) == 3  # k = cfg.retriever.top_k (5) nhưng corpus chỉ có 3 chunk
    assert passages[0].metadata["passage_id"] == "p1"
    assert info.hits[0]["passage_id"] == "p1"


# ---------------------------------------------------------------- ngữ cảnh cho sẵn


def test_given_context_keeps_order_no_count_cap(cfg):
    given = [chunk(f"g{i}", f"Đoạn cho sẵn số {i}.") for i in range(8)]  # nhiều hơn top_k
    passages, info = given_context(list(reversed(given)), cfg)
    assert [p.id for p in passages] == [p.id for p in reversed(given)]
    assert info.source == "given" and info.queries == [] and info.k is None
    assert [h["rank"] for h in info.hits] == list(range(1, 9))


def test_given_context_budget(cfg):
    long = "Câu dài về đồng hồ cát và biển cả. " * 60
    passages, info = given_context([chunk("a", long), chunk("b", long), chunk("c", long), chunk("d", long)], cfg)
    assert info.truncated == ["c#0"] and info.dropped == ["d#0"] and len(passages) == 3


@pytest.mark.parametrize("given, msg", [
    ([], "rỗng"),
    ([chunk("a", "x"), chunk("a", "y")], "trùng"),
    ([chunk("a", "  ")], "passage rỗng"),
])
def test_validate_given_rejects_bad_input(given, msg):
    with pytest.raises(ValueError, match=msg):
        validate_given(given)
