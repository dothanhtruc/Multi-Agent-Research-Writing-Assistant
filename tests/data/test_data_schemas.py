import unicodedata

import pytest
from pydantic import ValidationError

from core.schemas import Passage, Query
from data.schemas import EvalRagSample, RagPassage, RagRecord, clean_text, passage_id


def _rec(**kw):
    p1, p2 = RagPassage.from_text("Đoạn một."), RagPassage.from_text("Đoạn hai.")
    base = dict(
        id="viQuAD-00001", subset="viQuAD", question="Hỏi gì?", answer="Đáp án",
        passages=[p1, p2], gold_passage_ids=[p1.id],
    )
    return RagRecord(**{**base, **kw})


def test_clean_text_nfc_newlines_invisible():
    nfd = unicodedata.normalize("NFD", "Tiếng Việt")
    assert nfd != "Tiếng Việt"
    assert clean_text(f"  {nfd}\r\ndòng​ hai﻿ ") == "Tiếng Việt\ndòng hai"
    assert clean_text(None) == ""


def test_passage_id_stable_and_normalized():
    a = passage_id("Hà Nội")
    assert a == passage_id(unicodedata.normalize("NFD", " Hà Nội "))
    assert a != passage_id("Hà Nam")
    assert len(a) == 12


def test_rag_record_valid_and_core_mapping():
    r = _rec()
    q = r.to_query()
    assert isinstance(q, Query) and q.id == r.id and q.text == "Hỏi gì?"
    assert q.metadata == {"source": "Vietnamese_RAG/viQuAD"}  # không lộ nhãn
    ps = r.to_passages()
    assert all(isinstance(p, Passage) for p in ps)
    assert [p.id for p in ps] == [p.id for p in r.passages]
    assert {p.source for p in ps} == {"Vietnamese_RAG/viQuAD"}
    assert all(not p.metadata for p in ps)  # không có cờ gold


def test_rag_record_unanswerable():
    r = _rec(answer="", answerable=False, gold_passage_ids=[])
    assert not r.answerable


@pytest.mark.parametrize(
    "kw",
    [
        dict(gold_passage_ids=["khong-co"]),                 # gold không nằm trong passages
        dict(answer=""),                                      # answerable nhưng answer rỗng
        dict(answerable=False),                               # không trả lời được nhưng còn answer/gold
        dict(passages=[]),                                    # không có passage
        dict(subset="khac"),                                  # bộ con lạ
    ],
)
def test_rag_record_invalid(kw):
    with pytest.raises(ValidationError):
        _rec(**kw)


def test_rag_record_duplicate_passage_ids():
    p = RagPassage.from_text("x")
    with pytest.raises(ValidationError):
        _rec(passages=[p, p], gold_passage_ids=[p.id])


def test_eval_sample_core_mapping():
    s = EvalRagSample(
        id="evalrag-000", row_index=0, question="Q?", answer="A",
        passages=[RagPassage.from_text("ngữ cảnh")],
    )
    assert s.to_query().metadata == {"source": "EvalRAGData"}
    assert s.to_passages()[0].source == "EvalRAGData"
