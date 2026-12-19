"""Chunking: tách câu, biên, overlap, cắt cứng câu quá dài, map chunk → passage gốc.

Dùng WhitespaceTokenCounter (token = chuỗi không có khoảng trắng) để số token tính tay được.
"""

from __future__ import annotations

import pytest

from data.schemas import RagPassage, RagRecord
from retriever.chunking import WhitespaceTokenCounter, chunk_corpus, chunk_passage, split_units
from retriever.corpus import CorpusPassage, corpus_from_records

WS = WhitespaceTokenCounter()


def _p(text: str, pid: str = "p1", subset: str = "viQuAD") -> CorpusPassage:
    return CorpusPassage(id=pid, text=text, subset=subset)


def _units(text: str) -> list[str]:
    return [text[s:e] for s, e in split_units(text)]


def _sentences(n: int, words: int = 5) -> str:
    """n câu, mỗi câu đúng `words` token: "S0w1 S0w2 S0w3 S0w4 S0end." ..."""
    return " ".join(" ".join(f"S{i}w{j}" for j in range(1, words)) + f" S{i}end." for i in range(n))


# ---------------------------------------------------------------- tách câu


def test_split_units_lines_then_sentences():
    text = "Câu một. Câu hai!\nDòng hai không dấu\n\n  Câu ba? Hết."
    assert _units(text) == ["Câu một.", "Câu hai!", "Dòng hai không dấu", "Câu ba?", "Hết."]


def test_split_units_does_not_break_abbreviations_and_numbering():
    text = "Theo Điều 5. Phạm vi tại TP. Hồ Chí Minh, v.v. và nhiều nơi. Năm 2020. Sau đó “xong.” Rồi hết"
    assert _units(text) == [
        "Theo Điều 5. Phạm vi tại TP. Hồ Chí Minh, v.v. và nhiều nơi.",
        "Năm 2020.",
        "Sau đó “xong.”",
        "Rồi hết",
    ]


def test_split_units_empty():
    assert split_units("") == []
    assert split_units("  \n \n") == []


# ---------------------------------------------------------------- chunk


def test_short_passage_is_one_chunk():
    p = _p("Một đoạn ngắn. Chỉ có vài từ.")
    [c] = chunk_passage(p, WS, size=10, overlap=2)
    assert (c.id, c.passage_id, c.index, c.n_chunks) == ("p1#0", "p1", 0, 1)
    assert (c.char_start, c.char_end, c.text) == (0, len(p.text), p.text)
    assert c.n_tokens == 7 and c.subset == "viQuAD"


def test_passage_exactly_at_size_is_not_split():
    p = _p(_sentences(2))  # 10 token
    assert len(chunk_passage(p, WS, size=10, overlap=3)) == 1


def test_long_passage_respects_size_and_sentence_overlap():
    p = _p(_sentences(10))  # 10 câu × 5 token = 50 token
    chunks = chunk_passage(p, WS, size=12, overlap=5)
    # mỗi chunk = 2 câu (10 token); chunk sau bắt đầu lại bằng câu cuối của chunk trước
    assert len(chunks) == 9
    for i, c in enumerate(chunks):
        assert c.id == f"p1#{i}" and c.index == i and c.n_chunks == 9
        assert c.text == p.text[c.char_start : c.char_end]
        assert c.n_tokens == WS.count(c.text) <= 12
        assert c.text.startswith(f"S{i}w1") and c.text.endswith(f"S{i + 1}end.")
    for a, b in zip(chunks, chunks[1:]):
        assert b.char_start < a.char_end  # có overlap
        assert p.text[b.char_start : a.char_end] == a.text.split(". ")[-1]  # overlap đúng một câu


def test_no_overlap_when_zero():
    p = _p(_sentences(10))
    chunks = chunk_passage(p, WS, size=12, overlap=0)
    assert len(chunks) == 5
    for a, b in zip(chunks, chunks[1:]):
        assert b.char_start > a.char_end


def test_overlap_smaller_than_a_sentence_gives_no_overlap():
    p = _p(_sentences(4))  # câu 5 token > overlap 3 → không lấy được câu nào làm overlap
    chunks = chunk_passage(p, WS, size=10, overlap=3)
    assert [c.text.count(".") for c in chunks] == [2, 2]
    assert chunks[1].char_start > chunks[0].char_end


def test_every_sentence_is_covered():
    p = _p(_sentences(13, words=4) + "\nDòng cuối không dấu chấm")
    chunks = chunk_passage(p, WS, size=9, overlap=4)
    for s, e in split_units(p.text):
        assert any(c.char_start <= s and e <= c.char_end for c in chunks), p.text[s:e]


def test_sentence_longer_than_size_is_hard_split_by_tokens():
    words = [f"t{i}" for i in range(30)]
    p = _p(" ".join(words))  # một câu 30 token, không dấu câu
    chunks = chunk_passage(p, WS, size=10, overlap=2)
    # cửa sổ 10 token, bước 8: [0,10) [8,18) [16,26) [24,30)
    assert [c.text.split() for c in chunks] == [words[0:10], words[8:18], words[16:26], words[24:30]]
    assert all(c.text == p.text[c.char_start : c.char_end] for c in chunks)


def test_hard_split_mixed_with_normal_sentences():
    long_sentence = " ".join(f"X{i}" for i in range(25)) + "."
    p = _p(f"Mở đầu ngắn. {long_sentence} Kết thúc ngắn.")
    chunks = chunk_passage(p, WS, size=10, overlap=2)
    assert all(c.n_tokens <= 10 for c in chunks)
    assert chunks[0].text.startswith("Mở đầu") and chunks[-1].text.endswith("Kết thúc ngắn.")
    assert "X0" in " ".join(c.text for c in chunks) and "X24." in " ".join(c.text for c in chunks)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_passage(_p("a b c"), WS, size=5, overlap=5)


# ---------------------------------------------------------------- map về passage gốc


def test_chunk_corpus_maps_back_to_passage_ids():
    passages = [_p(_sentences(6), "pa", "LegalRAG"), _p("Ngắn thôi.", "pb", "expert")]
    chunks = chunk_corpus(passages, WS, size=12, overlap=5)
    assert len({c.id for c in chunks}) == len(chunks)
    by_id = {p.id: p for p in passages}
    for c in chunks:
        assert by_id[c.passage_id].text[c.char_start : c.char_end] == c.text
        assert c.subset == by_id[c.passage_id].subset
    assert [c.passage_id for c in chunks] == ["pa"] * chunks[0].n_chunks + ["pb"]


def test_corpus_dedup_by_id_sorted():
    shared = RagPassage.from_text("Đoạn dùng chung cho hai câu hỏi.")
    r1 = RagRecord(id="LegalRAG-00001", subset="LegalRAG", question="q1", answer="a",
                   passages=[shared, RagPassage.from_text("Đoạn riêng một.")], gold_passage_ids=[shared.id])
    r2 = RagRecord(id="LegalRAG-00002", subset="LegalRAG", question="q2", answer="a",
                   passages=[RagPassage.from_text("Đoạn riêng hai."), shared], gold_passage_ids=[shared.id])
    corpus = corpus_from_records([r1, r2])
    assert len(corpus) == 3
    assert [p.id for p in corpus] == sorted(p.id for p in corpus)
    assert {p.subset for p in corpus} == {"LegalRAG"}
