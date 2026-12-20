import pytest

from agents.common import (
    REFUSAL_TEXT,
    bigram_coverage,
    contains_refusal,
    estimate_tokens,
    find_in_passages,
    fit_passages,
    format_passages,
    is_refusal,
    normalize_for_match,
    parse_citations,
    postprocess_answer,
    span_in_text,
    vietnamese_ratio,
)
from core.schemas import Passage


def _p(i, text):
    return Passage(id=f"p{i}", text=text, source="t")


# ---------------------------------------------------------------- câu từ chối


@pytest.mark.parametrize(
    "text",
    [
        REFUSAL_TEXT,
        "  " + REFUSAL_TEXT.upper(),
        REFUSAL_TEXT + " [1]",                 # model hay gắn [k] thừa vào câu từ chối
        REFUSAL_TEXT.rstrip(".") + "!",
        REFUSAL_TEXT + " Tài liệu chỉ nói về đồng hồ mặt trời.",
    ],
)
def test_is_refusal_tolerant(text):
    assert is_refusal(text)


@pytest.mark.parametrize(
    "text",
    ["Đồng hồ cát được dùng từ thế kỷ 14 [1].", "Tôi không tìm thấy", "", "Không có thông tin."],
)
def test_is_refusal_negative(text):
    assert not is_refusal(text)


def test_contains_refusal_in_middle():
    text = "Đồng hồ cát xuất hiện ở châu Âu [1]. " + REFUSAL_TEXT
    assert contains_refusal(text) and not is_refusal(text)


def test_normalize_removes_citations_and_punctuation():
    assert normalize_for_match("Hà  Nội [1, 2], thủ đô!") == "hà nội thủ đô"


# ---------------------------------------------------------------- trích dẫn


def test_parse_citations_formats_and_order():
    c = parse_citations("A [2]. B [1][3]. C [1, 2]. D [2-3]. E [3–1]?", 3)
    assert c.cited == [2, 1, 3]
    assert c.invalid == []
    assert c.text.startswith("A [2]. B [1][3]")


def test_parse_citations_removes_invalid():
    c = parse_citations("A [4]. B [1, 5]. C [0] và [EMIM] giữ nguyên.", 3)
    assert c.cited == [1]
    assert c.invalid == [4, 5, 0]
    assert c.text == "A. B [1]. C và [EMIM] giữ nguyên."


def test_parse_citations_huge_range_not_expanded():
    c = parse_citations("X [1-100].", 3)
    assert c.cited == [1] and c.invalid == [100]


# ---------------------------------------------------------------- hậu xử lý câu trả lời


def test_postprocess_answer_maps_ids():
    ps = [_p(1, "a"), _p(2, "b"), _p(3, "c")]
    a = postprocess_answer("  Ý một [3]. Ý hai [1][3].\n", ps)
    assert a.text == "Ý một [3]. Ý hai [1][3]."
    assert a.passage_ids == ["p3", "p1"]
    assert a.info["refused"] is False and a.info["no_citation"] is False


def test_postprocess_answer_refusal_normalized():
    a = postprocess_answer(REFUSAL_TEXT + " [2]", [_p(1, "a"), _p(2, "b")])
    assert a.text == REFUSAL_TEXT
    assert a.passage_ids == []
    assert a.info["refused"] is True
    assert "refusal_normalized_from" in a.info


def test_postprocess_answer_empty_is_refusal_fallback():
    a = postprocess_answer("   ", [_p(1, "a")])
    assert a.text == REFUSAL_TEXT and a.info["fallback"] == "empty_output"


def test_postprocess_answer_flags():
    a = postprocess_answer("Câu trả lời không có trích dẫn. " + REFUSAL_TEXT, [_p(1, "a")])
    assert a.info["no_citation"] and a.info["mixed_refusal"]
    assert a.passage_ids == []


# ---------------------------------------------------------------- bằng chứng / span


def test_find_in_passages_tolerates_small_edits():
    ps = [_p(1, "Đồng hồ mặt trời rất cổ."), _p(2, "Việc sử dụng đồng hồ cát ở biển được thấy từ thế kỷ 14. Câu khác.")]
    assert find_in_passages("Việc sử dụng đồng hồ cát ở biển được thấy từ thế kỷ 14", ps) == 2
    assert find_in_passages("việc sử dụng đồng hồ cát ở biển được thấy từ thế kỷ thứ 14", ps) == 2
    assert find_in_passages("Đồng hồ cát được phát minh ở Trung Quốc năm 1200", ps) is None
    assert find_in_passages("thế kỷ", ps) is None  # quá ngắn để làm bằng chứng


def test_bigram_coverage_and_span():
    assert bigram_coverage("thế kỷ 14", "từ thế kỷ 14.") == 1.0
    assert bigram_coverage("", "x") == 0.0
    assert span_in_text("thế kỷ 14", "Dùng từ Thế kỷ 14 [1].")
    assert not span_in_text("thế kỷ 15", "Dùng từ thế kỷ 14.")
    assert not span_in_text("", "abc")


def test_vietnamese_ratio():
    assert vietnamese_ratio("Đồng hồ cát được dùng trên biển từ thế kỷ mười bốn.") > 0.4
    assert vietnamese_ratio("The hourglass was used at sea from the 14th century.") == 0.0


# ---------------------------------------------------------------- token / passages


def test_estimate_tokens_rounds_up():
    assert estimate_tokens("a" * 7, 3.0) == 3
    assert estimate_tokens("", 3.0) == 0


def test_format_passages_numbers_in_order():
    assert format_passages([_p(1, " a "), _p(2, "b")]) == "[1] a\n\n[2] b"


def test_fit_passages_keeps_all_when_budget_enough():
    ps = [_p(i, "x" * 30) for i in range(3)]
    kept, info = fit_passages(ps, 1000, 3.0)
    assert kept == ps and info == {"truncated": [], "dropped": []}


def test_fit_passages_truncates_then_drops():
    sentence = "Câu này dài vừa phải để thử cắt. "
    ps = [_p(1, sentence * 10), _p(2, sentence * 40), _p(3, "ngắn")]
    kept, info = fit_passages(ps, 250, 3.0)
    assert [p.id for p in kept] == ["p1", "p2"]
    assert info == {"truncated": ["p2"], "dropped": ["p3"]}
    assert kept[1].text.endswith(" …")
    assert kept[1].text[:-2].rstrip().endswith(".")  # cắt ở ranh giới câu
    total = sum(estimate_tokens(f"[{i + 1}] {p.text}\n\n", 3.0) for i, p in enumerate(kept))
    assert total <= 250
    assert ps[1].text == sentence * 40  # không sửa passage gốc


def test_fit_passages_drops_tiny_remainder():
    ps = [_p(1, "x" * 600), _p(2, "y" * 600)]
    kept, info = fit_passages(ps, 230, 3.0)  # còn ~27 token cho p2 → bỏ hẳn
    assert [p.id for p in kept] == ["p1"]
    assert info == {"truncated": [], "dropped": ["p2"]}


# ---------------------------------------------------------------- tách câu / trích đoạn


def test_split_sentences_keeps_citation_with_sentence():
    from agents.common import split_sentences

    text = "Câu một có hiệu lực năm 2001. [3] Câu hai nói về tàu biển [1][2].\n- Ý gạch đầu dòng thứ ba"
    assert split_sentences(text) == [
        "Câu một có hiệu lực năm 2001. [3]",
        "Câu hai nói về tàu biển [1][2].",
        "- Ý gạch đầu dòng thứ ba",
    ]
    assert split_sentences("") == []
    assert split_sentences("Giá 1.000 đồng [1].") == ["Giá 1.000 đồng [1]."]


def test_clean_quote():
    from agents.common import clean_quote

    assert clean_quote("[3] Tháng 2  năm\n2001.") == "Tháng 2 năm 2001."
    long = "chữ " * 200
    assert len(clean_quote(long, 50)) == 50 and clean_quote(long, 50).endswith("…")


def test_is_refusal_without_subject():
    # model đôi khi viết thiếu chữ "Tôi" ở đầu câu từ chối
    assert is_refusal("Không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này.")
    assert contains_refusal("Ý một [1]. Không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này.")
