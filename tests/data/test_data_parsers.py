"""Test hàm parse trên dòng giả lập theo đúng định dạng thật (không cần tải dữ liệu)."""

import pytest

from data.eval_rag import normalize_eval_rag, parse_eval_prompt
from data.schemas import passage_id
from data.vi_alpaca import normalize_alpaca, split_vi_alpaca
from data.vietnamese_rag import (
    group_key,
    make_passages,
    parse_bkai,
    parse_expert,
    parse_legal,
    parse_numpy_answers,
    parse_viquad,
    split_expert_claims,
    split_viquad_contexts,
    strip_context_prefix,
)

# ---------------------------------------------------------------- vi-alpaca


def test_normalize_alpaca_drops_empty_and_duplicates():
    rows = [
        {"instruction": "Dịch", "input": "", "output": "OK"},
        {"instruction": "Dịch", "input": "", "output": "OK"},       # trùng
        {"instruction": "Viết", "input": "x", "output": "   "},     # output rỗng
        {"instruction": " Tóm tắt ", "input": "văn bản", "output": "ngắn\r\n"},
    ]
    recs, stats = normalize_alpaca(rows)
    assert [r.id for r in recs] == ["alpaca-00000", "alpaca-00003"]  # id theo số dòng gốc
    assert recs[1].instruction == "Tóm tắt" and recs[1].output == "ngắn"
    assert stats == {"raw": 4, "dropped_empty": 1, "dropped_duplicate": 1, "kept": 2}


def test_split_vi_alpaca_sizes():
    rows = [{"instruction": f"i{i}", "input": "", "output": "o"} for i in range(2500)]
    recs, _ = normalize_alpaca(rows)
    s = split_vi_alpaca(recs, seed=42)
    assert (len(s["train"]), len(s["val"]), len(s["test"])) == (500, 1000, 1000)


# ---------------------------------------------------------------- Vietnamese_RAG


def test_strip_context_prefix():
    assert strip_context_prefix("ngữ cảnh 3: Nội dung") == "Nội dung"
    assert strip_context_prefix("Bối cảnh 12:Nội dung") == "Nội dung"
    assert strip_context_prefix("Không có tiền tố") == "Không có tiền tố"


def test_make_passages_dedup_keeps_order():
    ps = make_passages(["B", "A", "B", "  ", "C"])
    assert [p.text for p in ps] == ["B", "A", "C"]


def test_split_expert_claims():
    raw = (
        "Bối cảnh 1: Câu một [1].\r\n"
        "Bối cảnh 2: Câu hai [2] [ số 8].\r\n\r\nĐoạn nối tiếp của câu hai [3, 4].\r\n/NA\r\n"
        "Ngữ cảnh 3: Muối [(NH4)2WO4] và [EMIM] [5-7].\r\n/NA"
    )
    assert split_expert_claims(raw) == [
        "Câu một.",
        "Câu hai.\n\nĐoạn nối tiếp của câu hai.",
        "Muối [(NH4)2WO4] và [EMIM].",
    ]
    assert split_expert_claims(None) == []
    assert split_expert_claims("Văn bản không có marker") == []


def test_parse_expert():
    row = {
        "system": "gpt4", "question": "Hỏi?", "revised_answer": "Đáp [1].",
        "revised_claims": "Bối cảnh 1: A [1].\r\nBối cảnh 2: B [2].",
        "field": "Âm nhạc", "spec_field": "x", "question_type": "y", "question_type_symbol": "I",
    }
    r = parse_expert(row, 7)
    assert r.id == "expert-00007" and r.subset == "expert"
    assert [p.text for p in r.passages] == ["A.", "B."]
    assert r.gold_passage_ids == [p.id for p in r.passages]
    assert r.answer == "Đáp [1]."  # giữ trích dẫn trong answer
    assert r.metadata["field"] == "Âm nhạc"
    assert group_key(r) == r.id
    assert parse_expert({**row, "revised_claims": None}, 8) is None


def test_parse_numpy_answers():
    assert parse_numpy_answers(
        "{'text': array(['Russell–Einstein'], dtype=object), 'answer_start': array([717])}"
    ) == ["Russell–Einstein"]
    # đáp án chứa "]" và dấu nháy, nhiều đáp án, xuống dòng giữa repr
    raw = "{'text': array(['con [đường] của', \"nhà O'Neil\"],\n      dtype=object), 'answer_start': array([1, 2])}"
    assert parse_numpy_answers(raw) == ["con [đường] của", "nhà O'Neil"]
    assert parse_numpy_answers("{'text': array([], dtype=object), 'answer_start': array([], dtype=int32)}") == []
    assert parse_numpy_answers("") == []


VIQUAD_CONTEXTS = "Ngữ cảnh 0: Einstein ký tuyên ngôn Russell–Einstein.\nNgữ cảnh 1: B.\n Ngữ cảnh 2: C.\n Ngữ cảnh 3: B."


def test_split_viquad_contexts():
    assert split_viquad_contexts(VIQUAD_CONTEXTS) == [
        "Einstein ký tuyên ngôn Russell–Einstein.", "B.", "C.", "B.",
    ]
    with pytest.raises(ValueError):
        split_viquad_contexts("Ngữ cảnh 0: A.\nNgữ cảnh 1: B.")


def _viquad_row(**kw):
    row = {
        "": 0, "id": "0008-0056-0004", "uit_id": "uit_001393", "title": "Albert Einstein",
        "question": "Einstein ký tuyên ngôn nào?",
        "answers": "{'text': array(['Russell–Einstein'], dtype=object), 'answer_start': array([20])}",
        "is_impossible": "False", "plausible_answers": "", "contexts": VIQUAD_CONTEXTS,
    }
    return {**row, **kw}


def test_parse_viquad_answerable():
    r = parse_viquad(_viquad_row(), 3)
    assert r.id == "viQuAD-00003" and r.answerable and r.answer == "Russell–Einstein"
    assert len(r.passages) == 3  # đoạn "B." trùng bị gộp
    assert r.gold_passage_ids == [r.passages[0].id]
    assert r.answer in r.passages[0].text
    assert r.metadata["source_id"] == "0008-0056-0004"
    assert group_key(r) == r.passages[0].id


def test_parse_viquad_unanswerable():
    r = parse_viquad(
        _viquad_row(
            is_impossible="True",
            answers="{'text': array([], dtype=object), 'answer_start': array([], dtype=int32)}",
            plausible_answers="{'text': array(['neutron'], dtype=object), 'answer_start': array([5])}",
        ),
        4,
    )
    assert not r.answerable and r.answer == "" and r.gold_passage_ids == []
    assert r.metadata["plausible_answers"] == ["neutron"]
    assert group_key(r) == r.passages[0].id  # vẫn nhóm theo đoạn chủ đề


def test_parse_viquad_bad_flag():
    with pytest.raises(ValueError):
        parse_viquad(_viquad_row(is_impossible="maybe"), 0)


@pytest.mark.parametrize("parse, subset", [(parse_legal, "LegalRAG"), (parse_bkai, "BKAI_RAG")])
def test_parse_context_list(parse, subset):
    row = {
        "question": "Hỏi?", "answer": "Đáp.",
        "context": [f"ngữ cảnh {i}: đoạn {i}" for i in range(1, 6)],
    }
    r = parse(row, 12)
    assert r.id == f"{subset}-00012" and r.subset == subset
    assert [p.text for p in r.passages] == [f"đoạn {i}" for i in range(1, 6)]
    assert r.gold_passage_ids == [passage_id("đoạn 1")]
    assert r.metadata.get("gold_noisy", False) == (subset == "LegalRAG")


# ---------------------------------------------------------------- EvalRAGData

NUMBERED_PROMPT = (
    "Hãy trả lời câu hỏi dựa trên ngữ cảnh:\n### Ngữ cảnh :\n"
    "- Ngữ cảnh 1: Đoạn A.\n- Ngữ cảnh 2: Đoạn B\nnhiều dòng.\n"
    "### Câu hỏi :\nCâu hỏi gì?\n\n### Trả lời :\n"
)
BLOCK_PROMPT = (
    "Hãy trả lời câu hỏi dựa trên ngữ cảnh:\n### Ngữ cảnh :\nMột khối văn bản.\nDòng hai.\n\n"
    "### Câu hỏi :\nHỏi?\n\n### Trả lời :\n"
)


def test_parse_eval_prompt_numbered():
    instr, ctxs, q, numbered = parse_eval_prompt(NUMBERED_PROMPT)
    assert instr == "Hãy trả lời câu hỏi dựa trên ngữ cảnh:"
    assert ctxs == ["Đoạn A.", "Đoạn B\nnhiều dòng."]
    assert q == "Câu hỏi gì?" and numbered


def test_parse_eval_prompt_block():
    _, ctxs, q, numbered = parse_eval_prompt(BLOCK_PROMPT)
    assert ctxs == ["Một khối văn bản.\nDòng hai."] and q == "Hỏi?" and not numbered


def test_parse_eval_prompt_bad():
    with pytest.raises(ValueError):
        parse_eval_prompt("không theo khuôn")


def test_normalize_eval_rag():
    rows = [{"prompt": NUMBERED_PROMPT, "answer": "Đáp", "system": "sys", "checked": True}]
    (s,) = normalize_eval_rag(rows)
    assert s.id == "evalrag-000" and s.row_index == 0 and len(s.passages) == 2
    assert s.metadata["numbered_contexts"] is True and s.metadata["checked"] is True
