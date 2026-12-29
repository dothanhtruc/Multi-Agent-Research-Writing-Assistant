"""HTML của demo: escape, trích dẫn trỏ đúng đoạn, các loại kết quả hiện khác nhau."""

from __future__ import annotations

import re

import pytest
from pipeline_testkit import QUESTION, FakeRetriever, ScriptedLLM, chunk, refusal_json

from agents import REFUSAL_TEXT
from app import render
from app.examples import EXAMPLES
from app.preflight import Problem
from core.llm import LLMError
from core.schemas import ISSUE_TYPE_DESCRIPTIONS
from pipeline.result import DEGRADING_WARNINGS, StopReason

EVIL = "<script>alert(1)</script><img src=x onerror=alert(1)>"


def _html(run):
    return (render.step_cards(run.events, len(run.passages), running=not run.done)
            + render.answer_card(run.result) + render.passages_html(run.passages, run.result.final.passage_ids)
            + render.stats_html(run))


# ---------------------------------------------------------------- escape và trích dẫn


def test_everything_from_outside_is_escaped(make_engine, script, wait):
    llm = ScriptedLLM({**script, "writer": [f"Trả lời {EVIL} [1]."], "editor": [f"Sửa {EVIL} [1]."]})
    docs = [chunk("p", f"Đồng hồ cát {EVIL}", subset=EVIL)]
    html = _html(wait(make_engine(llm, FakeRetriever(default=docs)).start(QUESTION, "full")))
    assert "&lt;script&gt;" in html
    assert "<script" not in html and "<img" not in html
    assert "<script" not in render.problem_card(Problem("x", EVIL, EVIL, (EVIL,)))


def test_citations_link_to_passages():
    out = render.with_citations("A [1]. B [1, 3]. C [2-3]. D [9]. E [abc] [EMIM].", 3)
    assert re.findall(r'href="#doc-(\d)"', out) == ["1", "1", "3", "2", "3"]
    assert "[9]" in out and "[abc]" in out and "[EMIM]" in out


def test_doc_anchor_k_is_kth_passage(make_engine, script, wait):
    run = wait(make_engine(ScriptedLLM(script)).start(QUESTION, "full"))
    html = render.passages_html(run.passages, run.result.final.passage_ids)
    blocks = re.findall(r"<p class='text' id='doc-(\d)'>(.*?)</p>", html)
    assert [int(k) for k, _ in blocks] == [1, 2, 3]
    assert [t for _, t in blocks] == [render.esc(p.text) for p in run.result.passages]
    assert html.count("được trích") == html.count("<details class='doc' open>") == 1  # chỉ mở sẵn đoạn được trích


def test_diff_marks_removed_and_added():
    out = render.diff_html("một hai ba bốn", "một năm ba bốn")
    assert "<del>hai</del>" in out and "<ins>năm</ins>" in out and "ba bốn" in out
    # thay cả đoạn: hiện trọn hai bản, không trộn từng từ
    assert render.diff_html("một hai ba", REFUSAL_TEXT) == f"<del>một hai ba</del>\n<ins>{REFUSAL_TEXT}</ins>"
    assert "<b>" not in render.diff_html("<b>", "x")


# ---------------------------------------------------------------- các bước


def test_steps_show_plan_scores_issues_and_edit(make_engine, script, wait):
    run = wait(make_engine(ScriptedLLM(script)).start(QUESTION, "full"))
    html = render.step_cards(run.events, 3, running=False)
    for text in ("Ai phát minh đồng hồ cát?", "điểm 0,90", "Không có trong tài liệu", "vòng 2", "<del>", "Không thấy lỗi"):
        assert text in html
    assert "đang chạy" not in html


def test_running_step_is_shown(make_engine, script, wait):
    run = wait(make_engine(ScriptedLLM(script)).start(QUESTION, "full"))
    for n, e in enumerate(run.events, start=1):
        html = render.step_cards(run.events[:n], 3, running=True)
        assert ("đang chạy" in html) == (e.kind == "start")


# ---------------------------------------------------------------- loại kết quả


def _result(make_engine, wait, script, mode="fast", retriever=None, **over):
    return wait(make_engine(ScriptedLLM({**script, **over}), retriever).start(QUESTION, mode)).result


def test_answer_accepted_does_not_claim_correct(make_engine, wait, script):
    html = render.answer_card(_result(make_engine, wait, script, "full"))
    assert "không có nghĩa là câu trả lời đúng" in html and "result answer" in html


def test_fast_mode_says_unchecked(make_engine, wait, script):
    assert "không có bước kiểm tra" in render.answer_card(_result(make_engine, wait, script))


def test_refusal(make_engine, wait, script):
    res = _result(make_engine, wait, script, "full", writer=[REFUSAL_TEXT], critic_refusal=[refusal_json(False)])
    html = render.answer_card(res)
    assert render.answer_kind(res) == "refused" and "Hệ thống từ chối trả lời" in html


def test_partial_refusal_is_flagged(make_engine, wait, script):
    res = _result(make_engine, wait, script, writer=[f"Có vài ý [1]. {REFUSAL_TEXT}"])
    assert render.answer_kind(res) == "answer" and "đọc thận trọng" in render.answer_card(res)


def test_answer_without_citation_is_flagged(make_engine, wait, script):
    assert "không trích dẫn đoạn nào" in render.answer_card(_result(make_engine, wait, script, writer=["Thế kỷ 14."]))


def test_degraded(make_engine, wait, script):
    res = _result(make_engine, wait, script, "full", critic=[LLMError("hỏng")])
    html = render.answer_card(res)
    assert render.answer_kind(res) == "degraded" and render.WARNING_LABELS["critic_error"] in html


def test_no_passages(make_engine, wait, script):
    res = _result(make_engine, wait, script, retriever=FakeRetriever(default=[]))
    assert render.answer_kind(res) == "degraded" and "Không tìm được đoạn" in render.answer_card(res)


def test_error(make_engine, wait, script):
    assert render.answer_kind(_result(make_engine, wait, script, writer=[LLMError("hỏng")])) == "error"


def test_labels_cover_every_value_of_the_pipeline():
    from typing import get_args

    assert set(render.STOP_SHORT) == set(get_args(StopReason))
    assert set(render.ISSUE_LABELS) == set(ISSUE_TYPE_DESCRIPTIONS)
    # hai cảnh báo còn lại chỉ có khi bật pipeline.answerability_check, demo không bật
    assert DEGRADING_WARNINGS - set(render.WARNING_LABELS) == {"answerability_unparsed", "answerability_error"}


# ---------------------------------------------------------------- câu ví dụ


@pytest.fixture(scope="module")
def eval_sets():
    import json

    from core.config import PROJECT_ROOT

    root = PROJECT_ROOT / "docs" / "results"
    return [json.loads((root / f).read_text(encoding="utf-8")) for f in ("m6a_dev_set.json", "m6_eval_set.json")]


def test_examples_come_from_dev_not_test(eval_sets):
    dev, test = eval_sets
    questions = {i["id"]: i["question"] for i in dev["items"]}
    assert dev["split"] == "val" and 4 <= len(EXAMPLES) <= 6
    for ex in EXAMPLES:
        assert questions[ex.id] == ex.question
    assert not {ex.id for ex in EXAMPLES} & {i["id"] for i in test["items"]}
    assert not {ex.question for ex in EXAMPLES} & {i["question"] for i in test["items"]}
