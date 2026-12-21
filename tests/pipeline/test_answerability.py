"""Cổng "trả lời được không" (pipeline.answerability_check, docs mục 8.12).

Sau khi Writer viết một câu trả lời, pipeline hỏi Critic chế độ refusal trên câu từ chối cố định: tài liệu có
câu trả lời không. Model nói rõ "không" (answer_found = false) → bản cuối là câu từ chối; còn lại → chạy tiếp
vòng Critic–Editor như khi tắt cổng.
"""

from __future__ import annotations

from pipeline_testkit import P1, QUESTION, FakeClock, ScriptedLLM, chunk, critic_json, plan_json, refusal_json

from agents import REFUSAL_TEXT
from core.config import load_config
from core.llm import LLMError
from core.schemas import Query
from pipeline import Pipeline
from pipeline.batch import result_row

ANSWER = "Đồng hồ cát được dùng trên biển từ thế kỷ 14 [1]."
PLAN_1 = plan_json(("s1", QUESTION, []))
ACCEPT = critic_json(("supported", P1))
NO_ANSWER = refusal_json(False)
FOUND = refusal_json(True, P1, 1)


def _cfg(**pipeline):
    return load_config(overrides={"pipeline": {"answerability_check": True, **pipeline}})


def _run(llm, retriever, cfg=None, logger=None, clock=None, passages=None):
    clock = clock or FakeClock()
    pipe = Pipeline(llm, retriever, logger, cfg or _cfg(), clock=clock, sleep=clock.sleep)
    return pipe.run(Query(id="q1", text=QUESTION), passages=passages)


def test_gate_off_by_default(retriever):
    assert load_config().pipeline.answerability_check is False
    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [ANSWER], "critic": [ACCEPT]})
    res = _run(llm, retriever, cfg=load_config())
    assert llm.n("critic_refusal") == 0 and res.answerability is None
    assert res.stop_reason == "accepted" and [s.step for s in res.steps] == ["planner", "retriever", "writer", "critic"]


def test_gate_refuses_when_model_finds_no_answer(retriever):
    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [ANSWER], "critic_refusal": [NO_ANSWER]})
    res = _run(llm, retriever)
    assert res.stop_reason == "unanswerable" and res.status == "ok"
    assert res.final.text == REFUSAL_TEXT and res.final.refused and res.final.passage_ids == []
    # Critic (chế độ refusal) đã chấp nhận đúng câu từ chối này → bản cuối được kiểm
    assert res.final_checked and res.final.num_rounds == 0
    assert [d.text for d in res.drafts] == [ANSWER] and res.n_edits == 0  # giữ bản nháp Writer để phân tích
    assert llm.n("critic") == 0 and llm.n("editor") == 0 and llm.n("critic_refusal") == 1
    assert res.answerability.decision == "refuse" and res.answerability.answer_found is False
    assert [s.step for s in res.steps] == ["planner", "retriever", "writer", "answerability"]
    assert res.llm_calls == 3


def test_gate_passes_when_answer_found(retriever):
    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [ANSWER], "critic_refusal": [FOUND], "critic": [ACCEPT]})
    res = _run(llm, retriever)
    assert res.stop_reason == "accepted" and res.final.text == ANSWER and res.final.num_rounds == 1
    gate = res.answerability
    assert gate.decision == "answer" and gate.answer_found is True and gate.evidence_passage == 1
    assert [s.step for s in res.steps] == ["planner", "retriever", "writer", "answerability", "critic"]
    assert llm.n("critic_refusal") == 1 and llm.n("critic") == 1 and res.llm_calls == 4


def test_gate_passes_when_quote_not_verified(retriever):
    # model nói có câu trả lời nhưng đoạn trích không khớp nguyên văn: cổng chỉ chặn khi model nói rõ "không"
    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [ANSWER], "critic": [ACCEPT],
                       "critic_refusal": [refusal_json(True, "một đoạn không có trong tài liệu", 2)]})
    res = _run(llm, retriever)
    assert res.answerability.decision == "answer" and res.answerability.evidence_passage is None
    assert res.stop_reason == "accepted" and res.final.text == ANSWER


def test_gate_skipped_when_writer_refuses(retriever):
    # vòng sửa đã hỏi đúng câu đó (Critic chế độ refusal) → không gọi thêm
    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [REFUSAL_TEXT], "critic_refusal": [NO_ANSWER]})
    res = _run(llm, retriever)
    assert res.answerability is None and llm.n("critic_refusal") == 1
    assert res.stop_reason == "accepted" and res.final.refused


def test_gate_unparsed_keeps_draft_and_degrades(retriever):
    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [ANSWER], "critic_refusal": ['{"evidence": "bị cắt'],
                       "critic": [ACCEPT]})
    res = _run(llm, retriever)
    assert res.answerability.decision == "unknown" and "answerability_unparsed" in res.warnings
    assert res.status == "degraded" and res.stop_reason == "accepted" and res.final.text == ANSWER
    assert llm.n("critic_refusal") == 1  # lỗi parse không retry (temperature 0)


def test_gate_llm_error_retried_then_keeps_draft(retriever):
    clock = FakeClock()
    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [ANSWER], "critic": [ACCEPT],
                       "critic_refusal": [LLMError("Không kết nối được Ollama")]})
    res = _run(llm, retriever, clock=clock)
    assert llm.n("critic_refusal") == 2 and clock.sleeps == [2.0]
    assert res.answerability.decision == "unknown" and "answerability_error" in res.warnings
    assert res.status == "degraded" and res.stop_reason == "accepted" and res.final.text == ANSWER


def test_gate_runs_without_revision_loop(retriever):
    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [ANSWER], "critic_refusal": [FOUND]})
    res = _run(llm, retriever, cfg=_cfg(max_rounds=0))
    assert res.stop_reason == "disabled" and llm.n("critic") == 0 and res.answerability.decision == "answer"
    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [ANSWER], "critic_refusal": [NO_ANSWER]})
    res = _run(llm, retriever, cfg=_cfg(max_rounds=0))
    assert res.stop_reason == "unanswerable" and res.final.refused


def test_gate_respects_deadline(retriever):
    clock = FakeClock()

    def slow_writer(prompt, params):
        clock.advance(200)
        return ANSWER

    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [slow_writer], "critic_refusal": [NO_ANSWER]})
    res = _run(llm, retriever, clock=clock)
    assert res.stop_reason == "deadline" and llm.n("critic_refusal") == 0 and res.final.text == ANSWER


def test_gate_with_given_context_and_logs(logger):
    given = [chunk("g1", P1)]
    llm = ScriptedLLM({"writer": [ANSWER], "critic_refusal": [NO_ANSWER]})
    res = _run(llm, None, logger=logger, passages=given)
    assert res.stop_reason == "unanswerable"
    recs = logger.read()
    assert [r["agent"] for r in recs] == ["context", "writer", "critic", "pipeline"]
    assert recs[2]["input"]["draft"]["text"] == REFUSAL_TEXT and recs[2]["meta"]["answer_found"] is False
    meta = recs[3]["meta"]
    assert meta["stop_reason"] == "unanswerable" and meta["answerability"]["decision"] == "refuse"
    assert result_row(res)["answerability"] == "refuse"
