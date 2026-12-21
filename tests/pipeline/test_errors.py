"""Retry LLMError, xử lý lỗi từng bước và deadline của cả câu (đồng hồ giả, không chờ thật)."""

from __future__ import annotations

from pipeline_testkit import P1, QUESTION, FakeClock, FakeRetriever, ScriptedLLM, critic_json, plan_json

from core.config import load_config
from core.llm import LLMError
from core.schemas import Query
from pipeline import Pipeline

ANSWER = "Đồng hồ cát được dùng trên biển từ thế kỷ 14 [1]."
TWO = "Đồng hồ cát được dùng trên biển từ thế kỷ 14 [1]. Nó do người Ai Cập phát minh [2]."
EDITED = "Đồng hồ cát được dùng trên biển từ thế kỷ 14 [1]. Bản sửa có ý mới [3]."
PLAN = plan_json(("s1", "Đồng hồ cát trên biển", []))
ACCEPT = critic_json(("supported", P1))
FLAG_2ND = critic_json(("supported", P1), "unsupported_claim")
DOWN = LLMError("Không kết nối được Ollama")


def _cfg(**pipeline):
    return load_config(overrides={"pipeline": pipeline}) if pipeline else load_config()


def _run(llm, retriever, clock=None, cfg=None, logger=None):
    clock = clock or FakeClock()
    pipe = Pipeline(llm, retriever, logger, cfg or _cfg(), clock=clock, sleep=clock.sleep)
    return pipe.run(Query(id="q1", text=QUESTION)), clock


def _slow(clock: FakeClock, seconds: float, output: str | Exception):
    """Output của LLM giả làm đồng hồ trôi `seconds` giây (để thử deadline)."""
    def fn(prompt, params):
        clock.advance(seconds)
        if isinstance(output, Exception):
            raise output
        return output
    return fn


# ---------------------------------------------------------------- retry


def test_retry_once_then_success(retriever):
    llm = ScriptedLLM({"planner": [DOWN, PLAN], "writer": [ANSWER], "critic": [ACCEPT]})
    res, clock = _run(llm, retriever)
    planner_steps = [s for s in res.steps if s.step == "planner"]
    assert [(s.attempt, s.ok) for s in planner_steps] == [(1, False), (2, True)]
    assert "LLMError" in planner_steps[0].error
    assert clock.sleeps == [2.0]  # retry_backoff_s
    assert res.plan.sub_queries[0].text == "Đồng hồ cát trên biển"
    assert res.status == "ok" and "retried" in res.warnings  # retry thành công không làm câu "degraded"


def test_llm_retries_zero_means_single_attempt(retriever):
    llm = ScriptedLLM({"planner": [DOWN], "writer": [ANSWER], "critic": [ACCEPT]})
    res, clock = _run(llm, retriever, cfg=_cfg(llm_retries=0))
    assert llm.n("planner") == 1 and clock.sleeps == []


def test_retries_are_logged_by_agent(retriever, logger):
    llm = ScriptedLLM({"planner": [DOWN, PLAN], "writer": [ANSWER], "critic": [ACCEPT]})
    _run(llm, retriever, logger=logger)
    planner = [r for r in logger.read() if r["agent"] == "planner"]
    assert len(planner) == 2 and "LLMError" in planner[0]["error"] and planner[1]["error"] is None


# ---------------------------------------------------------------- lỗi từng bước


def test_planner_error_falls_back_to_question(retriever):
    llm = ScriptedLLM({"planner": [DOWN], "writer": [ANSWER], "critic": [ACCEPT]})
    res, _ = _run(llm, retriever)
    assert llm.n("planner") == 2  # 1 lần + 1 lần thử lại
    assert [sq.text for sq in res.plan.sub_queries] == [QUESTION]
    assert res.status == "degraded" and "planner_error" in res.warnings
    assert res.final.text == ANSWER and res.stop_reason == "accepted"


def test_planner_parse_fallback_degrades(retriever):
    llm = ScriptedLLM({"planner": ["không phải JSON"], "writer": [ANSWER], "critic": [ACCEPT]})
    res, _ = _run(llm, retriever)
    assert llm.n("planner") == 1  # lỗi parse không retry
    assert "planner_fallback" in res.warnings and res.status == "degraded"


def test_writer_error_is_question_error(retriever):
    llm = ScriptedLLM({"planner": [PLAN], "writer": [DOWN]})
    res, _ = _run(llm, retriever)
    assert res.status == "error" and res.final is None and res.stop_reason == "error"
    assert res.error.startswith("writer: LLMError") and llm.n("writer") == 2 and llm.n("critic") == 0


def test_critic_error_keeps_current_draft(retriever):
    llm = ScriptedLLM({"planner": [PLAN], "writer": [TWO], "critic": [DOWN]})
    res, _ = _run(llm, retriever)
    assert res.stop_reason == "critic_error" and res.status == "degraded"
    assert res.final.text == TWO and res.final.num_rounds == 0 and llm.n("critic") == 2


def test_critic_error_in_round_two_keeps_edit(retriever):
    llm = ScriptedLLM({"planner": [PLAN], "writer": [TWO], "critic": [FLAG_2ND, DOWN], "editor": [EDITED]})
    res, _ = _run(llm, retriever)
    assert res.stop_reason == "critic_error" and res.final.text == EDITED and res.final.num_rounds == 1


def test_editor_error_keeps_draft_before_edit(retriever):
    llm = ScriptedLLM({"planner": [PLAN], "writer": [TWO], "critic": [FLAG_2ND], "editor": [DOWN]})
    res, _ = _run(llm, retriever)
    assert res.stop_reason == "editor_error" and res.status == "degraded"
    assert res.final.text == TWO and res.final.num_rounds == 1 and llm.n("editor") == 2


def test_retriever_error_logged(logger):
    llm = ScriptedLLM({"planner": [PLAN]})
    res, _ = _run(llm, FakeRetriever(error=MemoryError("hết RAM")), logger=logger)
    assert res.status == "error" and res.error == "retriever: MemoryError: hết RAM"
    assert [(s.step, s.ok) for s in res.steps] == [("planner", True), ("retriever", False)]
    rec = [r for r in logger.read() if r["agent"] == "retriever"][0]
    assert rec["error"] == "MemoryError: hết RAM"


def test_non_llm_error_not_retried(retriever):
    def boom(prompt, params):
        raise KeyError("lỗi code")
    llm = ScriptedLLM({"planner": [PLAN], "writer": [boom]})
    res, clock = _run(llm, retriever)
    assert llm.n("writer") == 1 and clock.sleeps == []
    assert res.status == "error" and "KeyError" in res.error


# ---------------------------------------------------------------- deadline


def test_deadline_after_writer_skips_critic(retriever):
    clock = FakeClock()
    llm = ScriptedLLM({"planner": [PLAN], "writer": [_slow(clock, 200, ANSWER)], "critic": [ACCEPT]})
    res, _ = _run(llm, retriever, clock=clock)
    assert res.stop_reason == "deadline" and res.status == "degraded" and "deadline" in res.warnings
    assert llm.n("critic") == 0 and res.final.text == ANSWER and res.final.num_rounds == 0
    assert res.latency_s == 200


def test_deadline_between_critic_and_editor(retriever):
    clock = FakeClock()
    llm = ScriptedLLM({"planner": [PLAN], "writer": [TWO], "critic": [_slow(clock, 181, FLAG_2ND)],
                       "editor": [EDITED]})
    res, _ = _run(llm, retriever, clock=clock)
    assert res.stop_reason == "deadline" and llm.n("editor") == 0
    assert res.final.text == TWO and res.final.num_rounds == 1 and not res.final_checked


def test_deadline_blocks_retry_but_writer_still_runs(retriever):
    clock = FakeClock()
    llm = ScriptedLLM({"planner": [_slow(clock, 200, DOWN)], "writer": [ANSWER], "critic": [ACCEPT]})
    res, _ = _run(llm, retriever, clock=clock)
    assert llm.n("planner") == 1 and clock.sleeps == []  # quá hạn → không thử lại
    assert {"deadline", "planner_error"} <= set(res.warnings)
    assert llm.n("writer") == 1 and res.final.text == ANSWER  # Writer bắt buộc vẫn chạy
    assert llm.n("critic") == 0 and res.stop_reason == "deadline"


def test_custom_deadline_from_config(retriever):
    clock = FakeClock()
    llm = ScriptedLLM({"planner": [PLAN], "writer": [_slow(clock, 20, TWO)], "critic": [ACCEPT]})
    res, _ = _run(llm, retriever, clock=clock, cfg=_cfg(deadline_s=10))
    assert res.stop_reason == "deadline" and llm.n("critic") == 0
