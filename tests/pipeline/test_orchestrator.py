"""Luồng chính của Pipeline và vòng Critic–Editor (FakeLLM soạn sẵn theo agent, retriever giả)."""

from __future__ import annotations

import pytest
from pipeline_testkit import P1, P2, P3, QUESTION, FakeRetriever, ScriptedLLM, chunk, critic_json, plan_json, refusal_json

from agents import REFUSAL_TEXT
from core.config import load_config
from core.schemas import Query
from pipeline import Pipeline

ANSWER = "Đồng hồ cát được dùng trên biển từ thế kỷ 14 [1]."
TWO = "Đồng hồ cát được dùng trên biển từ thế kỷ 14 [1]. Nó do người Ai Cập phát minh [2]."
PLAN_1 = plan_json(("s1", QUESTION, []))
ACCEPT = critic_json(("supported", P1))
FLAG_2ND = critic_json(("supported", P1), "unsupported_claim")  # câu 2 bịa → cần sửa


def _cfg(**pipeline):
    return load_config(overrides={"pipeline": pipeline}) if pipeline else load_config()


def _run(llm, retriever, logger=None, cfg=None, query=None, **kw):
    pipe = Pipeline(llm, retriever, logger, cfg or _cfg())
    return pipe, pipe.run(query or Query(id="q1", text=QUESTION), **kw)


# ---------------------------------------------------------------- luồng thuận


def test_happy_path_accepted_first_round(retriever, logger):
    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [ANSWER], "critic": [ACCEPT]})
    _, res = _run(llm, retriever, logger)
    assert res.status == "ok" and res.stop_reason == "accepted" and res.final_checked
    assert res.final.text == ANSWER and res.final.refused is False and res.final.num_rounds == 1
    assert res.final.passage_ids == ["pa#0"]  # chunk id được trích
    assert [s.step for s in res.steps] == ["planner", "retriever", "writer", "critic"]
    assert [llm.n(a) for a in ("planner", "writer", "critic", "editor")] == [1, 1, 1, 0]
    assert res.llm_calls == 3 and res.prompt_tokens == 300 and res.output_tokens == 30
    assert res.warnings == [] and res.error is None and res.n_edits == 0
    assert res.context.source == "retriever" and [q.source for q in res.context.queries] == ["question"]


def test_writer_critic_editor_see_same_passages(retriever, logger):
    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [TWO], "critic": [FLAG_2ND, ACCEPT],
                       "editor": ["Đồng hồ cát được dùng trên biển từ thế kỷ 14 [1][3]."]})
    _, res = _run(llm, retriever, logger)
    expected = [p.id for p in res.passages]
    recs = {a: [r for r in logger.read() if r["agent"] == a] for a in ("writer", "critic", "editor")}
    for agent, rs in recs.items():
        assert rs, agent
        for r in rs:
            assert r["input"]["passage_ids"] == expected, agent
    # cùng số thứ tự [k] trong mọi prompt
    for agent in ("writer", "critic", "editor"):
        for prompt in llm.prompts(agent):
            assert prompt.index(f"[1] {P1}") < prompt.index(f"[2] {P2}") < prompt.index(f"[3] {P3}")


def test_use_planner_false_skips_planner(retriever):
    llm = ScriptedLLM({"writer": [ANSWER], "critic": [ACCEPT]})
    _, res = _run(llm, retriever, cfg=_cfg(use_planner=False))
    assert llm.n("planner") == 0 and res.plan is None
    assert retriever.calls == [([QUESTION], 5)]


def test_multi_sub_queries_reach_retriever(retriever):
    plan = plan_json(("s1", "Đồng hồ cát là gì?", []), ("s2", "Ai dùng đồng hồ cát trên biển?", ["s1"]))
    llm = ScriptedLLM({"planner": [plan], "writer": [ANSWER], "critic": [ACCEPT]})
    _, res = _run(llm, retriever)
    assert retriever.calls[0][0] == [QUESTION, "Đồng hồ cát là gì?", "Ai dùng đồng hồ cát trên biển?"]
    assert [q.source for q in res.context.queries] == ["question", "s1", "s2"]
    assert len(res.passages) == 3  # 3 chunk khác nhau, các truy vấn trả trùng nhau


# ---------------------------------------------------------------- vòng Critic–Editor


def test_loop_stops_at_max_rounds(retriever):
    edits = ["Đồng hồ cát được dùng trên biển từ thế kỷ 14 [1]. Bản sửa lần một có ý mới [3].",
             "Đồng hồ cát được dùng trên biển từ thế kỷ 14 [1]. Bản sửa lần hai có ý khác [3]."]
    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [TWO], "critic": [FLAG_2ND], "editor": edits})
    _, res = _run(llm, retriever)
    assert res.stop_reason == "max_rounds" and not res.final_checked
    assert llm.n("critic") == 2 and llm.n("editor") == 2  # đúng max_rounds = 2
    assert res.final.text == edits[1] and res.final.num_rounds == 2 and res.n_edits == 2
    assert [d.round for d in res.drafts] == [0, 1, 2] and len(res.critiques) == 2
    assert res.status == "ok"


def test_max_rounds_one_and_zero(retriever):
    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [TWO], "critic": [FLAG_2ND], "editor": [ANSWER]})
    _, res = _run(llm, retriever, cfg=_cfg(max_rounds=1))
    assert res.stop_reason == "max_rounds" and llm.n("critic") == 1 and res.final.text == ANSWER

    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [TWO]})
    _, res = _run(llm, retriever, cfg=_cfg(max_rounds=0))
    assert res.stop_reason == "disabled" and llm.n("critic") == 0 and res.final.num_rounds == 0
    assert res.final.text == TWO and res.status == "ok"


def test_editor_no_change_keeps_old_draft(retriever):
    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [TWO], "critic": [FLAG_2ND], "editor": [TWO + "  "]})
    _, res = _run(llm, retriever)
    assert res.stop_reason == "no_change" and llm.n("critic") == 1
    assert res.final.text == TWO and len(res.drafts) == 1


def test_critic_unparsed_stops_and_degrades(retriever):
    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [TWO], "critic": ['{"sentences": [ bị cắt']})
    _, res = _run(llm, retriever)
    assert res.stop_reason == "critic_unparsed" and res.status == "degraded"
    assert "critic_unparsed" in res.warnings and llm.n("editor") == 0 and res.final.text == TWO


def test_answer_to_refusal_is_final(retriever):
    # Critic gắn unsupported cho mọi câu → Editor đổi sang câu từ chối theo quy tắc (không gọi LLM)
    llm = ScriptedLLM({"planner": [PLAN_1], "writer": ["Nó do người Ai Cập phát minh [2]."],
                       "critic": [critic_json("unsupported_claim")]})
    _, res = _run(llm, retriever)
    assert res.stop_reason == "refused" and res.final.text == REFUSAL_TEXT and res.final.refused
    assert llm.n("editor") == 0 and llm.n("critic") == 1 and llm.n("critic_refusal") == 0
    assert res.final.passage_ids == [] and res.status == "ok"


def test_over_refusal_fixed_then_checked_again(retriever):
    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [REFUSAL_TEXT],
                       "critic_refusal": [refusal_json(True, P1, 1)], "editor": [ANSWER], "critic": [ACCEPT]})
    _, res = _run(llm, retriever)
    assert res.stop_reason == "accepted" and res.final_checked  # bản Editor được Critic kiểm ở vòng 2
    assert res.final.text == ANSWER and not res.final.refused and res.final.num_rounds == 2
    assert [llm.n(a) for a in ("critic_refusal", "editor", "critic")] == [1, 1, 1]


def test_correct_refusal_accepted(retriever):
    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [REFUSAL_TEXT], "critic_refusal": [refusal_json(False)]})
    _, res = _run(llm, retriever)
    assert res.stop_reason == "accepted" and res.final.refused and res.final.text == REFUSAL_TEXT


def test_cycle_detected(retriever):
    a = TWO
    b = "Đồng hồ cát được dùng trên biển từ thế kỷ 14 [1]. Bản sửa có ý khác [3]."
    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [a], "critic": [FLAG_2ND], "editor": [b, a]})
    _, res = _run(llm, retriever, cfg=_cfg(max_rounds=4))
    assert res.stop_reason == "cycle" and llm.n("critic") == 2 and llm.n("editor") == 2
    assert res.final.text == a and res.final.num_rounds == 2


# ---------------------------------------------------------------- ngữ cảnh


def test_given_passages_skip_planner_and_retriever(logger):
    given = [chunk("g3", P3), chunk("g1", P1), chunk("g2", P2)]
    llm = ScriptedLLM({"writer": ["Đồng hồ cát được dùng trên biển từ thế kỷ 14 [2]."], "critic": [ACCEPT]})
    pipe = Pipeline(llm, None, logger, _cfg())  # không cần retriever
    res = pipe.run(Query(id="q1", text=QUESTION), passages=given)
    assert llm.n("planner") == 0 and res.plan is None
    assert [p.id for p in res.passages] == ["g3#0", "g1#0", "g2#0"]  # giữ thứ tự bên gọi
    assert res.context.source == "given" and res.final.passage_ids == ["g1#0"]
    assert [s.step for s in res.steps] == ["context", "writer", "critic"]
    assert llm.prompts("writer")[0].index(f"[1] {P3}") < llm.prompts("writer")[0].index(f"[2] {P1}")
    assert [r["agent"] for r in logger.read()] == ["context", "writer", "critic", "pipeline"]


def test_given_passages_invalid_raises(retriever):
    pipe = Pipeline(ScriptedLLM({}), retriever, None, _cfg())
    with pytest.raises(ValueError):
        pipe.run(Query(id="q1", text=QUESTION), passages=[])


def test_no_passages_refuses_without_writer():
    llm = ScriptedLLM({"planner": [PLAN_1]})
    _, res = _run(llm, FakeRetriever())
    assert res.stop_reason == "no_passages" and res.final.refused and res.final.text == REFUSAL_TEXT
    assert llm.n("writer") == 0 and res.status == "degraded"


def test_missing_retriever_is_error():
    llm = ScriptedLLM({"planner": [PLAN_1]})
    _, res = _run(llm, None)
    assert res.status == "error" and res.final is None and "retriever" in res.error


def test_retriever_exception_is_error(logger):
    llm = ScriptedLLM({"planner": [PLAN_1]})
    _, res = _run(llm, FakeRetriever(error=RuntimeError("index hỏng")), logger)
    assert res.status == "error" and res.stop_reason == "error" and "index hỏng" in res.error
    rec = [r for r in logger.read() if r["agent"] == "pipeline"][0]
    assert "index hỏng" in rec["error"] and "Traceback" in rec["meta"]["traceback"]
    assert rec["output"] is None


# ---------------------------------------------------------------- log


def test_log_records_and_run_id(retriever, logger):
    llm = ScriptedLLM({"planner": [PLAN_1], "writer": [TWO], "critic": [FLAG_2ND, ACCEPT], "editor": [ANSWER]})
    pipe, res = _run(llm, retriever, logger)
    recs = logger.read()
    assert [r["agent"] for r in recs] == ["planner", "retriever", "writer", "critic", "editor", "critic", "pipeline"]
    assert {r["run_id"] for r in recs} == {"test"} and res.run_id == "test"
    assert {r["query_id"] for r in recs} == {"q1"}
    ret = recs[1]
    assert ret["input"]["k"] == 5 and ret["input"]["queries"] == [{"source": "question", "text": QUESTION}]
    assert [h["chunk_id"] for h in ret["output"]] == ["pa#0", "pb#0", "pc#0"]
    assert {"score", "passage_id", "rank", "query"} <= set(ret["output"][0])
    assert ret["duration_s"] is not None
    pl = recs[-1]
    assert pl["output"]["text"] == ANSWER
    meta = pl["meta"]
    assert meta["status"] == "ok" and meta["stop_reason"] == "accepted" and meta["num_rounds"] == 2
    assert [s["step"] for s in meta["steps"]] == ["planner", "retriever", "writer", "critic", "editor", "critic"]
    assert meta["config_sha1"] == pipe.config_sha1 and meta["llm_calls"] == 5
