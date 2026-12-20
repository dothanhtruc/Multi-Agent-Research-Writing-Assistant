import json

import pytest

from agents.planner import Planner, plan_schema
from core.llm import FakeLLM, LLMError
from core.schemas import Plan, Query

META_KEYS = ("template", "prompt", "params", "llm", "raw_output", "parse_error", "fallback", "n_sub_queries")


def _plan_json(*subs):
    return json.dumps({"sub_queries": [{"id": i, "text": t, "depends_on": d} for i, t, d in subs]}, ensure_ascii=False)


def test_prompt_rendered_and_schema_passed(cfg, query):
    llm = FakeLLM(responses=[_plan_json(("s1", query.text, []))])
    Planner(llm, cfg=cfg).run(query)
    prompt, params = llm.calls[0]
    assert prompt == f"Câu hỏi: {query.text}"
    assert "Tối đa 3 truy vấn" in params["system"]
    assert "Bạn KHÔNG trả lời câu hỏi" in params["system"]
    assert params["format"] == plan_schema(3)
    assert params["format"]["properties"]["sub_queries"]["maxItems"] == 3
    assert params["temperature"] == 0.0 and params["max_tokens"] == 256 and params["seed"] == 42


def test_simple_question_one_sub_query(cfg, query, logger, logged):
    raw = _plan_json(("s1", "  Đồng hồ cát dùng trên biển từ thế kỷ nào?  ", []))
    plan = Planner(FakeLLM(responses=[raw]), logger=logger, cfg=cfg).run(query)
    assert isinstance(plan, Plan) and plan.query_id == "q1"
    assert [sq.text for sq in plan.sub_queries] == ["Đồng hồ cát dùng trên biển từ thế kỷ nào?"]
    rec = logged(logger, "planner", *META_KEYS)
    assert rec["meta"]["fallback"] is False and rec["meta"]["parse_error"] is None
    assert rec["meta"]["template"]["name"] == "planner" and rec["meta"]["template"]["version"] == "1"
    assert rec["meta"]["raw_output"] == raw
    assert rec["output"]["sub_queries"][0]["id"] == "s1"
    assert rec["input"]["text"] == query.text


def test_multi_hop_plan_kept(cfg, query):
    raw = _plan_json(("s1", "A là ai?", []), ("s2", "B của A là gì?", ["s1"]))
    plan = Planner(FakeLLM(responses=[raw]), cfg=cfg).run(query)
    assert [sq.id for sq in plan.execution_order()] == ["s1", "s2"]
    assert plan.sub_queries[1].depends_on == ["s1"]


def test_query_id_from_query_not_model(cfg, query):
    raw = json.dumps({"query_id": "bịa", "sub_queries": [{"id": "s1", "text": "x", "depends_on": []}]})
    assert Planner(FakeLLM(responses=[raw]), cfg=cfg).run(query).query_id == "q1"


@pytest.mark.parametrize(
    "raw, error_part",
    [
        ("không phải JSON", "JSONDecodeError"),
        ("[1, 2]", "cần object JSON"),
        (json.dumps({"sub_queries": []}), "ValidationError"),
        (_plan_json(("s1", "a", []), ("s1", "b", [])), "trùng"),
        (_plan_json(("s1", "a", ["s9"])), "không tồn tại"),
        (_plan_json(("s1", "a", ["s2"]), ("s2", "b", ["s1"])), "vòng"),
        (_plan_json(("s1", "   ", [])), "rỗng"),
        (_plan_json(*[(f"s{i}", f"q{i}", []) for i in range(1, 5)]), "quá nhiều"),
    ],
)
def test_bad_output_falls_back_and_logs(cfg, query, logger, logged, raw, error_part):
    plan = Planner(FakeLLM(responses=[raw]), logger=logger, cfg=cfg).run(query)
    assert plan == Plan.fallback(query)
    rec = logged(logger, "planner", *META_KEYS)
    assert rec["meta"]["fallback"] is True
    assert error_part in rec["meta"]["parse_error"] + rec["meta"]["parse_error_detail"]
    assert rec["meta"]["raw_output"] == raw
    assert rec["output"]["sub_queries"] == [{"id": "s1", "text": query.text, "depends_on": []}]


def test_max_sub_queries_from_config(query):
    from core.config import load_config

    cfg = load_config(overrides={"agents": {"planner": {"max_sub_queries": 2}}})
    llm = FakeLLM(responses=[_plan_json(("s1", "a", []), ("s2", "b", []), ("s3", "c", []))])
    planner = Planner(llm, cfg=cfg)
    assert planner.run(query) == Plan.fallback(query)
    assert llm.calls[0][1]["format"]["properties"]["sub_queries"]["maxItems"] == 2
    assert "Tối đa 2 truy vấn" in llm.calls[0][1]["system"]


def test_llm_error_propagates(cfg, query, logger):
    def boom(prompt, params):
        raise LLMError("Ollama không trả lời")

    with pytest.raises(LLMError):
        Planner(FakeLLM(fn=boom), logger=logger, cfg=cfg).run(query)
    assert logger.read()[0]["error"].startswith("LLMError")


@pytest.mark.ollama
def test_planner_real_ollama(cfg, ollama_llm, logger, logged):
    q = Query(id="ollama-planner", text="Thủ đô của Việt Nam là thành phố nào?")
    plan = Planner(ollama_llm, logger=logger, cfg=cfg).run(q)
    rec = logged(logger, "planner", *META_KEYS)
    assert rec["meta"]["fallback"] is False, rec["meta"]["parse_error"]
    assert 1 <= len(plan.sub_queries) <= 3
    assert rec["meta"]["llm"]["prompt_tokens"] > 0
