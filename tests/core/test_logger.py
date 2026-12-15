import json

import pytest

from core.logger import AgentLogger
from core.schemas import Plan, Query, SubQuery


def test_log_writes_jsonl_with_vietnamese(tmp_path):
    logger = AgentLogger(tmp_path, run_id="t1")
    q = Query(id="q1", text="Hà Nội ở đâu?")
    plan = Plan(query_id="q1", sub_queries=[SubQuery(id="s1", text="vị trí Hà Nội")])
    logger.log("planner", input=q, output=plan, query_id="q1")

    raw = logger.path.read_text(encoding="utf-8")
    assert "Hà Nội" in raw  # không bị escape \uXXXX
    rec = json.loads(raw.splitlines()[0])
    assert rec["agent"] == "planner"
    assert rec["run_id"] == "t1"
    assert rec["input"]["text"] == "Hà Nội ở đâu?"
    assert rec["output"]["sub_queries"] == [{"id": "s1", "text": "vị trí Hà Nội", "depends_on": []}]


def test_step_records_duration_and_meta(tmp_path):
    logger = AgentLogger(tmp_path, run_id="t2")
    with logger.step("writer", input={"q": "x"}, query_id="q1") as step:
        step.output = "bản nháp"
        step.meta = {"model": "fake"}
    (rec,) = logger.read()
    assert rec["output"] == "bản nháp"
    assert rec["meta"] == {"model": "fake"}
    assert rec["duration_s"] is not None
    assert rec["error"] is None


def test_step_logs_error_and_reraises(tmp_path):
    logger = AgentLogger(tmp_path, run_id="t3")
    with pytest.raises(RuntimeError):
        with logger.step("critic", input="x"):
            raise RuntimeError("hỏng")
    (rec,) = logger.read()
    assert rec["error"] == "RuntimeError: hỏng"


def test_default_run_ids_are_unique(tmp_path):
    assert AgentLogger(tmp_path).run_id != AgentLogger(tmp_path).run_id


def test_multiple_records_append(tmp_path):
    logger = AgentLogger(tmp_path, run_id="t4")
    for agent in ["planner", "retriever", "writer"]:
        logger.log(agent, input="i", output="o")
    assert [r["agent"] for r in logger.read()] == ["planner", "retriever", "writer"]
