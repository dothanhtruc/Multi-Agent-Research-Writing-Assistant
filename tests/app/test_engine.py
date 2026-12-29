"""Hai chế độ và sự kiện từng bước (LLM soạn sẵn, retriever giả)."""

from __future__ import annotations

import json
import threading

import pytest
from pipeline_testkit import QUESTION, FakeRetriever, ScriptedLLM

from app.engine import MODES, Busy, DemoEngine, load_mode_configs
from core.config import load_config
from core.llm import LLMError


def _trace(run):
    return [(e.kind, e.step, e.round, e.attempt) for e in run.events]


def test_modes_differ_only_in_planner_and_rounds():
    cfgs = load_mode_configs()
    fast, full = cfgs["fast"].pipeline.model_dump(), cfgs["full"].pipeline.model_dump()
    assert {k for k in fast if fast[k] != full[k]} == {"use_planner", "max_rounds"}
    assert (fast["use_planner"], fast["max_rounds"]) == (False, 0)
    assert full == load_config("configs/default.yaml").pipeline.model_dump()
    assert next(iter(MODES)) == "fast"  # chế độ mặc định của giao diện


def test_configs_differing_elsewhere_are_rejected(monkeypatch):
    from app import engine

    def fake(path):
        return load_config(path, {"retriever": {"top_k": 8}} if "m6b" in path else None)

    monkeypatch.setattr(engine, "load_config", fake)
    with pytest.raises(ValueError, match="dùng chung"):
        load_mode_configs()


def test_fast_mode(make_engine, script, wait):
    llm = ScriptedLLM(script)
    run = wait(make_engine(llm).start(QUESTION, "fast"))
    assert _trace(run) == [("start", "retriever", None, 1), ("done", "retriever", None, 1),
                           ("start", "writer", 0, 1), ("done", "writer", 0, 1)]
    assert run.result.status == "ok" and run.result.stop_reason == "disabled" and run.result.llm_calls == 1


def test_full_mode_reports_every_step_with_rounds(make_engine, script, wait):
    run = wait(make_engine(ScriptedLLM(script)).start(QUESTION, "full"))
    done = [(e.step, e.round) for e in run.events if e.kind == "done"]
    assert done == [("planner", None), ("retriever", None), ("writer", 0), ("critic", 1), ("editor", 1), ("critic", 2)]
    # khớp với bản ghi của chính pipeline
    assert done == [(s.step, s.round) for s in run.result.steps]
    # mỗi bước có đúng một "start" ngay trước "done"
    kinds = [e.kind for e in run.events]
    assert kinds == ["start", "done"] * 6
    assert run.result.stop_reason == "accepted"


def test_passages_order_same_while_running_and_after(make_engine, script, wait):
    seen = {}
    engine = make_engine(ScriptedLLM(script))
    writer = engine.llm.script["writer"][0]

    def capture(prompt, params):
        seen["during"] = [p.id for p in engine.get(seen["id"]).passages]
        return writer

    gate = threading.Event()
    inner = engine.retriever

    class Waiting(FakeRetriever):
        def retrieve_batch(self, queries, k=None):
            gate.wait(5)
            return inner.retrieve_batch(queries, k)

    engine.retriever = Waiting()
    engine.llm.script["writer"] = [capture]
    run = engine.start(QUESTION, "fast")
    seen["id"] = run.id
    assert run.passages == [] and not run.done
    gate.set()
    wait(run)
    assert seen["during"] == [p.id for p in run.result.passages] == [p.id for p in run.passages]


def test_one_question_at_a_time(make_engine, script, wait):
    gate = threading.Event()

    def slow(prompt, params):
        gate.wait(5)
        return "Xong [1]."

    engine = make_engine(ScriptedLLM({**script, "writer": [slow]}))
    run = engine.start(QUESTION, "fast")
    assert engine.busy
    with pytest.raises(Busy):
        engine.start("Câu khác?", "fast")
    gate.set()
    wait(run)
    assert not engine.busy
    assert wait(engine.start("Câu khác?", "fast")).result.status == "ok"


@pytest.mark.parametrize("question", ["", "   \n", "a" * 501])
def test_invalid_question_does_not_take_the_slot(make_engine, script, question):
    engine = make_engine(ScriptedLLM(script))
    with pytest.raises(ValueError):
        engine.start(question, "fast")
    assert not engine.busy


def test_retry_shows_failed_attempt(make_engine, script, wait):
    llm = ScriptedLLM({**script, "writer": [LLMError("lỗi tạm"), "Trả lời [1]."]})
    run = wait(make_engine(llm).start(QUESTION, "fast"))
    writer = [(e.kind, e.attempt) for e in run.events if e.step == "writer"]
    assert writer == [("start", 1), ("failed", 1), ("start", 2), ("done", 2)]
    assert run.result.status == "ok"


def test_llm_error_ends_with_error_and_frees_slot(make_engine, script, wait):
    engine = make_engine(ScriptedLLM({**script, "writer": [LLMError("Không kết nối được Ollama")]}))
    run = wait(engine.start(QUESTION, "fast"))
    assert run.result.status == "error" and run.result.final is None and not engine.busy


def test_retriever_error(make_engine, script, wait):
    run = wait(make_engine(ScriptedLLM(script), FakeRetriever(error=RuntimeError("hỏng"))).start(QUESTION, "fast"))
    assert [e.kind for e in run.events] == ["start", "failed"]
    assert run.result.status == "error" and run.passages == []


def test_unexpected_crash_is_reported_not_lost(make_engine, script, wait, monkeypatch):
    from app import engine as mod

    engine = make_engine(ScriptedLLM(script))
    monkeypatch.setattr(mod.Pipeline, "run", lambda self, q: 1 / 0)
    run = wait(engine.start(QUESTION, "fast"))
    assert run.result is None and "ZeroDivisionError" in run.crash and not engine.busy


def test_log_file_still_complete(make_engine, script, wait, cfgs):
    run = wait(make_engine(ScriptedLLM(script)).start(QUESTION, "full"))
    path = cfgs["full"].paths.logs / f"{run.id}.jsonl"
    agents = [json.loads(line)["agent"] for line in path.read_text(encoding="utf-8").splitlines()]
    assert agents == ["planner", "retriever", "writer", "critic", "editor", "critic", "pipeline"]


def test_only_recent_runs_kept(make_engine, script, wait, monkeypatch):
    from app import engine as mod

    monkeypatch.setattr(mod, "KEEP_RUNS", 2)
    engine = make_engine(ScriptedLLM(script))
    runs = [wait(engine.start(f"Câu {i}?", "fast")) for i in range(3)]
    assert engine.get(runs[0].id) is None and engine.get(runs[2].id) is runs[2]
    assert engine.get(None) is None and isinstance(engine, DemoEngine)
