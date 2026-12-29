"""Trang Streamlit với engine giả (AppTest, không mở trình duyệt) và lệnh mở demo."""

from __future__ import annotations

import importlib.util
import time

import pytest
from pipeline_testkit import ScriptedLLM

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from app import preflight  # noqa: E402
from app.engine import DemoEngine  # noqa: E402
from app.examples import EXAMPLES  # noqa: E402
from core.config import PROJECT_ROOT  # noqa: E402
from core.llm import LLMError  # noqa: E402

UI = str(PROJECT_ROOT / "src" / "app" / "ui.py")


@pytest.fixture
def page(monkeypatch, make_engine, script):
    import streamlit as st

    st.cache_resource.clear()
    engine = make_engine(ScriptedLLM(script))
    monkeypatch.setattr(DemoEngine, "load", classmethod(lambda cls: engine))
    monkeypatch.setattr(preflight, "check", lambda cfg: [])
    yield AppTest.from_file(UI, default_timeout=20), engine
    st.cache_resource.clear()


def _html(at):
    return "\n".join(str(getattr(e.proto, "body", "")) for e in at.main if e.type == "html")


def _ask(at, engine, wait):
    at.button[-1].click().run()
    run_id = at.query_params["run"]
    run = engine.get(run_id if isinstance(run_id, str) else run_id[0])
    wait(run)
    time.sleep(0.01)
    at.run()
    return run


def test_page_opens_in_fast_mode_with_limits_stated(page):
    at, _ = page
    at.run()
    assert not at.exception
    assert at.radio[0].value == "fast"
    assert "có thể trả lời sai" in at.caption[0].value
    assert [b.label for b in at.button] == [e.short for e in EXAMPLES] + ["Hỏi"]


def test_example_fills_question_then_runs(page, wait):
    at, engine = page
    at.run()
    at.button[0].click().run()
    assert at.text_input[0].value == EXAMPLES[0].question
    run = _ask(at, engine, wait)
    assert not at.exception and run.mode == "fast" and run.question == EXAMPLES[0].question
    assert "Câu trả lời" in _html(at) and "1 lời gọi LLM" in _html(at)


def test_full_mode(page, wait):
    at, engine = page
    at.run()
    at.radio[0].set_value("full")
    at.text_input[0].set_value("Đồng hồ cát?")
    run = _ask(at, engine, wait)
    assert run.mode == "full" and "Planner" in _html(at) and "Editor" in _html(at)


def test_reload_restores_run_question_and_mode(page, wait):
    at, engine = page
    run = wait(engine.start("Đồng hồ cát?", "full"))
    at.query_params["run"] = run.id
    at.run()
    assert at.text_input[0].value == "Đồng hồ cát?" and at.radio[0].value == "full"
    assert "Câu trả lời" in _html(at) and not at.exception


def test_failed_run_shows_command_and_rechecks(page, wait, monkeypatch):
    at, engine = page
    engine.llm.script["writer"] = [LLMError("Không kết nối được Ollama tại x. Ollama đã chạy chưa?")]
    at.run()
    at.text_input[0].set_value("Đồng hồ cát?")
    _ask(at, engine, wait)
    assert "ollama serve" in _html(at) and "LLMError" not in _html(at)
    assert at.session_state["ready"] is False  # lần vẽ sau kiểm lại điều kiện chạy


def test_empty_question_warns(page):
    at, _ = page
    at.run()
    at.button[-1].click().run()
    assert "chưa nhập" in at.warning[0].value and not at.exception


def test_problems_are_listed_with_commands_and_no_form(page, monkeypatch):
    at, _ = page
    p = preflight.Problem("no_model", "Chưa tải model ngôn ngữ", "x", ("ollama pull abc",))
    monkeypatch.setattr(preflight, "check", lambda cfg: [p])
    at.run()
    assert "ollama pull abc" in _html(at) and not at.text_input and not at.exception


def test_launcher_listens_on_loopback_only():
    spec = importlib.util.spec_from_file_location("run_demo", PROJECT_ROOT / "scripts" / "run_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cmd = mod.command(8600, browser=False)
    opts = dict(zip(cmd[5::2], cmd[6::2]))
    assert opts["--server.address"] == "127.0.0.1" and opts["--server.port"] == "8600"
    assert opts["--browser.gatherUsageStats"] == "false" and opts["--client.showErrorDetails"] == "none"
