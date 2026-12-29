"""Fixture của test demo. Dùng lại LLM/retriever giả của tests/pipeline."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "pipeline"))

from pipeline_testkit import P1, P2, P3, QUESTION, FakeRetriever, chunk, critic_json, plan_json  # noqa: E402

from app.engine import DemoEngine, load_mode_configs  # noqa: E402

ANSWER = "Đồng hồ cát được dùng trên biển từ thế kỷ 14 [1]. Nó do người Ai Cập phát minh [2]."
FIXED = "Đồng hồ cát được dùng trên biển từ thế kỷ 14 [1]."


@pytest.fixture
def script():
    """Lượt đầy đủ: Critic chê câu 2, Editor bỏ câu đó, Critic chấp nhận."""
    return {
        "planner": [plan_json(("s1", QUESTION, []), ("s2", "Ai phát minh đồng hồ cát?", []))],
        "writer": [ANSWER],
        "critic": [critic_json(("supported", P1), "unsupported_claim"), critic_json(("supported", P1))],
        "editor": [FIXED],
    }


@pytest.fixture
def docs():
    return [chunk("pa", P1, score=0.9), chunk("pb", P2, score=0.5), chunk("pc", P3, score=0.7)]


@pytest.fixture
def cfgs(tmp_path):
    out = load_mode_configs()
    for c in out.values():
        c.paths.logs = tmp_path / "logs"
        c.pipeline.retry_backoff_s = 0
    return out


@pytest.fixture
def make_engine(docs, cfgs):
    def make(llm, retriever=None):
        return DemoEngine(llm, retriever or FakeRetriever(default=docs), cfgs)
    return make


@pytest.fixture
def wait():
    def _wait(run, timeout=10):
        end = time.monotonic() + timeout
        while not run.done:
            assert time.monotonic() < end, "lượt chạy không xong"
            time.sleep(0.005)
        return run
    return _wait
