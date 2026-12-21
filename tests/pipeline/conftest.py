"""Fixture chung cho test pipeline. Công cụ (LLM soạn sẵn, retriever giả...) ở pipeline_testkit.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from pipeline_testkit import QUESTION, FakeClock, FakeRetriever, P1, P2, P3, chunk  # noqa: E402

from core.config import load_config  # noqa: E402
from core.logger import AgentLogger  # noqa: E402
from core.schemas import Query  # noqa: E402


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def logger(tmp_path):
    return AgentLogger(tmp_path / "logs", run_id="test")


@pytest.fixture
def query():
    return Query(id="q1", text=QUESTION)


@pytest.fixture
def docs():
    return [chunk("pa", P1, score=0.9), chunk("pb", P2, score=0.5), chunk("pc", P3, score=0.7)]


@pytest.fixture
def retriever(docs):
    return FakeRetriever(default=docs)


@pytest.fixture
def clock():
    return FakeClock()
