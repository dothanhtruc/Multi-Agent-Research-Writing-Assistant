"""Fixture chung cho test agent: config mặc định, logger ghi vào thư mục tạm, LLM thật (Ollama)."""

from __future__ import annotations

import pytest
import requests

from core.config import load_config
from core.llm import OllamaLLM
from core.logger import AgentLogger
from core.schemas import Passage, Query


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def logger(tmp_path):
    return AgentLogger(tmp_path, run_id="test")


@pytest.fixture
def query():
    return Query(id="q1", text="Đồng hồ cát được dùng trên biển từ thế kỷ nào?")


@pytest.fixture
def passages():
    return [
        Passage(id="p-a", text="Việc sử dụng đồng hồ cát ở biển được thấy từ thế kỷ 14.", source="t"),
        Passage(id="p-b", text="Đồng hồ mặt trời là dụng cụ đo thời gian cổ nhất.", source="t"),
        Passage(id="p-c", text="Nhật ký tàu châu Âu ghi lại việc dùng đồng hồ cát để đo tốc độ tàu.", source="t"),
    ]


@pytest.fixture
def ollama_llm(cfg):
    """LLM thật; skip nếu Ollama chưa chạy hoặc chưa pull model."""
    try:
        tags = requests.get(cfg.llm.base_url + "/api/tags", timeout=2).json()
    except Exception:
        pytest.skip("Ollama chưa chạy")
    if not any(m.get("name") == cfg.llm.model for m in tags.get("models", [])):
        pytest.skip(f"chưa pull {cfg.llm.model}")
    return OllamaLLM(cfg.llm, seed=cfg.seed)


@pytest.fixture
def logged():
    """Hàm kiểm tra log: đúng một bản ghi của agent, có đủ các khoá meta; trả về bản ghi."""

    def check(logger: AgentLogger, agent: str, *meta_keys: str) -> dict:
        recs = [r for r in logger.read() if r["agent"] == agent]
        assert len(recs) == 1, recs
        rec = recs[0]
        for key in meta_keys:
            assert key in rec["meta"], f"thiếu meta[{key!r}]: {sorted(rec['meta'])}"
        return rec

    return check
