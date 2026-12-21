"""Pipeline với Ollama thật (và index M2 thật). Tự skip nếu chưa chạy Ollama / chưa dựng index / chưa có dữ liệu.

Không chạy cùng lúc với tác vụ GPU khác (dựng index): khi đó dùng pytest -m "not ollama".
"""

from __future__ import annotations

import pytest
import requests
from pipeline_testkit import P1, P2, P3, QUESTION, chunk

from core.config import load_config
from core.llm import OllamaLLM
from core.logger import AgentLogger
from core.schemas import Query
from pipeline import Pipeline


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def ollama_llm(cfg):
    try:
        tags = requests.get(cfg.llm.base_url + "/api/tags", timeout=2).json()
    except Exception:
        pytest.skip("Ollama chưa chạy")
    if not any(m.get("name") == cfg.llm.model for m in tags.get("models", [])):
        pytest.skip(f"chưa pull {cfg.llm.model}")
    return OllamaLLM(cfg.llm, seed=cfg.seed)


@pytest.mark.ollama
def test_given_context_real_ollama(cfg, ollama_llm, tmp_path):
    logger = AgentLogger(tmp_path, run_id="real-given")
    pipe = Pipeline(ollama_llm, None, logger, cfg)
    res = pipe.run(Query(id="real-given", text=QUESTION), passages=[chunk("a", P2), chunk("b", P1), chunk("c", P3)])
    assert res.status in ("ok", "degraded") and res.final is not None and res.final.text.strip()
    assert res.llm_calls >= 2 and res.prompt_tokens > 0
    agents = [r["agent"] for r in logger.read()]
    assert agents[0] == "context" and agents[1] == "writer" and agents[-1] == "pipeline"


@pytest.mark.ollama
@pytest.mark.retriever_index
@pytest.mark.data
def test_end_to_end_one_val_question(cfg, ollama_llm, tmp_path):
    from data import load_vietnamese_rag
    from data.store import dataset_dir
    from retriever.index import CHUNKS_FILE, index_dir

    if not (dataset_dir("vietnamese_rag", cfg) / "val.jsonl").is_file():
        pytest.skip("chưa có data/processed/vietnamese_rag")
    if not (index_dir(cfg) / CHUNKS_FILE).is_file():
        pytest.skip("chưa dựng index của M2")
    rec = next(r for r in load_vietnamese_rag("val", subsets=["BKAI_RAG"], cfg=cfg))
    logger = AgentLogger(tmp_path, run_id="real-e2e")
    from retriever import get_retriever

    pipe = Pipeline(ollama_llm, get_retriever(cfg), logger, cfg)
    res = pipe.run(rec.to_query())
    assert res.status in ("ok", "degraded"), res.error
    assert res.final is not None and res.final.text.strip()
    assert 1 <= len(res.passages) <= cfg.retriever.top_k
    assert all("passage_id" in p.metadata for p in res.passages)
    agents = [r["agent"] for r in logger.read()]
    assert agents[:3] == ["planner", "retriever", "writer"] and "critic" in agents and agents[-1] == "pipeline"
    pl = logger.read()[-1]
    assert pl["meta"]["stop_reason"] == res.stop_reason and pl["meta"]["steps"]
