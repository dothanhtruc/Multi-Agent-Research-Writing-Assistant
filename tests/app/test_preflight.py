"""Điều kiện chạy: mỗi lỗi thường gặp có thông báo và lệnh đúng."""

from __future__ import annotations

import pytest
import requests

from app import preflight
from core.config import load_config

MODEL = "qwen2.5:3b-instruct-q4_K_M"


class Resp:
    def __init__(self, names, status=200):
        self.names, self.status_code = names, status

    def raise_for_status(self):
        if self.status_code != 200:
            raise requests.HTTPError(str(self.status_code))

    def json(self):
        return {"models": [{"name": n} for n in self.names]}


@pytest.fixture
def cfg(tmp_path):
    c = load_config()
    c.paths.data_processed = tmp_path / "processed"
    c.paths.data_raw = tmp_path / "raw"
    return c


@pytest.fixture
def ollama(monkeypatch):
    def set_(value):
        def get(url, timeout):
            if isinstance(value, Exception):
                raise value
            return value
        monkeypatch.setattr(preflight.requests, "get", get)
    set_(Resp([MODEL]))
    return set_


def _index(cfg):
    from retriever.index import CHUNKS_FILE, EMB_FILE, META_FILE, index_dir

    d = index_dir(cfg)
    d.mkdir(parents=True)
    for f in (EMB_FILE, CHUNKS_FILE, META_FILE):
        (d / f).write_text("x")
    return d


def _embedding(cfg):
    from retriever.models import snapshot_dir

    d = snapshot_dir(cfg.retriever.embedding_model, cfg.retriever.embedding_revision, cfg)
    d.mkdir(parents=True)
    for f in ("tokenizer.json", "modules.json", "model.safetensors"):
        (d / f).write_text("x")


def test_all_good(cfg, ollama):
    _index(cfg)
    _embedding(cfg)
    assert preflight.check(cfg, has_cuda=lambda: False) == []  # đã có index thì không cần CUDA


@pytest.mark.parametrize("error", [requests.ConnectionError("x"), requests.Timeout("x")])
def test_ollama_down(cfg, ollama, error):
    ollama(error)
    p = preflight.check_ollama(cfg)
    assert p.key == "ollama_down" and p.commands == ("ollama serve",)


def test_ollama_bad_status(cfg, ollama):
    ollama(Resp([], status=500))
    assert preflight.check_ollama(cfg).key == "ollama_down"


def test_model_missing(cfg, ollama):
    ollama(Resp(["qwen2.5:1.5b-instruct-q4_K_M"]))
    p = preflight.check_ollama(cfg)
    assert p.key == "no_model" and p.commands == (f"ollama pull {MODEL}",)


def test_index_missing_with_cuda(cfg):
    p = preflight.check_index(cfg, has_cuda=lambda: True)
    assert p.key == "no_index"
    assert p.commands == (preflight.PREPARE, f"ollama stop {MODEL}", preflight.BUILD)
    (cfg.paths.data_processed / "vietnamese_rag").mkdir(parents=True)
    (cfg.paths.data_processed / "vietnamese_rag" / "meta.json").write_text("{}")
    assert preflight.PREPARE not in preflight.check_index(cfg, has_cuda=lambda: True).commands


def test_incomplete_index_counts_as_missing(cfg):
    from retriever.index import META_FILE

    (_index(cfg) / META_FILE).unlink()
    assert preflight.check_index(cfg, has_cuda=lambda: True).key == "no_index"


def test_index_missing_without_cuda_never_suggests_cpu_build(cfg, ollama):
    problems = preflight.check(cfg, has_cuda=lambda: False)
    assert [p.key for p in problems] == ["no_cuda"]
    assert "không hỗ trợ" in problems[0].detail and problems[0].commands == ()


def test_embedding_model_missing_explains_access(cfg):
    p = preflight.check_embedding_model(cfg)
    assert p.key == "no_embedding_model" and "duyệt" in p.detail
    assert cfg.retriever.embedding_model in p.detail and p.commands[0] == "hf auth login"


def test_order_when_everything_is_missing(cfg, ollama):
    ollama(requests.ConnectionError("x"))
    keys = [p.key for p in preflight.check(cfg, has_cuda=lambda: True)]
    assert keys == ["no_embedding_model", "no_index", "ollama_down"]


@pytest.mark.parametrize(("error", "key"), [
    ("writer: LLMError: Không kết nối được Ollama tại http://localhost:11434. Ollama đã chạy chưa?", "ollama_down"),
    ("writer: LLMError: Ollama không trả lời sau 120.0s", "timeout"),
    ("writer: LLMError: Ollama trả về HTTP 404: model not found", "no_model"),
    ("writer: LLMError: Ollama trả về HTTP 500: unable to allocate Vulkan0 buffer", "out_of_memory"),
    ("ZeroDivisionError: division by zero", "unknown"),
    (None, "unknown"),
])
def test_explain_error(cfg, error, key):
    p = preflight.explain_error(error, cfg)
    assert p.key == key
    assert "Error" not in p.title + p.detail and "Traceback" not in p.detail


def test_messages_match_the_llm_wrapper(cfg, monkeypatch):
    """explain_error dựa vào câu chữ của core.llm: đổi câu ở đó thì test này báo."""
    from core import llm as mod

    for exc, key in ((requests.ConnectionError("x"), "ollama_down"), (requests.Timeout("x"), "timeout")):
        def post(*a, _e=exc, **k):
            raise _e
        monkeypatch.setattr(mod.requests, "post", post)
        with pytest.raises(mod.LLMError) as err:
            mod.get_llm(cfg).generate("x")
        assert preflight.explain_error(str(err.value), cfg).key == key
