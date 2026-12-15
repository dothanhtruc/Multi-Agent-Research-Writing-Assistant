import pytest
import requests

from core.config import load_config
from core.llm import LLM, FakeLLM, LLMError, OllamaLLM, get_llm


@pytest.fixture
def cfg():
    return load_config()


def test_get_llm_backends(cfg):
    assert isinstance(get_llm(cfg), OllamaLLM)
    fake = get_llm(load_config(overrides={"llm": {"backend": "fake"}}))
    assert isinstance(fake, FakeLLM)
    assert isinstance(fake, LLM)


def test_fake_llm_responses_in_order():
    llm = FakeLLM(responses=["a", "b"])
    assert [llm.generate("x"), llm.generate("y"), llm.generate("z")] == ["a", "b", "b"]
    assert llm.calls[0] == ("x", {})


def test_fake_llm_fn_and_default():
    assert FakeLLM(fn=lambda p, params: p.upper()).generate("abc") == "ABC"
    assert FakeLLM().generate("xin chào").startswith("[fake] xin chào")


def test_ollama_payload_defaults(cfg):
    llm = OllamaLLM(cfg.llm, seed=cfg.seed)
    payload = llm.build_payload("hi")
    assert payload["model"] == cfg.llm.model
    assert payload["stream"] is False
    opts = payload["options"]
    assert opts["num_predict"] == 512
    assert opts["num_ctx"] == 4096
    assert opts["seed"] == 42
    assert "max_tokens" not in opts


def test_ollama_payload_overrides(cfg):
    llm = OllamaLLM(cfg.llm, seed=cfg.seed)
    payload = llm.build_payload(
        "hi", temperature=0.0, max_tokens=64, stop=["\n\n"],
        system="Bạn là trợ lý.", format={"type": "object"},
    )
    assert payload["options"]["temperature"] == 0.0
    assert payload["options"]["num_predict"] == 64
    assert payload["options"]["stop"] == ["\n\n"]
    assert payload["system"] == "Bạn là trợ lý."
    assert payload["format"] == {"type": "object"}


def test_ollama_rejects_unknown_param(cfg):
    with pytest.raises(ValueError):
        OllamaLLM(cfg.llm).build_payload("hi", foo=1)


class _Resp:
    def __init__(self, status, data=None, text=""):
        self.status_code, self._data, self.text = status, data, text

    def json(self):
        return self._data


def test_ollama_generate_parses_response(cfg, monkeypatch):
    def fake_post(url, json, timeout):
        assert url.endswith("/api/generate")
        return _Resp(200, {"response": "Xin chào", "eval_count": 3, "prompt_eval_count": 5})

    monkeypatch.setattr(requests, "post", fake_post)
    llm = OllamaLLM(cfg.llm)
    assert llm.generate("hi") == "Xin chào"
    assert llm.last_meta["output_tokens"] == 3
    assert llm.last_meta["prompt_tokens"] == 5


def test_ollama_connection_error(cfg, monkeypatch):
    def fake_post(*a, **k):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests, "post", fake_post)
    with pytest.raises(LLMError, match="Không kết nối được"):
        OllamaLLM(cfg.llm).generate("hi")


def test_ollama_model_not_found(cfg, monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *a, **k: _Resp(404, text="model not found"))
    with pytest.raises(LLMError, match="ollama pull"):
        OllamaLLM(cfg.llm).generate("hi")


def _ollama_ready(cfg) -> bool:
    try:
        tags = requests.get(cfg.llm.base_url + "/api/tags", timeout=2).json()
    except Exception:
        return False
    return any(m.get("name") == cfg.llm.model for m in tags.get("models", []))


@pytest.mark.ollama
def test_ollama_real_generate(cfg):
    if not _ollama_ready(cfg):
        pytest.skip(f"Ollama chưa chạy hoặc chưa pull {cfg.llm.model}")
    out = OllamaLLM(cfg.llm, seed=cfg.seed).generate("Thủ đô của Việt Nam là gì? Trả lời một từ.", max_tokens=16)
    assert "Hà Nội" in out
