import random

from core.config import PROJECT_ROOT, load_config, set_seed


def test_load_default_config():
    cfg = load_config()
    assert cfg.seed == 42
    assert cfg.llm.backend == "ollama"
    assert cfg.llm.model.startswith("qwen2.5:3b")
    assert cfg.paths.logs == PROJECT_ROOT / "outputs" / "logs"
    assert cfg.paths.logs.is_absolute()


def test_overrides_merge_nested():
    cfg = load_config(overrides={"llm": {"backend": "fake", "generation": {"temperature": 0.0}}})
    assert cfg.llm.backend == "fake"
    assert cfg.llm.generation.temperature == 0.0
    # các khoá không ghi đè vẫn giữ giá trị trong file
    assert cfg.llm.generation.max_tokens == 512
    assert cfg.llm.model.startswith("qwen2.5:3b")


def test_load_from_env(tmp_path, monkeypatch):
    p = tmp_path / "c.yaml"
    p.write_text("seed: 7\nllm:\n  backend: fake\n", encoding="utf-8")
    monkeypatch.setenv("MA_CONFIG", str(p))
    cfg = load_config()
    assert cfg.seed == 7
    assert cfg.llm.backend == "fake"


def test_set_seed_reproducible():
    set_seed(123)
    a = [random.random() for _ in range(3)]
    set_seed(123)
    b = [random.random() for _ in range(3)]
    assert a == b
