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


def test_agents_config_defaults_match_yaml():
    from core.config import AgentsConfig

    cfg = load_config()
    # giá trị trong YAML trùng mặc định của code: config cũ không có khoá agents vẫn chạy như nhau
    assert cfg.agents == AgentsConfig()
    assert cfg.agents.planner.temperature == 0.0
    assert cfg.agents.writer.max_tokens == 512
    assert cfg.agents.max_passage_tokens == 1800


def test_pipeline_config_defaults_match_yaml():
    from core.config import PipelineConfig

    cfg = load_config()
    # giá trị trong YAML trùng mặc định của code: config cũ không có khoá pipeline vẫn chạy như nhau
    assert cfg.pipeline == PipelineConfig()
    assert cfg.pipeline.max_rounds == 2
    assert cfg.pipeline.use_planner is True
    assert cfg.pipeline.answerability_check is False


def test_pipeline_config_override_and_validation(tmp_path):
    import pytest
    from pydantic import ValidationError

    cfg = load_config(overrides={"pipeline": {"max_rounds": 0}})
    assert cfg.pipeline.max_rounds == 0
    assert cfg.pipeline.deadline_s == 180
    with pytest.raises(ValidationError):
        load_config(overrides={"pipeline": {"max_rounds": -1}})


def test_agents_config_partial_override_keeps_other_keys(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("agents:\n  critic:\n    temperature: 0.5\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg.agents.critic.temperature == 0.5
    assert cfg.agents.critic.max_tokens == 768
    assert cfg.agents.planner.max_sub_queries == 3
