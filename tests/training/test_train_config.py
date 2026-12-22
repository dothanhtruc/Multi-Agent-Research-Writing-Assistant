"""Cấu hình huấn luyện M5: giá trị đã chốt, tham số hợp lệ với TrainingArguments của transformers đã ghim."""

from __future__ import annotations

import dataclasses
from importlib.metadata import PackageNotFoundError, version

import pytest

from training.train_config import EXPORT_NAMES, LIB_PINS, SFTConfig


def test_defaults_match_approved_proposal():
    cfg = SFTConfig()
    assert cfg.base_model == "Qwen/Qwen2.5-3B-Instruct"
    assert (cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout) == (16, 32, 0.05)
    assert cfg.learning_rate == 1e-4 and cfg.lr_scheduler_type == "cosine"
    assert cfg.effective_batch_size == 16
    assert (cfg.max_seq_length, cfg.n_train, cfg.seed) == (1024, 12_000, 42)
    assert cfg.steps_per_epoch() == 750
    assert cfg.fp16 is True


def test_config_hash_stable_and_sensitive():
    a, b = SFTConfig(), SFTConfig()
    assert a.config_hash() == b.config_hash()
    assert a.config_hash() != SFTConfig(learning_rate=2e-4).config_hash()


def test_save_steps_must_be_multiple_of_eval_steps():
    with pytest.raises(ValueError):
        SFTConfig(eval_steps=100, save_steps=150)


def test_run_names():
    cfg = SFTConfig()
    assert cfg.run_name() == "sft-r16-n12000-s42"
    assert cfg.run_name(dry_run=True) == "sft-r16-n12000-s42-dryrun"


def test_lora_kwargs():
    kw = SFTConfig().lora_kwargs()
    assert kw["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    assert kw["task_type"] == "CAUSAL_LM"


def test_dry_run_kwargs(tmp_path):
    cfg = SFTConfig()
    full = cfg.training_kwargs(tmp_path)
    dry = cfg.training_kwargs(tmp_path, dry_run=True)
    assert full["max_steps"] == -1 and full["eval_steps"] == full["save_steps"] == 125
    assert dry["max_steps"] == 30 and dry["eval_steps"] == dry["save_steps"] == 10
    assert full["seed"] == full["data_seed"] == 42
    assert full["bf16"] is False


def test_export_names_cover_targets():
    assert set(EXPORT_NAMES.gguf) == set(EXPORT_NAMES.ollama) == {"finetuned", "dryrun", "base"}
    assert all(name.endswith("-Q4_K_M.gguf") for name in EXPORT_NAMES.gguf.values())


# ---------------------------------------------------------------- transformers đã ghim


def test_training_kwargs_are_training_arguments_fields(tmp_path):
    transformers = pytest.importorskip("transformers")
    fields = {f.name for f in dataclasses.fields(transformers.TrainingArguments)}
    unknown = set(SFTConfig().training_kwargs(tmp_path)) - fields
    assert not unknown, f"TrainingArguments {transformers.__version__} không có: {sorted(unknown)}"


def test_local_transformers_matches_colab_pin():
    try:
        local = version("transformers")
    except PackageNotFoundError:
        pytest.skip("máy local chưa cài transformers")
    if local != LIB_PINS["transformers"]:
        pytest.skip(f"transformers local {local} ≠ bản ghim cho Colab {LIB_PINS['transformers']}: test API không đại diện")


def test_training_arguments_construct(tmp_path):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate", reason="TrainingArguments cần accelerate (chỉ cài trên Colab)")
    import torch

    kw = SFTConfig().training_kwargs(tmp_path / "out", dry_run=True)
    if not torch.cuda.is_available():
        kw["fp16"] = False
    args = transformers.TrainingArguments(**kw)
    assert args.train_sampling_strategy == "group_by_length"
    assert args.load_best_model_at_end
