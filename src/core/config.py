"""Config tập trung: đường dẫn, tham số model/sinh, seed.

Đọc từ YAML (mặc định configs/default.yaml), validate bằng pydantic.
Đường dẫn tương đối trong config được hiểu là tương đối với thư mục gốc project.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


class PathsConfig(BaseModel):
    data_raw: Path = Path("data/raw")
    data_processed: Path = Path("data/processed")
    outputs: Path = Path("outputs")
    logs: Path = Path("outputs/logs")

    def resolve(self, root: Path = PROJECT_ROOT) -> "PathsConfig":
        """Trả về bản sao với mọi đường dẫn tương đối đã đổi thành tuyệt đối theo root."""
        return PathsConfig(
            **{k: (v if v.is_absolute() else root / v) for k, v in self.model_dump().items()}
        )


class GenerationConfig(BaseModel):
    temperature: float = 0.2
    top_p: float = 0.9
    max_tokens: int = 512
    num_ctx: int = 4096


class LLMConfig(BaseModel):
    backend: Literal["ollama", "fake"] = "ollama"
    model: str = "qwen2.5:3b-instruct-q4_K_M"
    fallback_model: str | None = "qwen2.5:1.5b-instruct-q4_K_M"
    base_url: str = "http://localhost:11434"
    timeout_s: float = 120
    generation: GenerationConfig = Field(default_factory=GenerationConfig)


class RetrieverConfig(BaseModel):
    """Tham số M2 — Retriever (xem docs/design-decisions.md mục 6).

    Index nằm ở paths.data_processed/retriever/<index_name>; model embedding tải vào
    paths.data_raw/hub (cùng cache HF với dataset, trên ổ của project).
    """

    method: Literal["dense", "bm25", "hybrid"] = "dense"
    embedding_model: str = "GreenNode/GreenNode-Embedding-Large-VN-Mixed-V1"
    embedding_revision: str | None = "1d3dddb3862292dab4bd3eddf0664c0335ad5843"
    chunk_size: int = Field(default=256, gt=0)    # token theo tokenizer của embedding model
    chunk_overlap: int = Field(default=32, ge=0)  # token
    top_k: int = Field(default=5, gt=0)
    device: str = "cpu"          # encode câu hỏi lúc chạy pipeline (để dành VRAM cho LLM)
    build_device: str = "cuda"   # dựng index (offline, khi LLM không chiếm GPU)
    batch_size: int = Field(default=32, gt=0)
    fp16: bool = True            # chỉ áp dụng khi chạy trên cuda
    rrf_k: int = Field(default=60, gt=0)               # hybrid: score = Σ 1/(rrf_k + hạng)
    hybrid_candidates: int = Field(default=100, gt=0)  # hybrid: số ứng viên lấy từ mỗi nhánh
    index_name: str | None = None  # None → tự đặt theo model + chunk size + overlap

    @model_validator(mode="after")
    def _check_overlap(self) -> "RetrieverConfig":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(f"chunk_overlap ({self.chunk_overlap}) phải nhỏ hơn chunk_size ({self.chunk_size})")
        return self


class Config(BaseModel):
    seed: int = 42
    paths: PathsConfig = Field(default_factory=PathsConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    retriever: RetrieverConfig = Field(default_factory=RetrieverConfig)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(
    path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> Config:
    """Nạp config.

    Thứ tự ưu tiên của file: tham số `path` > biến môi trường MA_CONFIG > configs/default.yaml.
    `overrides` (dict lồng nhau) được merge đè lên sau cùng, ví dụ {"llm": {"backend": "fake"}}.
    Đường dẫn trong `paths` được trả về dạng tuyệt đối.
    """
    path = Path(path or os.environ.get("MA_CONFIG") or DEFAULT_CONFIG_PATH)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if overrides:
        raw = _deep_merge(raw, overrides)
    cfg = Config.model_validate(raw)
    cfg.paths = cfg.paths.resolve()
    return cfg


def set_seed(seed: int) -> None:
    """Cố định seed cho random, numpy và torch (nếu đã cài) để kết quả tái lập được."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
