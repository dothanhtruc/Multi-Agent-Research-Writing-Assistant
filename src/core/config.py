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


class PlannerConfig(BaseModel):
    temperature: float = Field(default=0.0, ge=0)  # output JSON → sinh tham lam cho ổn định
    max_tokens: int = Field(default=256, gt=0)
    max_sub_queries: int = Field(default=3, gt=0)  # mỗi truy vấn con = một lần retrieve


DEFAULT_WRITER_TEMPLATE = "writer"


class WriterConfig(BaseModel):
    temperature: float = Field(default=0.0, ge=0)  # 0,2 ở M3; 0 từ M4 để tái lập (mục 8.12)
    max_tokens: int = Field(default=512, gt=0)
    # Tên file trong src/agents/prompts/ (không đuôi). Bản mặc định không nằm trong mã hash config, bản khác thì
    # hash cả nội dung prompt (pipeline.result.config_fingerprint, mục 11.2).
    template: str = Field(default=DEFAULT_WRITER_TEMPLATE, min_length=1)


class CriticConfig(BaseModel):
    temperature: float = Field(default=0.0, ge=0)  # output JSON
    max_tokens: int = Field(default=768, gt=0)     # tới 12 câu × (đoạn trích + kết luận)
    max_issues: int = Field(default=5, gt=0)


class EditorConfig(BaseModel):
    temperature: float = Field(default=0.0, ge=0)  # như Writer
    max_tokens: int = Field(default=512, gt=0)


class AgentsConfig(BaseModel):
    """Tham số M3 — Agents (xem docs/design-decisions.md mục 7).

    Tham số sinh không ghi ở đây (top_p, num_ctx, seed) lấy từ llm.generation và seed.
    """

    # Trần token (ước lượng) cho phần passages, chung cho Writer/Critic/Editor để ba agent
    # thấy cùng một tập passages. num_ctx 4096 − output 512 − hướng dẫn/câu hỏi/bản nháp.
    max_passage_tokens: int = Field(default=1800, gt=0)
    # Ollama không có endpoint tokenize → ước lượng token = ceil(số ký tự / chars_per_token).
    # Đo thực tế 3,04–3,72 ký tự/token Qwen2.5 trên passages tiếng Việt; 3,0 để luôn ước lượng dư.
    chars_per_token: float = Field(default=3.0, gt=0)
    planner: PlannerConfig = Field(default_factory=PlannerConfig)
    writer: WriterConfig = Field(default_factory=WriterConfig)
    critic: CriticConfig = Field(default_factory=CriticConfig)
    editor: EditorConfig = Field(default_factory=EditorConfig)


class PipelineConfig(BaseModel):
    """Tham số M4 — Pipeline (xem docs/design-decisions.md mục 8).

    Số chunk lấy cho mỗi truy vấn và tổng số chunk đưa cho Writer đều là retriever.top_k; ngân sách
    token của passages là agents.max_passage_tokens (không thêm tham số trùng nghĩa ở đây).
    """

    use_planner: bool = True       # False → chỉ truy xuất bằng câu hỏi gốc (ablation)
    include_question: bool = True  # truy xuất thêm bằng câu hỏi gốc bên cạnh các truy vấn con
    max_rounds: int = Field(default=2, ge=0)        # số vòng Critic–Editor tối đa; 0 → chỉ Writer
    # Cổng sau Writer: bản nháp là câu trả lời mà Critic (chế độ refusal) nói tài liệu không có câu trả lời
    # → bản cuối là câu từ chối (docs mục 8.12). Mặc định tắt cho tới khi đo trên val.
    answerability_check: bool = False
    llm_retries: int = Field(default=1, ge=0)       # số lần thử lại mỗi bước khi gặp LLMError
    retry_backoff_s: float = Field(default=2.0, ge=0)
    deadline_s: float = Field(default=180, gt=0)    # hạn cho cả câu; quá hạn thì bỏ các bước tuỳ chọn


class Config(BaseModel):
    seed: int = 42
    paths: PathsConfig = Field(default_factory=PathsConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    retriever: RetrieverConfig = Field(default_factory=RetrieverConfig)
    agents: AgentsConfig = Field(default_factory=AgentsConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)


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
