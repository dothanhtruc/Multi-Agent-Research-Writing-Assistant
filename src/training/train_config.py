"""M5 — cấu hình huấn luyện đã chốt (docs/design-decisions.md mục 9).

Một nguồn duy nhất cho notebook Colab và cho test ở máy local: hyperparameter, tham số `TrainingArguments`
và `LoraConfig`, phiên bản thư viện ghim, tag llama.cpp. Không import transformers/peft ở đây (Colab cài sau
khi giải nén bundle; máy local không có peft).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from training.sft_data import DEFAULT_SYSTEM

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
# Commit trên HF Hub (2026-12-22). Cùng model với Ollama qwen2.5:3b-instruct-q4_K_M; license Qwen Research.
BASE_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"

# Thư viện huấn luyện: chỉ cài trên Colab (không phải dependency của project). transformers cùng bản với
# máy local để test ở local kiểm tra đúng API TrainingArguments sẽ chạy trên Colab.
LIB_PINS: dict[str, str] = {
    "transformers": "5.20.2",
    "peft": "0.22.0",
    "accelerate": "1.16.0",
}

# llama.cpp dùng để chuyển HF → GGUF và quantize. Script convert ghim transformers 4.57.6 + torch CPU
# (requirements/requirements-convert_hf_to_gguf.txt) → chạy trong venv riêng trên Colab.
LLAMA_CPP_TAG = "v1.2.0"
GGUF_QUANT = "Q4_K_M"

TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class SFTConfig:
    # model và dữ liệu
    base_model: str = BASE_MODEL
    base_revision: str = BASE_REVISION
    system_prompt: str = DEFAULT_SYSTEM
    max_seq_length: int = 1024        # phủ 99,85% mẫu train; mẫu dài hơn bị bỏ, không cắt
    n_train: int = 12_000             # tập con của 48.005 câu train (sau khi bỏ mẫu dài), chọn theo seed
    seed: int = 42
    # LoRA (base fp16, không QLoRA)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = TARGET_MODULES
    # tối ưu
    learning_rate: float = 1e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    optim: str = "adamw_torch"
    num_train_epochs: float = 1.0
    per_device_train_batch_size: int = 2   # logits 151.936 từ chiếm nhiều VRAM nhất → micro-batch nhỏ
    gradient_accumulation_steps: int = 8   # batch hiệu dụng 16
    # Eval tính loss trên logits fp16 + bản fp32 + log_softmax (~10 byte × hàng × token × 151.936). Chạy thử đo đỉnh
    # 9,88 GiB = ~6,2 GiB cố định + eval batch 4×657; với 4 thì batch val dài nhất (4×934) lên ~11,5 GiB / 14,6 GiB.
    # 2 → ~8,8 GiB: mọi batch khi chạy dài nhẹ hơn batch đã đo ở chạy thử. Không ảnh hưởng tới train.
    per_device_eval_batch_size: int = 2
    fp16: bool = True                      # T4 không có bf16 phần cứng
    gradient_checkpointing: bool = True
    # eval / checkpoint / log
    eval_steps: int = 125
    save_steps: int = 125                  # = eval_steps (load_best_model_at_end cần save_steps là bội của eval_steps)
    save_total_limit: int = 2              # + checkpoint tốt nhất
    logging_steps: int = 10
    # chạy thử
    dry_run_steps: int = 30
    dry_run_eval_steps: int = 10
    dry_run_eval_samples: int = 64

    def __post_init__(self) -> None:
        if self.save_steps % self.eval_steps:
            raise ValueError("save_steps phải là bội của eval_steps (load_best_model_at_end)")

    @property
    def effective_batch_size(self) -> int:
        return self.per_device_train_batch_size * self.gradient_accumulation_steps

    def steps_per_epoch(self, n_examples: int | None = None) -> int:
        n = self.n_train if n_examples is None else n_examples
        return -(-n // self.effective_batch_size)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["target_modules"] = list(self.target_modules)
        return d

    def config_hash(self) -> str:
        """12 ký tự sha256 của toàn bộ cấu hình: chạy tiếp chỉ khi trùng (tránh lẫn hai cấu hình trong một run)."""
        blob = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]

    def run_name(self, dry_run: bool = False) -> str:
        name = f"sft-r{self.lora_r}-n{self.n_train}-s{self.seed}"
        return name + "-dryrun" if dry_run else name

    def lora_kwargs(self) -> dict[str, Any]:
        """Tham số cho `peft.LoraConfig`."""
        return {
            "r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "target_modules": list(self.target_modules),
            "bias": "none",
            "task_type": "CAUSAL_LM",
        }

    def training_kwargs(self, output_dir: str | Path, dry_run: bool = False) -> dict[str, Any]:
        """Tham số cho `transformers.TrainingArguments` (5.20.2). Chạy thử: 30 step, eval/save mỗi 10 step."""
        eval_steps = self.dry_run_eval_steps if dry_run else self.eval_steps
        save_steps = self.dry_run_eval_steps if dry_run else self.save_steps
        return {
            "output_dir": str(output_dir),
            "seed": self.seed,
            "data_seed": self.seed,
            "num_train_epochs": self.num_train_epochs,
            "max_steps": self.dry_run_steps if dry_run else -1,
            "per_device_train_batch_size": self.per_device_train_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "per_device_eval_batch_size": self.per_device_eval_batch_size,
            "learning_rate": self.learning_rate,
            "lr_scheduler_type": self.lr_scheduler_type,
            "warmup_steps": self.warmup_ratio,  # số thực trong [0, 1) = tỉ lệ tổng số step
            "weight_decay": self.weight_decay,
            "max_grad_norm": self.max_grad_norm,
            "optim": self.optim,
            "fp16": self.fp16,
            "bf16": False,
            "gradient_checkpointing": self.gradient_checkpointing,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "train_sampling_strategy": "group_by_length",  # giảm padding (ghép ngẫu nhiên: 26% token là padding)
            "eval_strategy": "steps",
            "eval_steps": eval_steps,
            "save_strategy": "steps",
            "save_steps": save_steps,
            "save_total_limit": self.save_total_limit,
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
            "logging_steps": 1 if dry_run else self.logging_steps,
            "logging_first_step": True,
            "include_num_input_tokens_seen": "non_padding",
            "prediction_loss_only": True,
            "remove_unused_columns": False,
            "report_to": "none",
        }


@dataclass(frozen=True)
class ExportNames:
    """Tên file GGUF trên Drive và tên model trong Ollama cho từng bản xuất."""

    gguf: dict[str, str] = field(
        default_factory=lambda: {
            "finetuned": "qwen2.5-3b-vialpaca-Q4_K_M.gguf",
            "dryrun": "qwen2.5-3b-vialpaca-dryrun-Q4_K_M.gguf",
            "base": "qwen2.5-3b-instruct-llamacpp-Q4_K_M.gguf",
        }
    )
    ollama: dict[str, str] = field(
        default_factory=lambda: {
            "finetuned": "qwen2.5-3b-vialpaca:q4_K_M",
            "dryrun": "qwen2.5-3b-vialpaca-dryrun:q4_K_M",
            "base": "qwen2.5-3b-llamacpp:q4_K_M",
        }
    )


EXPORT_NAMES = ExportNames()
