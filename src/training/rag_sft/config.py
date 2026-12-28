"""M6c — cấu hình huấn luyện đã duyệt: như M5 (`training.train_config`), chỉ đổi những gì dữ liệu RAG đòi hỏi.

Khác M5: mẫu dài tới 2.048 token nên batch 1; tích luỹ 8 (M5: 16 mẫu/step) để 2.600 mẫu vẫn cho 325 step; lấy mẫu ngẫu
nhiên thay vì group_by_length, vì batch 1 không có padding còn độ dài lại đi theo loại mẫu.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from training.train_config import ExportNames, SFTConfig

BUNDLE_ROOT = "m6c_bundle"
DATA_SUBDIR = "data/rag_sft"
FINGERPRINT_FILE = "m6c_data_fingerprint.json"
TOKEN_STATS_FILE = "m6c_token_stats.json"
SPLITS = ("train", "holdout")


@dataclass(frozen=True)
class RagSFTConfig(SFTConfig):
    # system_prompt = phần [system] của prompt Writer, đọc từ meta.json của dữ liệu (rag_config), không chép vào đây
    system_prompt: str = ""
    max_seq_length: int = 2048
    n_train: int = 2_600
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    per_device_eval_batch_size: int = 1
    eval_steps: int = 65          # 325 step → 5 lần eval + 1 lần đo base
    save_steps: int = 65
    logging_steps: int = 5
    dry_run_eval_samples: int = 32

    def run_name(self, dry_run: bool = False) -> str:
        name = f"ragsft-r{self.lora_r}-n{self.n_train}-s{self.seed}"
        return name + "-dryrun" if dry_run else name

    def training_kwargs(self, output_dir: str | Path, dry_run: bool = False) -> dict[str, Any]:
        return {**super().training_kwargs(output_dir, dry_run), "train_sampling_strategy": "random"}


def rag_config(meta: dict[str, Any]) -> RagSFTConfig:
    """Cấu hình cho đúng bộ dữ liệu của meta.json: system prompt và số mẫu train lấy từ dữ liệu."""
    if not meta.get("system_prompt"):
        raise ValueError("meta.json thiếu system_prompt")
    return RagSFTConfig(system_prompt=meta["system_prompt"], n_train=meta["counts"]["train"])


# Không xuất lại base: mốc "trước fine-tune" là qwen2.5-3b-llamacpp:q4_K_M đã có từ M5 (cùng quy trình GGUF).
RAG_EXPORT_NAMES = ExportNames(
    gguf={
        "finetuned": "qwen2.5-3b-ragsft-Q4_K_M.gguf",
        "dryrun": "qwen2.5-3b-ragsft-dryrun-Q4_K_M.gguf",
    },
    ollama={
        "finetuned": "qwen2.5-3b-ragsft:q4_K_M",
        "dryrun": "qwen2.5-3b-ragsft-dryrun:q4_K_M",
    },
)


@dataclass(frozen=True)
class DataVersion:
    """File của từng bản dữ liệu ở máy local. Trong bundle, hai file đối chiếu luôn mang tên FINGERPRINT_FILE và
    TOKEN_STATS_FILE, nên notebook dùng chung cho mọi bản."""

    dataset: str
    fingerprint: str
    token_stats: str
    bundle: str
    exports: ExportNames


VERSIONS: dict[int, DataVersion] = {
    1: DataVersion("m6c_rag_sft", FINGERPRINT_FILE, TOKEN_STATS_FILE, "m6c_bundle.zip", RAG_EXPORT_NAMES),
    2: DataVersion("m6c_rag_sft_v2", "m6c_v2_data_fingerprint.json", "m6c_v2_token_stats.json", "m6c_v2_bundle.zip",
                   ExportNames(gguf={"finetuned": "qwen2.5-3b-ragsft2-Q4_K_M.gguf",
                                     "dryrun": "qwen2.5-3b-ragsft2-dryrun-Q4_K_M.gguf"},
                               ollama={"finetuned": "qwen2.5-3b-ragsft2:q4_K_M",
                                       "dryrun": "qwen2.5-3b-ragsft2-dryrun:q4_K_M"})),
}


def export_names(meta: dict[str, Any]) -> ExportNames:
    """Tên bản xuất theo bản dữ liệu ghi trong meta.json (bản 1 không ghi `version`)."""
    return VERSIONS[meta.get("version", 1)].exports
