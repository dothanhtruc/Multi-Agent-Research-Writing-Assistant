"""Định vị / tải model embedding vào cache HF của project (paths.data_raw/hub, ổ D).

- Revision luôn được ghim: tác giả cập nhật model thì kết quả của mình vẫn không đổi.
- Chỉ tải file cần cho sentence-transformers (config, tokenizer, một file trọng số), bỏ qua
  bản ONNX (~2,3 GB) và các file phụ của bge-m3 (colbert/sparse).
- Đã có đủ file trong snapshot thì không gọi mạng.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from core.config import Config, load_config

# Revision ghim cho các model đã được duyệt (docs/design-decisions.md mục 6).
MODEL_REVISIONS: dict[str, str] = {
    "GreenNode/GreenNode-Embedding-Large-VN-Mixed-V1": "1d3dddb3862292dab4bd3eddf0664c0335ad5843",
    "AITeamVN/Vietnamese_Embedding": "dea33aa1ab339f38d66ae0a40e6c40e0a9249568",
    "BAAI/bge-m3": "5617a9f61b028005a4858fdac845db406aefb181",
}
MODEL_LICENSES: dict[str, str] = {
    "GreenNode/GreenNode-Embedding-Large-VN-Mixed-V1": "MIT",
    "AITeamVN/Vietnamese_Embedding": "Apache-2.0",
    "BAAI/bge-m3": "MIT",
}

WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")  # ưu tiên safetensors
BASE_PATTERNS = ["*.json", "*.model", "1_Pooling/*", "2_Normalize/*", "README.md", "LICENSE*"]


def hub_cache_dir(cfg: Config | None = None) -> Path:
    cfg = cfg or load_config()
    return Path(cfg.paths.data_raw) / "hub"


def configure_model_cache(cfg: Config | None = None) -> Path:
    """Trỏ cache HF (hub + xet) về thư mục của project. Gọi trước khi tải model."""
    from data.hub import configure_hub_cache

    cfg = cfg or load_config()
    configure_hub_cache(cfg)
    xet = str(Path(cfg.paths.data_raw) / "xet")
    os.environ.setdefault("HF_XET_CACHE", xet)
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None:
        constants.HF_XET_CACHE = os.environ["HF_XET_CACHE"]
    return hub_cache_dir(cfg)


def resolve_revision(model: str, cfg: Config | None = None) -> str:
    """Revision của model: lấy từ config nếu đúng model đang cấu hình, nếu không thì từ MODEL_REVISIONS."""
    cfg = cfg or load_config()
    if model == cfg.retriever.embedding_model and cfg.retriever.embedding_revision:
        return cfg.retriever.embedding_revision
    if model in MODEL_REVISIONS:
        return MODEL_REVISIONS[model]
    raise ValueError(f"chưa ghim revision cho {model}; thêm vào MODEL_REVISIONS hoặc config")


def snapshot_dir(model: str, revision: str, cfg: Config | None = None) -> Path:
    return hub_cache_dir(cfg) / f"models--{model.replace('/', '--')}" / "snapshots" / revision


def _is_complete(path: Path) -> bool:
    return (path / "tokenizer.json").is_file() and (path / "modules.json").is_file() and any(
        (path / w).is_file() for w in WEIGHT_FILES
    )


def ensure_model(model: str, revision: str | None = None, cfg: Config | None = None,
                 allow_download: bool = True) -> Path:
    """Trả về thư mục snapshot của model (tải về nếu chưa có và allow_download=True)."""
    cfg = cfg or load_config()
    revision = revision or resolve_revision(model, cfg)
    path = snapshot_dir(model, revision, cfg)
    if _is_complete(path):
        return path
    if not allow_download:
        raise FileNotFoundError(f"chưa có {model}@{revision[:7]} trong {hub_cache_dir(cfg)}")

    hub = configure_model_cache(cfg)
    from huggingface_hub import HfApi, snapshot_download

    files = set(HfApi().list_repo_files(model, revision=revision))
    weight = next((w for w in WEIGHT_FILES if w in files), None)
    if weight is None:
        raise FileNotFoundError(f"{model}@{revision[:7]} không có {WEIGHT_FILES}")
    out = Path(snapshot_download(model, revision=revision, cache_dir=str(hub),
                                 allow_patterns=[*BASE_PATTERNS, weight]))
    if not _is_complete(out):
        raise RuntimeError(f"tải {model} xong nhưng thiếu file trong {out}")
    return out
