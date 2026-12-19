"""Tải dataset từ Hugging Face Hub: ghim revision, cache trong data/raw/.

`datasets` >= 3 tải file gốc qua `huggingface_hub` vào ~/.cache/huggingface/hub bất kể
`cache_dir` (cache_dir chỉ giữ bản Arrow). `configure_hub_cache` đặt HF_HUB_CACHE về
data/raw/hub để mọi thứ nằm trong project. Import `datasets` muộn (trong hàm) để biến
môi trường kịp có tác dụng.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from core.config import Config, load_config

if TYPE_CHECKING:
    from datasets import Dataset

# Ghim commit của từng repo: tác giả cập nhật dataset thì dữ liệu của mình vẫn không đổi.
REVISIONS: dict[str, str] = {
    "bkai-foundation-models/vi-alpaca": "77fd8f9466d6354ea4ce48a7bd722cee1bf6f5c5",
    "sailor2/Vietnamese_RAG": "e42686d7f42a10b0f1d1469901dcf88f63b4f4bc",
    "AITeamVN/EvalRAGData": "be590414e25a5815c4e68243c859ec10e2e41303",
}


def configure_hub_cache(cfg: Config) -> str:
    """Đặt HF_HUB_CACHE = data/raw/hub (nếu người dùng chưa tự đặt). Trả về thư mục đang dùng."""
    os.environ.setdefault("HF_HUB_CACHE", str(cfg.paths.data_raw / "hub"))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    hub_cache = os.environ["HF_HUB_CACHE"]
    # huggingface_hub đọc biến môi trường lúc import; nếu đã import trước đó thì sửa thẳng hằng số.
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None:
        constants.HF_HUB_CACHE = hub_cache
    return hub_cache


def load_hf_split(
    repo_id: str,
    config_name: str | None = None,
    split: str = "train",
    cfg: Config | None = None,
) -> "Dataset":
    """Tải một split của dataset ở revision đã ghim, cache trong cfg.paths.data_raw."""
    cfg = cfg or load_config()
    configure_hub_cache(cfg)
    from datasets import load_dataset

    return load_dataset(
        repo_id,
        config_name,
        split=split,
        revision=REVISIONS[repo_id],
        cache_dir=str(cfg.paths.data_raw),
    )


def has_raw_cache(repo_id: str, cfg: Config | None = None) -> bool:
    """True nếu data/raw/ đã có cache Arrow của repo (dùng để skip test cần dữ liệu thật).

    `datasets` đặt tên thư mục cache kiểu `<owner>___<tên_snake_case>`, vd.
    `AITeamVN___eval_rag_data`, nên so sánh sau khi bỏ ký tự không phải chữ/số.
    """
    cfg = cfg or load_config()
    owner, name = repo_id.split("/")

    def norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", s.lower())

    root = Path(cfg.paths.data_raw)
    if not root.is_dir():
        return False
    return any(
        d.is_dir() and "___" in d.name and norm(d.name.split("___", 1)[1]) == norm(name)
        for d in root.glob(f"{owner}___*")
    )
