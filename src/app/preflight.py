"""Kiểm điều kiện chạy trước khi nạp model, báo bằng lời dễ hiểu kèm lệnh cần chạy.

Không tự tải gì và không tự dựng index. Thiếu index mà máy không có CUDA thì nói thẳng là không hỗ trợ: dựng trên
CPU ước tính ~3,9 giờ (docs/design-decisions.md mục 6.8).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import requests

from core.config import Config
from retriever.index import CHUNKS_FILE, EMB_FILE, META_FILE, index_dir

PREPARE = "python scripts/prepare_data.py --only vietnamese_rag"
BUILD = "python scripts/build_index.py"


@dataclass(frozen=True)
class Problem:
    key: str
    title: str
    detail: str
    commands: tuple[str, ...] = ()


def cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def check_index(cfg: Config, has_cuda: Callable[[], bool] = cuda_available) -> Problem | None:
    path = index_dir(cfg)
    if all((path / f).is_file() for f in (EMB_FILE, CHUNKS_FILE, META_FILE)):
        return None
    if not has_cuda():
        return Problem(
            "no_cuda", "Chưa có index, và máy này không dựng được",
            "Dựng index cần GPU NVIDIA có CUDA và bản torch hỗ trợ CUDA. Demo không hỗ trợ dựng index bằng CPU. "
            "Nếu máy có GPU NVIDIA, kiểm tra lại bước cài torch trong README.",
        )
    commands = [f"ollama stop {cfg.llm.model}", BUILD]
    if not (cfg.paths.data_processed / "vietnamese_rag" / "meta.json").is_file():
        commands.insert(0, PREPARE)
    return Problem(
        "no_index", "Chưa có index tài liệu",
        "Dựng một lần, khoảng 6 phút trên GPU. Lệnh ollama stop nhả GPU trước khi dựng; nếu nó báo model không "
        "chạy thì bỏ qua.", tuple(commands),
    )


def check_embedding_model(cfg: Config) -> Problem | None:
    from retriever.models import ensure_model

    model = cfg.retriever.embedding_model
    try:
        ensure_model(model, cfg.retriever.embedding_revision, cfg, allow_download=False)
    except FileNotFoundError:
        return Problem(
            "no_embedding_model", "Chưa có embedding model",
            f"Model này cần được tác giả duyệt quyền tải: mở https://huggingface.co/{model}, đăng nhập và gửi yêu "
            "cầu. Được duyệt rồi thì đăng nhập Hugging Face trên máy và tải (khoảng 2,3 GB).",
            ("hf auth login", f"python -c \"from retriever.models import ensure_model; ensure_model('{model}')\""),
        )
    return None


def check_ollama(cfg: Config, timeout_s: float = 5) -> Problem | None:
    url, model = cfg.llm.base_url.rstrip("/"), cfg.llm.model
    try:
        resp = requests.get(url + "/api/tags", timeout=timeout_s)
        resp.raise_for_status()
        names = {m.get("name") for m in resp.json().get("models", [])}
    except (requests.RequestException, ValueError):
        return Problem("ollama_down", "Ollama chưa chạy",
                       f"Không gọi được Ollama ở {url}. Mở ứng dụng Ollama, hoặc chạy lệnh dưới ở một cửa sổ khác.",
                       ("ollama serve",))
    if model not in names and f"{model}:latest" not in names:
        return Problem("no_model", "Chưa tải model ngôn ngữ", f"Ollama chưa có {model} (khoảng 1,9 GB).",
                       (f"ollama pull {model}",))
    return None


def check(cfg: Config, has_cuda: Callable[[], bool] = cuda_available) -> list[Problem]:
    """Mọi vấn đề cần xử lý, theo đúng thứ tự nên làm. Rỗng = chạy được."""
    if cfg.llm.backend != "ollama":
        llm = None
    else:
        llm = check_ollama(cfg)
    index = check_index(cfg, has_cuda)
    if index is not None and index.key == "no_cuda":
        return [p for p in (index, llm) if p]
    return [p for p in (check_embedding_model(cfg), index, llm) if p]


def explain_error(error: str | None, cfg: Config) -> Problem:
    """Lỗi của một câu (PipelineResult.error) → lời dễ hiểu. Chi tiết kỹ thuật nằm trong file log."""
    text = error or ""
    low = text.lower()
    if "không kết nối được ollama" in low:
        return Problem("ollama_down", "Mất kết nối với Ollama", "Ollama đã tắt giữa chừng. Mở lại rồi hỏi lại.",
                       ("ollama serve",))
    if "không trả lời sau" in low:
        return Problem("timeout", "Model trả lời quá lâu",
                       f"Quá {cfg.llm.timeout_s:g} giây cho một lời gọi. Tắt bớt chương trình dùng GPU rồi hỏi lại.")
    if "http 404" in low:
        return Problem("no_model", "Chưa tải model ngôn ngữ", f"Ollama không có {cfg.llm.model}.",
                       (f"ollama pull {cfg.llm.model}",))
    if any(w in low for w in ("out of memory", "alloc", "vram", "requires more system memory")):
        return Problem("out_of_memory", "Hết bộ nhớ",
                       "Model không đủ bộ nhớ để chạy. Tắt chương trình khác đang dùng GPU, nhả model rồi hỏi lại.",
                       (f"ollama stop {cfg.llm.model}",))
    return Problem("unknown", "Không chạy được câu này", "Có lỗi ngoài dự kiến. Chi tiết nằm trong file log của lượt "
                                                       "chạy, ở thư mục outputs/logs.")
