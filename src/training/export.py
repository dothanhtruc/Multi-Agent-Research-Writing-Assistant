"""M5 — kiểm tra khi xuất model (merge LoRA → safetensors fp16 → GGUF): chỉ dùng thư viện chuẩn.

Merge trên Colab: nạp base fp16, `PeftModel.from_pretrained(...).merge_and_unload()`, `save_pretrained` phần
trọng số; các file không phải trọng số (config, tokenizer) **chép nguyên từ snapshot base** (`COPY_FROM_BASE`)
để converter của llama.cpp (chạy với transformers 4.57.6 trong venv riêng) đọc đúng định dạng gốc, và vì
merge chỉ đổi trọng số. Trước khi convert, `compare_with_base` kiểm tra tên + shape tensor trùng base.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

# File không phải trọng số, chép từ snapshot base sang thư mục merged (ghi đè bản transformers 5 vừa ghi).
COPY_FROM_BASE = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
)


def safetensors_header(path: str | Path) -> dict[str, Any]:
    """Header JSON của một file safetensors (8 byte độ dài little-endian + JSON), không đọc trọng số."""
    with open(path, "rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    return header


def safetensors_shapes(model_dir: str | Path) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Tên tensor → (dtype, shape) trên mọi file *.safetensors của thư mục model."""
    files = sorted(Path(model_dir).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"không có *.safetensors trong {model_dir}")
    out: dict[str, tuple[str, tuple[int, ...]]] = {}
    for path in files:
        for name, info in safetensors_header(path).items():
            if name in out:
                raise ValueError(f"tensor {name} xuất hiện ở nhiều file")
            out[name] = (info["dtype"], tuple(info["shape"]))
    return out


def compare_with_base(merged_dir: str | Path, base_dir: str | Path) -> list[str]:
    """Lỗi (rỗng = khớp): thiếu/thừa tensor, sai shape. Không so dtype (base bf16, merged fp16)."""
    merged = safetensors_shapes(merged_dir)
    base = safetensors_shapes(base_dir)
    errors = [f"thiếu {n}" for n in sorted(set(base) - set(merged))]
    errors += [f"thừa {n}" for n in sorted(set(merged) - set(base))]  # vd. tensor lora_* chưa merge
    errors += [
        f"sai shape {n}: {merged[n][1]} ≠ {base[n][1]}"
        for n in sorted(set(base) & set(merged))
        if merged[n][1] != base[n][1]
    ]
    return errors
