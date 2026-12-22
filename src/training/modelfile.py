"""M5 — Modelfile cho model sau fine-tune: chép mọi thứ của model gốc, chỉ thay FROM bằng file GGUF mới.

Ollama 0.40.25 không quantize GGUF khi import và `ADAPTER` đã deprecated (docs/design-decisions.md mục 9), nên
model mới là một GGUF Q4_K_M đã merge, dựng bằng `FROM <đường dẫn .gguf>` + TEMPLATE / SYSTEM / PARAMETER /
LICENSE y hệt model gốc (lấy từ `ollama show --modelfile`). TEMPLATE khai báo tường minh nên Ollama dựng prompt
bằng Go template như model gốc (`template_source = go_template`), không dùng chat template trong metadata GGUF.

`compare_show` so kết quả `/api/show` (verbose) của hai model: template, system, license, tham số, nguồn template,
capabilities và metadata kiến trúc/tokenizer phải trùng.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

# Lệnh không chép sang model mới: nguồn trọng số do mình đặt lại.
REPLACED = {"FROM", "ADAPTER"}

# Trường của /api/show phải trùng giữa model gốc và model mới.
SHOW_FIELDS = ("template", "system", "license", "parameters", "template_source", "capabilities")
# Metadata GGUF phải trùng: kiến trúc, kiểu quantize, tokenizer (từ vựng, merges, token đặc biệt).
MODEL_INFO_KEYS = (
    "general.architecture",
    "general.file_type",
    "qwen2.attention.head_count",
    "qwen2.attention.head_count_kv",
    "qwen2.block_count",
    "qwen2.context_length",
    "qwen2.embedding_length",
    "qwen2.feed_forward_length",
    "qwen2.rope.freq_base",
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.token_type",
)
# Khác ở đây chỉ cảnh báo: converter llama.cpp mới có thể gắn loại token (control/user-defined) khác bản GGUF của
# thư viện Ollama mà từ vựng vẫn trùng. Các khác biệt còn lại là lỗi.
WARN_ONLY = {"model_info.tokenizer.ggml.token_type"}


def parse_modelfile(text: str) -> list[tuple[str, str]]:
    """Modelfile → [(LỆNH, nguyên văn khối lệnh)]. Bỏ dòng chú thích/dòng trống ở cấp ngoài; giữ nguyên khối
    `\"\"\"...\"\"\"` nhiều dòng (TEMPLATE, LICENSE, SYSTEM...), kể cả dòng trống hay dấu # bên trong."""
    out: list[tuple[str, str]] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        i += 1
        if not stripped or stripped.startswith("#"):
            continue
        instr, _, rest = stripped.partition(" ")
        block = [line]
        if rest.lstrip().startswith('"""') and rest.count('"""') < 2:
            while i < len(lines):
                block.append(lines[i])
                i += 1
                if '"""' in block[-1]:
                    break
            else:
                raise ValueError(f"khối {instr} không đóng \"\"\"")
        out.append((instr.upper(), "\n".join(block)))
    return out


def build_modelfile(base_modelfile: str, gguf_path: str | Path) -> str:
    """Modelfile mới: `FROM <gguf>` + mọi lệnh khác của model gốc, đúng thứ tự và nguyên văn."""
    gguf = Path(gguf_path)
    if not gguf.is_absolute():
        raise ValueError(f"cần đường dẫn tuyệt đối cho GGUF: {gguf}")
    if " " in str(gguf):
        raise ValueError(f"đường dẫn GGUF có dấu cách: {gguf}")
    instructions = parse_modelfile(base_modelfile)
    if not any(instr == "TEMPLATE" for instr, _ in instructions):
        raise ValueError("Modelfile gốc không có TEMPLATE: model mới sẽ không dựng prompt như model gốc")
    kept = [block for instr, block in instructions if instr not in REPLACED]
    return "\n".join([f"FROM {gguf}", *kept]) + "\n"


def _norm(value: Any) -> Any:
    return value.strip() if isinstance(value, str) else value


def compare_show(base: Mapping[str, Any], new: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """So hai kết quả `/api/show` (verbose=true) → (lỗi, cảnh báo). Hai danh sách rỗng = trùng hoàn toàn."""
    diffs = [(k, f"{k} khác") for k in SHOW_FIELDS if _norm(base.get(k)) != _norm(new.get(k))]
    bi, ni = base.get("model_info") or {}, new.get("model_info") or {}
    for key in MODEL_INFO_KEYS:
        b, n = bi.get(key), ni.get(key)
        if b != n:
            if isinstance(b, list) and isinstance(n, list):
                n_diff = sum(x != y for x, y in zip(b, n)) + abs(len(b) - len(n))
                shown = f"{n_diff}/{max(len(b), len(n))} phần tử khác"
            else:
                shown = f"{b} ≠ {n}"
            diffs.append((f"model_info.{key}", f"model_info.{key}: {shown}"))
    errors = [msg for key, msg in diffs if key not in WARN_ONLY]
    warnings = [msg for key, msg in diffs if key in WARN_ONLY]
    return errors, warnings
