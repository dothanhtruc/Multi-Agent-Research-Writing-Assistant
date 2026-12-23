"""M5 — dữ liệu SFT: bản ghi vi-alpaca → hội thoại Qwen2.5 → input_ids/labels (loss chỉ trên phần assistant).

Module chỉ dùng thư viện chuẩn (torch chỉ cần cho `SFTCollator`), không import `core`/`data` của project:
nó chạy cả ở máy local (test, thống kê token) lẫn trong bundle trên Colab (docs/design-decisions.md mục 9).
Bản ghi là dict (đọc từ JSONL) hoặc object có thuộc tính `id/instruction/input/output` (`AlpacaRecord`).

Chat template = đúng chuỗi Qwen2.5 mà Ollama dựng cho `qwen2.5:3b-instruct-q4_K_M` khi agent gửi `system` +
`prompt` (một lượt user). Đã kiểm chứng: `apply_chat_template` của tokenizer HF cho cùng chuỗi, và gửi chuỗi
này cho Ollama với `raw: true` ra cùng `prompt_eval_count` và cùng output như khi để Ollama tự dựng.

Cách dựng một mẫu (giống lúc suy luận: Ollama tokenize prompt đến hết `<|im_start|>assistant\\n` rồi model sinh):

    input_ids = tok(prompt) + tok(output) + [<|im_end|>]
    labels    = [-100] * len(tok(prompt)) + tok(output) + [<|im_end|>]

Loss tính trên output và `<|im_end|>` (để model học dừng); không có `\\n` sau `<|im_end|>` vì lúc chạy model
dừng ngay ở token đó.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_SYSTEM = "Bạn là một trợ lý AI hữu ích. Hãy trả lời bằng tiếng Việt."
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
IGNORE_INDEX = -100

FIELDS = ("id", "instruction", "input", "output")


# ---------------------------------------------------------------- bản ghi → hội thoại


def record_fields(rec: Any) -> dict[str, str]:
    """dict hoặc object có thuộc tính → dict đủ 4 trường (`input` có thể rỗng)."""
    if isinstance(rec, Mapping):
        out = {k: rec.get(k) or "" for k in FIELDS}
    else:
        out = {k: getattr(rec, k, "") or "" for k in FIELDS}
    missing = [k for k in ("id", "instruction", "output") if not out[k]]
    if missing:
        raise ValueError(f"bản ghi {out['id'] or '?'} thiếu trường {missing}")
    return out


def user_content(rec: Any) -> str:
    """Lượt user: instruction, nối thêm input (nếu có) sau một dòng trống."""
    r = record_fields(rec)
    return r["instruction"] if not r["input"] else f"{r['instruction']}\n\n{r['input']}"


def to_messages(rec: Any, system: str = DEFAULT_SYSTEM) -> list[dict[str, str]]:
    """Hội thoại 3 lượt system / user / assistant theo định dạng `apply_chat_template`."""
    r = record_fields(rec)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content(r)},
        {"role": "assistant", "content": r["output"]},
    ]


def render_prompt(system: str, user: str) -> str:
    """Chuỗi prompt Qwen2.5 đến hết lượt mở của assistant (đúng nhánh `.Messages` trong TEMPLATE của Ollama)."""
    return (
        f"{IM_START}system\n{system}{IM_END}\n"
        f"{IM_START}user\n{user}{IM_END}\n"
        f"{IM_START}assistant\n"
    )


# ---------------------------------------------------------------- tokenize


@dataclass(frozen=True)
class Example:
    """Một mẫu đã tokenize. `labels` = IGNORE_INDEX ở phần prompt."""

    id: str
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]

    @property
    def length(self) -> int:
        return len(self.input_ids)

    @property
    def n_completion(self) -> int:
        return sum(1 for x in self.labels if x != IGNORE_INDEX)

    @property
    def n_prompt(self) -> int:
        return self.length - self.n_completion

    def to_features(self) -> dict[str, list[int]]:
        return {"input_ids": list(self.input_ids), "labels": list(self.labels)}


def _token_ids(tokenizer: Any, texts: list[str]) -> list[list[int]]:
    return list(tokenizer(texts, add_special_tokens=False)["input_ids"])


def build_examples(
    records: Iterable[Any],
    tokenizer: Any,
    system: str = DEFAULT_SYSTEM,
    batch_size: int = 1000,
) -> list[Example]:
    """Tokenize theo lô. `tokenizer(texts, add_special_tokens=False)["input_ids"]` và
    `tokenizer.convert_tokens_to_ids("<|im_end|>")` là hai thứ duy nhất cần có (tokenizer HF thoả mãn)."""
    im_end_id = tokenizer.convert_tokens_to_ids(IM_END)
    if not isinstance(im_end_id, int) or im_end_id < 0:
        raise ValueError(f"tokenizer không có token {IM_END}")
    rows = [record_fields(r) for r in records]
    out: list[Example] = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        prompts = _token_ids(tokenizer, [render_prompt(system, user_content(r)) for r in chunk])
        outputs = _token_ids(tokenizer, [r["output"] for r in chunk])
        for r, p, o in zip(chunk, prompts, outputs):
            completion = list(o) + [im_end_id]
            out.append(
                Example(
                    id=r["id"],
                    input_ids=tuple(list(p) + completion),
                    labels=tuple([IGNORE_INDEX] * len(p) + completion),
                )
            )
    return out


def filter_by_length(examples: Sequence[Example], max_len: int) -> tuple[list[Example], list[str]]:
    """Bỏ (không cắt) mẫu dài hơn max_len: cắt output sẽ dạy model dừng giữa câu. Trả về (giữ, id bị bỏ)."""
    kept = [e for e in examples if e.length <= max_len]
    dropped = sorted(e.id for e in examples if e.length > max_len)
    return kept, dropped


def select_subset(examples: Sequence[Example], n: int | None, seed: int) -> list[Example]:
    """Chọn n mẫu theo seed, không phụ thuộc thứ tự đầu vào; kết quả sắp theo id.

    Sắp id → `random.Random(seed).sample` → sắp lại theo id. n=None hoặc n ≥ số mẫu → lấy hết.
    """
    by_id = sorted(examples, key=lambda e: e.id)
    if len({e.id for e in by_id}) != len(by_id):
        raise ValueError("id bị trùng")
    if n is None or n >= len(by_id):
        return by_id
    if n <= 0:
        raise ValueError(f"n phải > 0, nhận {n}")
    chosen = set(random.Random(seed).sample([e.id for e in by_id], n))
    return [e for e in by_id if e.id in chosen]


# ---------------------------------------------------------------- kiểm tra split và thống kê


def ids_sha256(ids: Iterable[str]) -> str:
    """sha256 của danh sách id theo đúng thứ tự (mỗi id một dòng)."""
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def records_sha256(records: Iterable[Any]) -> str:
    """sha256 nội dung (id, instruction, input, output) theo thứ tự; không phụ thuộc cách ghi JSON của file."""
    h = hashlib.sha256()
    for rec in records:
        r = record_fields(rec)
        h.update(json.dumps([r[k] for k in FIELDS], ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def percentile(sorted_values: Sequence[int], q: float) -> int:
    """Phân vị kiểu nearest-rank trên dãy đã sắp (q ∈ [0, 1])."""
    if not sorted_values:
        raise ValueError("dãy rỗng")
    return sorted_values[min(len(sorted_values) - 1, int(q * len(sorted_values)))]


QUANTILES = {"p50": 0.5, "p90": 0.9, "p95": 0.95, "p99": 0.99, "p99.9": 0.999}


def _dist(values: list[int]) -> dict[str, float | int]:
    s = sorted(values)
    out: dict[str, float | int] = {"mean": round(sum(s) / len(s), 1)}
    out.update({k: percentile(s, q) for k, q in QUANTILES.items()})
    out["max"] = s[-1]
    return out


def token_summary(examples: Sequence[Example], thresholds: Sequence[int] = (512, 768, 1024, 1536, 2048)) -> dict[str, Any]:
    """Số mẫu, tổng token (tổng / phần prompt / phần tính loss), phân bố độ dài, số mẫu vượt ngưỡng."""
    if not examples:
        raise ValueError("không có mẫu")
    total = [e.length for e in examples]
    return {
        "n": len(examples),
        "ids_sha256": ids_sha256(e.id for e in examples),
        "tokens_total": sum(total),
        "tokens_prompt": sum(e.n_prompt for e in examples),
        "tokens_completion": sum(e.n_completion for e in examples),
        "total": _dist(total),
        "prompt": _dist([e.n_prompt for e in examples]),
        "completion": _dist([e.n_completion for e in examples]),
        "over": {str(t): sum(1 for x in total if x > t) for t in thresholds},
    }


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- collator


class SFTCollator:
    """Pad phải tới mẫu dài nhất trong batch: input_ids bằng pad_token_id, labels bằng -100, attention_mask 0.

    Bỏ qua khoá khác (vd. `length`). Trả về tensor torch (import muộn để module dùng được khi không có torch).
    """

    def __init__(self, pad_token_id: int):
        if pad_token_id is None:
            raise ValueError("cần pad_token_id")
        self.pad_token_id = pad_token_id

    def __call__(self, features: Sequence[Mapping[str, Sequence[int]]]) -> dict[str, Any]:
        import torch

        width = max(len(f["input_ids"]) for f in features)
        ids, labels, mask = [], [], []
        for f in features:
            n = len(f["input_ids"])
            if len(f["labels"]) != n:
                raise ValueError("input_ids và labels khác độ dài")
            pad = width - n
            ids.append(list(f["input_ids"]) + [self.pad_token_id] * pad)
            labels.append(list(f["labels"]) + [IGNORE_INDEX] * pad)
            mask.append([1] * n + [0] * pad)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
