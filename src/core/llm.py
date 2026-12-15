"""Wrapper gọi LLM local, không phụ thuộc runtime.

Mọi agent chỉ dùng interface chung:

    llm.generate(prompt, **params) -> str

Tham số hỗ trợ (đều tuỳ chọn, ghi đè giá trị trong config):
    temperature, top_p, max_tokens, num_ctx, seed, stop (list[str]),
    system (str: system prompt),
    format ("json" hoặc dict JSON schema: ép output có cấu trúc, dùng cho Critic).

Đổi runtime (vd. sang llama.cpp) = thêm một backend mới ở đây, không sửa code agent.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

import requests

from core.config import Config, LLMConfig, load_config


class LLMError(RuntimeError):
    """Lỗi khi gọi LLM (không kết nối được, timeout, model chưa pull, ...)."""


@runtime_checkable
class LLM(Protocol):
    model: str

    def generate(self, prompt: str, **params: Any) -> str: ...


class OllamaLLM:
    """Backend gọi Ollama qua HTTP API (/api/generate, không stream)."""

    # Tham số đi vào "options" của Ollama; max_tokens được đổi tên thành num_predict.
    _OPTION_KEYS = {"temperature", "top_p", "top_k", "num_ctx", "seed", "stop", "repeat_penalty"}

    def __init__(self, cfg: LLMConfig, seed: int | None = None):
        self.cfg = cfg
        self.model = cfg.model
        self.default_seed = seed
        self.last_meta: dict[str, Any] = {}

    def build_payload(self, prompt: str, **params: Any) -> dict[str, Any]:
        merged: dict[str, Any] = self.cfg.generation.model_dump()
        if self.default_seed is not None:
            merged["seed"] = self.default_seed
        merged.update(params)

        payload: dict[str, Any] = {"model": self.model, "prompt": prompt, "stream": False}
        options: dict[str, Any] = {}
        for key, value in merged.items():
            if value is None:
                continue
            if key == "max_tokens":
                options["num_predict"] = value
            elif key in self._OPTION_KEYS:
                options[key] = value
            elif key in ("system", "format"):
                payload[key] = value
            else:
                raise ValueError(f"Tham số không hỗ trợ: {key!r}")
        payload["options"] = options
        return payload

    def generate(self, prompt: str, **params: Any) -> str:
        payload = self.build_payload(prompt, **params)
        url = self.cfg.base_url.rstrip("/") + "/api/generate"
        start = time.perf_counter()
        try:
            resp = requests.post(url, json=payload, timeout=self.cfg.timeout_s)
        except requests.ConnectionError as e:
            raise LLMError(
                f"Không kết nối được Ollama tại {self.cfg.base_url}. Ollama đã chạy chưa?"
            ) from e
        except requests.Timeout as e:
            raise LLMError(f"Ollama không trả lời sau {self.cfg.timeout_s}s") from e

        if resp.status_code != 200:
            detail = resp.text[:300]
            if resp.status_code == 404:
                detail += f" (chạy `ollama pull {self.model}` trước)"
            raise LLMError(f"Ollama trả về HTTP {resp.status_code}: {detail}")

        data = resp.json()
        self.last_meta = {
            "model": data.get("model", self.model),
            "latency_s": round(time.perf_counter() - start, 3),
            "prompt_tokens": data.get("prompt_eval_count"),
            "output_tokens": data.get("eval_count"),
            "done_reason": data.get("done_reason"),
            "options": payload["options"],
        }
        return data.get("response", "")


class FakeLLM:
    """Backend giả, tất định, dùng cho test agent/pipeline khi chưa có model.

    - responses: danh sách câu trả lời trả lần lượt (lặp lại câu cuối khi hết), hoặc
    - fn: hàm (prompt, params) -> str
    Mặc định: trả về "[fake] " + 80 ký tự đầu của prompt.
    Mọi lời gọi được lưu trong `calls` để test kiểm tra.
    """

    def __init__(
        self,
        responses: list[str] | None = None,
        fn: Callable[[str, dict[str, Any]], str] | None = None,
        model: str = "fake",
    ):
        self.model = model
        self._responses = list(responses or [])
        self._fn = fn
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.last_meta: dict[str, Any] = {}

    def generate(self, prompt: str, **params: Any) -> str:
        self.calls.append((prompt, params))
        self.last_meta = {"model": self.model, "latency_s": 0.0}
        if self._fn is not None:
            return self._fn(prompt, params)
        if self._responses:
            idx = min(len(self.calls) - 1, len(self._responses) - 1)
            return self._responses[idx]
        return "[fake] " + prompt[:80]


def get_llm(cfg: Config | None = None) -> LLM:
    """Tạo LLM theo config (backend: ollama | fake)."""
    cfg = cfg or load_config()
    if cfg.llm.backend == "ollama":
        return OllamaLLM(cfg.llm, seed=cfg.seed)
    if cfg.llm.backend == "fake":
        return FakeLLM(model="fake")
    raise ValueError(f"Backend không hỗ trợ: {cfg.llm.backend}")
