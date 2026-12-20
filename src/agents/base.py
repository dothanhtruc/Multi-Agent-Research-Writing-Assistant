"""BaseAgent: phần chung của Planner/Writer/Critic/Editor.

- LLM, logger (tuỳ chọn) và config truyền qua constructor → test được bằng FakeLLM.
- Tham số sinh mặc định lấy từ cfg.agents.<tên agent>, cộng seed và num_ctx của config;
  `params` của constructor ghi đè.
- Mỗi lần run ghi đúng một bản ghi log (AgentLogger.step) với meta gồm: template (tên, phiên
  bản, sha1), prompt đã render, tham số sinh, meta của LLM (latency, số token), output thô,
  lỗi parse và fallback nếu có, cùng các trường riêng của từng agent. Cùng dict đó nằm ở
  `agent.last_meta` để M4 đọc.
- Lỗi gọi LLM (LLMError) không bị nuốt: log ghi lỗi rồi raise lại; retry/timeout là việc của M4.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, ClassVar

from agents.common import estimate_tokens, fit_passages, format_passages
from agents.prompts import PromptTemplate, RenderedPrompt, load_template
from core.config import Config, load_config
from core.llm import LLM
from core.logger import AgentLogger
from core.schemas import Passage

# Token dự phòng cho chat template của Qwen (<|im_start|>system ... <|im_start|>assistant) và sai số.
_CHAT_OVERHEAD_TOKENS = 64


class BaseAgent:
    name: ClassVar[str]

    def __init__(
        self,
        llm: LLM,
        logger: AgentLogger | None = None,
        cfg: Config | None = None,
        params: dict[str, Any] | None = None,
    ):
        self.llm = llm
        self.logger = logger
        self.cfg = cfg or load_config()
        agent_cfg = getattr(self.cfg.agents, self.name)
        self.params: dict[str, Any] = {
            "temperature": agent_cfg.temperature,
            "max_tokens": agent_cfg.max_tokens,
            "num_ctx": self.cfg.llm.generation.num_ctx,
            "seed": self.cfg.seed,
        }
        self.params.update(params or {})
        self.last_meta: dict[str, Any] = {}

    # ------------------------------------------------------------ log

    @contextmanager
    def _logged(self, input: Any, query_id: str | None) -> Iterator[Any]:
        """Bọc một lần run: meta là dict dùng chung cho log và self.last_meta."""
        meta: dict[str, Any] = {}
        self.last_meta = meta
        if self.logger is None:
            yield SimpleNamespace(output=None, meta=meta)
            return
        with self.logger.step(self.name, input=input, query_id=query_id) as step:
            step.meta = meta
            yield step

    # ------------------------------------------------------------ ngân sách token

    def estimate(self, text: str) -> int:
        return estimate_tokens(text, self.cfg.agents.chars_per_token)

    def prompt_tokens_est(self, prompt: RenderedPrompt) -> int:
        return self.estimate(prompt.system) + self.estimate(prompt.user) + _CHAT_OVERHEAD_TOKENS

    def fit_and_render(
        self, template: PromptTemplate, passages: Sequence[Passage], meta: dict[str, Any], **values: Any
    ) -> tuple[RenderedPrompt, list[Passage]]:
        """Cắt passages cho vừa num_ctx rồi render template (biến $passages).

        Ngân sách passages = min(agents.max_passage_tokens, num_ctx − max_tokens − phần còn lại
        của prompt). Trần chung bảo đảm Writer/Critic/Editor thấy cùng một tập passages; vế sau
        chỉ có tác dụng khi câu hỏi hoặc bản nháp dài bất thường.
        """
        skeleton = template.render(passages="", **values)
        available = self.params["num_ctx"] - self.params["max_tokens"] - self.prompt_tokens_est(skeleton)
        budget = max(0, min(self.cfg.agents.max_passage_tokens, available))
        shown, fit_info = fit_passages(passages, budget, self.cfg.agents.chars_per_token)
        rendered = template.render(passages=format_passages(shown), **values)
        est = self.prompt_tokens_est(rendered)
        meta["budget"] = {
            "passage_budget_est": budget,
            "prompt_tokens_est": est,
            "n_passages_in": len(passages),
            "n_passages_shown": len(shown),
            **{k: v for k, v in fit_info.items() if v},
            "over_budget": est + self.params["max_tokens"] > self.params["num_ctx"],
        }
        return rendered, shown

    # ------------------------------------------------------------ gọi LLM

    def generate(
        self, template: PromptTemplate, prompt: RenderedPrompt, meta: dict[str, Any], **extra: Any
    ) -> str:
        """Gọi LLM với system + user prompt; ghi template, prompt, tham số, meta LLM, output thô."""
        params = {**self.params, **extra}
        meta["template"] = template.info
        meta["prompt"] = {"system": prompt.system, "user": prompt.user}
        meta["params"] = {k: ("json_schema" if k == "format" and isinstance(v, dict) else v)
                          for k, v in params.items()}
        raw = self.llm.generate(prompt.user, system=prompt.system, **params)
        llm_meta = dict(getattr(self.llm, "last_meta", {}) or {})
        llm_meta.pop("options", None)  # trùng với meta["params"]
        meta["llm"] = llm_meta
        meta["raw_output"] = raw
        return raw

    @staticmethod
    def template(name: str) -> PromptTemplate:
        return load_template(name)
