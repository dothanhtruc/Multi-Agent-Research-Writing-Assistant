"""Planner: Query → Plan (phân rã câu hỏi thành 1..max_sub_queries truy vấn con).

- Output JSON bị ép theo schema qua tham số `format` của Ollama, rồi LUÔN đi qua
  Plan.parse_or_fallback: sai thì quay về một truy vấn con duy nhất là câu hỏi gốc.
- Ngoài validate của Plan (id trùng, depends_on lạ, vòng), Planner còn coi là lỗi: truy vấn
  con rỗng và số truy vấn vượt max_sub_queries (schema đã chặn với Ollama; FakeLLM thì không).
- Mỗi lần fallback ghi meta.parse_error + meta.fallback = True cùng output thô của model.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from agents.base import BaseAgent
from core.schemas import Plan, Query

TEMPLATE = "planner"


def plan_schema(max_sub_queries: int) -> dict[str, Any]:
    """JSON schema truyền vào `format` của Ollama (thứ tự khoá = thứ tự model sinh)."""
    return {
        "type": "object",
        "properties": {
            "sub_queries": {
                "type": "array",
                "minItems": 1,
                "maxItems": max_sub_queries,
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "text": {"type": "string"},
                        "depends_on": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["id", "text", "depends_on"],
                },
            }
        },
        "required": ["sub_queries"],
    }


class Planner(BaseAgent):
    name = "planner"

    @property
    def max_sub_queries(self) -> int:
        return self.cfg.agents.planner.max_sub_queries

    def run(self, query: Query) -> Plan:
        tpl = self.template(TEMPLATE)
        with self._logged(input=query, query_id=query.id) as step:
            meta = step.meta
            prompt = tpl.render(question=query.text.strip(), max_sub_queries=self.max_sub_queries)
            meta["budget"] = {"prompt_tokens_est": self.prompt_tokens_est(prompt)}
            raw = self.generate(tpl, prompt, meta, format=plan_schema(self.max_sub_queries))
            plan, error = Plan.parse_or_fallback(raw, query)  # lỗi → plan đã là fallback
            if error is None:
                error = self._extra_checks(plan)
                if error is not None:
                    plan = Plan.fallback(query)
            meta["parse_error"] = error
            if error is not None:
                meta["parse_error_detail"] = _error_detail(raw, query) or error
            meta["fallback"] = error is not None
            meta["n_sub_queries"] = len(plan.sub_queries)
            step.output = plan
        return plan

    def _extra_checks(self, plan: Plan) -> str | None:
        if len(plan.sub_queries) > self.max_sub_queries:
            return f"quá nhiều truy vấn con: {len(plan.sub_queries)} > {self.max_sub_queries}"
        for sq in plan.sub_queries:
            if not sq.text.strip():
                return f"truy vấn con {sq.id} rỗng"
            sq.text = sq.text.strip()
        return None


def _error_detail(raw: str, query: Query) -> str | None:
    """Lỗi đầy đủ (parse_or_fallback chỉ giữ dòng đầu, vd. "1 validation error for Plan")."""
    try:
        Plan.model_validate({**json.loads(raw), "query_id": query.id})
    except (ValidationError, ValueError, TypeError) as e:
        return " | ".join(line.strip() for line in str(e).splitlines() if line.strip())
    return None
