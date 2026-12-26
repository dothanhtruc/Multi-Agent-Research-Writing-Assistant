"""Writer: (Query, list[Passage]) → Draft (round 0).

- Chỉ trả lời dựa trên passages; passages được đánh số [1]..[n] theo thứ tự đầu vào và cắt
  cho vừa num_ctx (agents.max_passage_tokens, xem BaseAgent.fit_and_render).
- Trích dẫn [k]: số không hợp lệ bị bỏ khỏi text; Draft.passage_ids = id các passage được trích,
  theo thứ tự xuất hiện đầu tiên.
- Thiếu thông tin → đúng câu REFUSAL_TEXT (agents.common), passage_ids rỗng. Output bắt đầu bằng
  câu từ chối (kể cả có [k] thừa) được đưa về đúng câu đó; output rỗng cũng thành câu từ chối
  (meta.fallback = "empty_output").
- Prompt chọn bằng agents.writer.template (mặc định "writer", các bản khác ở docs mục 11.2).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from agents.base import BaseAgent
from agents.common import REFUSAL_TEXT, postprocess_answer
from agents.prompts import TemplateError
from core.schemas import Draft, Passage, Query

TEMPLATE_VARS = frozenset({"passages", "question", "refusal"})


class Writer(BaseAgent):
    name = "writer"

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        # Nạp ngay: tên template sai phải báo lỗi lúc khởi tạo, không phải ở từng câu của batch.
        name = self.cfg.agents.writer.template
        try:
            tpl = self.template(name)
        except FileNotFoundError as e:
            raise TemplateError(f"agents.writer.template={name!r}: không có file prompt này") from e
        if set(tpl.vars) != TEMPLATE_VARS:
            raise TemplateError(f"agents.writer.template={name!r}: cần đúng các biến {sorted(TEMPLATE_VARS)}, "
                                f"có {sorted(tpl.vars)}")
        self.tpl = tpl

    def run(self, query: Query, passages: Sequence[Passage]) -> Draft:
        tpl = self.tpl
        log_input = {"query": query, "passage_ids": [p.id for p in passages]}
        with self._logged(input=log_input, query_id=query.id) as step:
            meta = step.meta
            prompt, shown = self.fit_and_render(
                tpl, passages, meta, question=query.text.strip(), refusal=REFUSAL_TEXT
            )
            raw = self.generate(tpl, prompt, meta)
            answer = postprocess_answer(raw, shown)
            meta.update(answer.info)
            meta.setdefault("fallback", None)
            draft = Draft(query_id=query.id, text=answer.text, passage_ids=answer.passage_ids, round=0)
            step.output = draft
        return draft
