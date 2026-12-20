"""Writer: (Query, list[Passage]) → Draft (round 0).

- Chỉ trả lời dựa trên passages; passages được đánh số [1]..[n] theo thứ tự đầu vào và cắt
  cho vừa num_ctx (agents.max_passage_tokens, xem BaseAgent.fit_and_render).
- Trích dẫn [k]: số không hợp lệ bị bỏ khỏi text; Draft.passage_ids = id các passage được trích,
  theo thứ tự xuất hiện đầu tiên.
- Thiếu thông tin → đúng câu REFUSAL_TEXT (agents.common), passage_ids rỗng. Output bắt đầu bằng
  câu từ chối (kể cả có [k] thừa) được đưa về đúng câu đó; output rỗng cũng thành câu từ chối
  (meta.fallback = "empty_output").
"""

from __future__ import annotations

from collections.abc import Sequence

from agents.base import BaseAgent
from agents.common import REFUSAL_TEXT, postprocess_answer
from core.schemas import Draft, Passage, Query

TEMPLATE = "writer"


class Writer(BaseAgent):
    name = "writer"

    def run(self, query: Query, passages: Sequence[Passage]) -> Draft:
        tpl = self.template(TEMPLATE)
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
