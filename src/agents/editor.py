"""Editor: (Query, passages, Draft, Critique) → Draft (round + 1).

- critique.needs_revision = False → trả lại NGUYÊN bản nháp cũ (cùng object, cùng round),
  không gọi LLM; log ghi meta.skipped = True.
- Ngược lại: prompt gồm passages (cùng thứ tự với Writer/Critic), bản nháp và danh sách lỗi
  (loại, mức độ, mô tả, câu bị lỗi); model chỉ sửa các chỗ được nêu. Output được hậu xử lý như
  Writer: bỏ trích dẫn không hợp lệ, chuẩn hoá câu từ chối, passage_ids = passage được trích.
- Mọi câu của bản nháp đều bị Critic gắn unsupported_claim (bịa khi thiếu thông tin) → kết quả là
  câu từ chối, không gọi LLM (meta.rule = "all_sentences_unsupported"). Model 3B hay giữ nguyên câu
  bịa thay vì xoá hết bản nháp; trường hợp này có đáp án xác định nên giải bằng code.
- Output rỗng hoặc chỉ có trích dẫn → giữ text cũ với round + 1 (meta.fallback = "keep_draft").
- Bản mới mất hết trích dẫn trong khi bản cũ có → chỉ ghi cờ meta.lost_citations, không tự sửa.
"""

from __future__ import annotations

from collections.abc import Sequence

from agents.base import BaseAgent
from agents.common import REFUSAL_TEXT, is_refusal, normalize_for_match, postprocess_answer, split_sentences
from core.schemas import Critique, CritiqueIssue, Draft, Passage, Query

TEMPLATE = "editor"


def format_issues(issues: Sequence[CritiqueIssue]) -> str:
    lines = []
    for n, issue in enumerate(issues, start=1):
        lines.append(f"{n}. {issue.type} (mức {issue.severity}): {issue.description.strip()}")
        if issue.span:
            lines.append(f"   Câu bị lỗi: «{issue.span.strip()}»")
    return "\n".join(lines)


def all_sentences_unsupported(draft: Draft, critique: Critique) -> bool:
    """Mọi câu (không phải câu từ chối) của bản nháp đều là span của một issue unsupported_claim."""
    sentences = {normalize_for_match(s) for s in split_sentences(draft.text) if not is_refusal(s)}
    flagged = {normalize_for_match(i.span) for i in critique.issues if i.type == "unsupported_claim" and i.span}
    return bool(sentences) and sentences <= flagged


class Editor(BaseAgent):
    name = "editor"

    def run(self, query: Query, passages: Sequence[Passage], draft: Draft, critique: Critique) -> Draft:
        if not (query.id == draft.query_id == critique.query_id):
            raise ValueError(
                f"query_id không khớp: query={query.id}, draft={draft.query_id}, critique={critique.query_id}"
            )
        log_input = {"query": query, "passage_ids": [p.id for p in passages], "draft": draft, "critique": critique}
        with self._logged(input=log_input, query_id=query.id) as step:
            meta = step.meta
            if not critique.needs_revision:
                meta.update(skipped=True, reason="critique.needs_revision = False")
                step.output = draft
                return draft

            meta["skipped"] = False
            meta["issue_types"] = [i.type for i in critique.issues]
            if all_sentences_unsupported(draft, critique):
                meta.update(rule="all_sentences_unsupported", refused=True, changed=True, fallback=None,
                            lost_citations=False)
                new = Draft(query_id=query.id, text=REFUSAL_TEXT, passage_ids=[], round=draft.round + 1)
                step.output = new
                return new
            meta["rule"] = None
            tpl = self.template(TEMPLATE)
            prompt, shown = self.fit_and_render(
                tpl, passages, meta, question=query.text.strip(), draft=draft.text.strip(),
                issues=format_issues(critique.issues), refusal=REFUSAL_TEXT,
            )
            raw = self.generate(tpl, prompt, meta)
            answer = postprocess_answer(raw, shown)
            meta.update(answer.info)
            if answer.info.get("fallback"):  # output rỗng / chỉ có trích dẫn
                meta["fallback"] = "keep_draft"
                meta["refused"] = draft.text == REFUSAL_TEXT
                text, passage_ids = draft.text, list(draft.passage_ids)
            else:
                meta["fallback"] = None
                text, passage_ids = answer.text, answer.passage_ids
            meta["changed"] = text != draft.text
            meta["lost_citations"] = bool(draft.passage_ids) and not passage_ids and not answer.info.get("refused")
            new = Draft(query_id=query.id, text=text, passage_ids=passage_ids, round=draft.round + 1)
            step.output = new
        return new
