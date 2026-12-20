"""Critic: (Query, passages, Draft) → Critique.

Hai chế độ, chọn bằng code theo is_refusal(draft.text) (docs mục 7):

- answer (`critic.txt`): bản nháp là một câu trả lời. Code tách bản nháp thành các câu đánh số;
  model trả về cho TỪNG câu một đoạn trích tài liệu (evidence) và một kết luận (verdict), cộng tối
  đa 2 đoạn tài liệu bị bỏ sót (missing). Schema ép đúng số câu. Định nghĩa kết luận lấy thẳng từ
  ISSUE_TYPE_DESCRIPTIONS. Code dựng issue: span = câu của bản nháp (luôn có thật), mô tả và mức
  độ theo loại lỗi; contradiction và missing_info phải có evidence thật trong tài liệu.
  Bịa khi thiếu thông tin → unsupported_claim.
- refusal (`critic_refusal.txt`): bản nháp là câu từ chối. Chỉ hỏi model một việc: tài liệu có câu
  trả lời trực tiếp không, kèm trích nguyên văn. Code kiểm tra đoạn trích có thật trong passages;
  có thì issue over_refusal (high), không thì issues rỗng (từ chối đúng).

needs_revision do code tính: True khi có ít nhất một issue mức medium/high.

Khi output không parse được (JSON hỏng, thường do bị cắt ở max_tokens): trả Critique rỗng, tức
CHẤP NHẬN bản nháp (meta.fallback = "accept_draft", meta.parse_error, output thô). Lý do: không có
issue thật thì Editor chỉ có thể làm bản nháp tệ đi; M4 vẫn đếm/retry được nhờ meta.fallback.
Một mục sai trong JSON hợp lệ thì chỉ bỏ mục đó (meta.dropped).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from pydantic import ValidationError

from agents.base import BaseAgent
from agents.common import bigram_coverage, clean_quote, find_in_passages, is_refusal, split_sentences
from core.schemas import ISSUE_TYPE_DESCRIPTIONS, Critique, CritiqueIssue, Draft, Passage, Query

TEMPLATE_ANSWER = "critic"
TEMPLATE_REFUSAL = "critic_refusal"

# Kết luận cho từng câu của bản nháp. over_refusal thuộc chế độ refusal; missing_info là mục
# riêng (không gắn với câu nào); "other" không dùng vì không kiểm tra được.
VERDICT_TYPES = ["unsupported_claim", "contradiction", "irrelevant", "language"]
VERDICTS = ["supported", *VERDICT_TYPES]
SEVERITY_BY_TYPE = {
    "unsupported_claim": "high",
    "contradiction": "high",
    "missing_info": "medium",
    "irrelevant": "medium",
    "language": "low",
    "over_refusal": "high",
}
_SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}
MAX_SENTENCES = 12          # câu sau câu thứ 12 không được kiểm tra (meta.unchecked_sentences)
MAX_MISSING = 2
MISSING_INFO_COVERED = 0.6  # evidence đã có ≥ 60% bigram trong bản nháp → không phải "bỏ sót"
CONTRADICTION_SAME = 0.8    # câu gần như trùng evidence → không phải mâu thuẫn


def answer_schema(n_sentences: int) -> dict[str, Any]:
    """Schema chế độ answer: đúng n_sentences kết luận, evidence trước verdict (trích rồi mới kết luận)."""
    return {
        "type": "object",
        "properties": {
            "sentences": {
                "type": "array",
                "minItems": n_sentences,
                "maxItems": n_sentences,
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "evidence": {"type": "string"},
                        "verdict": {"type": "string", "enum": VERDICTS},
                    },
                    "required": ["id", "evidence", "verdict"],
                },
            },
            "missing": {
                "type": "array",
                "maxItems": MAX_MISSING,
                "items": {
                    "type": "object",
                    "properties": {"evidence": {"type": "string"}},
                    "required": ["evidence"],
                },
            },
        },
        "required": ["sentences", "missing"],
    }


REFUSAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "evidence": {"type": "string"},
        "passage": {"type": "integer"},
        "answer_found": {"type": "boolean"},
    },
    "required": ["evidence", "passage", "answer_found"],
}


def verdict_type_lines() -> str:
    return "\n".join(f"- {t}: {ISSUE_TYPE_DESCRIPTIONS[t]}" for t in VERDICT_TYPES)


def needs_revision(issues: Sequence[CritiqueIssue]) -> bool:
    return any(i.severity in ("medium", "high") for i in issues)


class Critic(BaseAgent):
    name = "critic"

    @property
    def max_issues(self) -> int:
        return self.cfg.agents.critic.max_issues

    def run(self, query: Query, passages: Sequence[Passage], draft: Draft) -> Critique:
        log_input = {"query": query, "passage_ids": [p.id for p in passages], "draft": draft}
        with self._logged(input=log_input, query_id=query.id) as step:
            meta = step.meta
            meta["mode"] = "refusal" if is_refusal(draft.text) else "answer"
            meta.update(parse_error=None, fallback=None)
            if meta["mode"] == "refusal":
                issues = self._check_refusal(query, passages, draft, meta)
            else:
                issues = self._check_answer(query, passages, draft, meta)
            critique = Critique(query_id=query.id, round=draft.round, issues=issues,
                                needs_revision=needs_revision(issues))
            meta["n_issues"] = len(critique.issues)
            meta["issue_types"] = [i.type for i in critique.issues]
            meta["needs_revision"] = critique.needs_revision
            step.output = critique
        return critique

    # ------------------------------------------------------------ bản nháp là câu trả lời

    def _check_answer(
        self, query: Query, passages: Sequence[Passage], draft: Draft, meta: dict[str, Any]
    ) -> list[CritiqueIssue]:
        sentences = [s for s in split_sentences(draft.text) if not is_refusal(s)]
        meta["unchecked_sentences"] = sentences[MAX_SENTENCES:]
        sentences = sentences[:MAX_SENTENCES]
        meta.update(n_sentences=len(sentences), dropped=[], unverified_support=0, verdicts=[])
        if not sentences:
            return []

        tpl = self.template(TEMPLATE_ANSWER)
        prompt, shown = self.fit_and_render(
            tpl, passages, meta, question=query.text.strip(),
            sentences="\n".join(f"({i}) {s}" for i, s in enumerate(sentences, start=1)),
            n_sentences=len(sentences), verdict_types=verdict_type_lines(),
            missing_info=ISSUE_TYPE_DESCRIPTIONS["missing_info"],
        )
        raw = self.generate(tpl, prompt, meta, format=answer_schema(len(sentences)))
        try:
            data = json.loads(raw)
            if not isinstance(data, dict) or not isinstance(data.get("sentences"), list):
                raise ValueError("thiếu danh sách 'sentences'")
            missing = data.get("missing") or []
            if not isinstance(missing, list):
                raise ValueError("'missing' không phải danh sách")
        except (ValueError, TypeError) as e:
            meta["parse_error"] = f"{type(e).__name__}: {e}".splitlines()[0]
            meta["fallback"] = "accept_draft"
            return []
        if len(data["sentences"]) != len(sentences):
            meta["sentence_count_mismatch"] = [len(data["sentences"]), len(sentences)]

        issues: list[CritiqueIssue] = []
        for i, (sentence, item) in enumerate(zip(sentences, data["sentences"]), start=1):
            issue, reason = self._sentence_issue(i, sentence, item, shown, meta)
            if issue is not None:
                issues.append(issue)
            elif reason:
                meta["dropped"].append({"sentence": i, "item": item, "reason": reason})
        for item in missing[:MAX_MISSING]:
            issue, reason = self._missing_issue(item, draft, shown)
            if issue is not None:
                issues.append(issue)
            else:
                meta["dropped"].append({"missing": item, "reason": reason})

        issues.sort(key=lambda x: _SEVERITY_ORDER[x.severity])  # sắp ổn định: lỗi nặng trước
        if len(issues) > self.max_issues:
            meta["dropped"].extend({"issue": x.model_dump(), "reason": "quá max_issues"}
                                   for x in issues[self.max_issues:])
            issues = issues[: self.max_issues]
        return issues

    def _sentence_issue(
        self, i: int, sentence: str, item: Any, shown: Sequence[Passage], meta: dict[str, Any]
    ) -> tuple[CritiqueIssue | None, str]:
        if not isinstance(item, dict) or item.get("verdict") not in VERDICTS:
            return None, "kết luận không hợp lệ"
        verdict = item["verdict"]
        evidence = str(item.get("evidence") or "").strip()
        k = find_in_passages(evidence, shown) if evidence else None
        meta["verdicts"].append({"sentence": i, "verdict": verdict, "evidence_passage": k})
        if verdict == "supported":
            if k is None:
                meta["unverified_support"] += 1  # chỉ thống kê, không thành lỗi
            return None, ""
        if verdict == "contradiction":
            if k is None:
                return None, "contradiction thiếu evidence có thật trong tài liệu"
            if bigram_coverage(sentence, evidence) >= CONTRADICTION_SAME:
                return None, "câu trùng với evidence, không mâu thuẫn"
            desc = f"Câu ({i}) mâu thuẫn với tài liệu [{k}]: «{clean_quote(evidence)}»"
        elif verdict == "unsupported_claim":
            desc = f"Câu ({i}) nêu thông tin không có trong tài liệu."
            if k is not None:
                desc += f" Tài liệu [{k}] chỉ nói: «{clean_quote(evidence)}»"
        elif verdict == "irrelevant":
            desc = f"Câu ({i}) không phục vụ câu hỏi."
        else:
            desc = f"Câu ({i}) có lỗi diễn đạt hoặc không viết bằng tiếng Việt."
        return CritiqueIssue(type=verdict, description=desc, severity=SEVERITY_BY_TYPE[verdict], span=sentence), ""

    @staticmethod
    def _missing_issue(item: Any, draft: Draft, shown: Sequence[Passage]) -> tuple[CritiqueIssue | None, str]:
        evidence = str(item.get("evidence") or "").strip() if isinstance(item, dict) else ""
        if not evidence:
            return None, "evidence rỗng"
        k = find_in_passages(evidence, shown)
        if k is None:
            return None, "evidence không có thật trong tài liệu"
        if bigram_coverage(evidence, draft.text) >= MISSING_INFO_COVERED:
            return None, "thông tin của evidence đã có trong bản nháp"
        return CritiqueIssue(
            type="missing_info",
            description=f"Bản nháp bỏ sót thông tin ở tài liệu [{k}]: «{clean_quote(evidence)}»",
            severity=SEVERITY_BY_TYPE["missing_info"],
        ), ""

    # ------------------------------------------------------------ bản nháp là câu từ chối

    def _check_refusal(
        self, query: Query, passages: Sequence[Passage], draft: Draft, meta: dict[str, Any]
    ) -> list[CritiqueIssue]:
        tpl = self.template(TEMPLATE_REFUSAL)
        prompt, shown = self.fit_and_render(
            tpl, passages, meta, question=query.text.strip(),
            over_refusal=ISSUE_TYPE_DESCRIPTIONS["over_refusal"],
        )
        raw = self.generate(tpl, prompt, meta, format=REFUSAL_SCHEMA)
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError(f"cần object JSON, nhận {type(data).__name__}")
            found = data.get("answer_found")
            evidence = data.get("evidence") or ""
            if not isinstance(found, bool) or not isinstance(evidence, str):
                raise ValueError("answer_found phải là bool, evidence phải là chuỗi")
        except (ValueError, TypeError) as e:
            meta["parse_error"] = f"{type(e).__name__}: {e}".splitlines()[0]
            meta["fallback"] = "accept_draft"
            return []

        verified_k = find_in_passages(evidence, shown) if found else None
        meta.update(answer_found=found, evidence=evidence, evidence_passage=data.get("passage"),
                    evidence_verified_passage=verified_k)
        if not found:
            return []
        if verified_k is None:
            meta["evidence_rejected"] = "đoạn trích không có trong tài liệu"
            return []
        try:
            return [CritiqueIssue(
                type="over_refusal",
                description=f"Tài liệu [{verified_k}] có thông tin trả lời câu hỏi: «{clean_quote(evidence)}»",
                severity=SEVERITY_BY_TYPE["over_refusal"],
                span=draft.text,
            )]
        except ValidationError as e:  # không xảy ra với dữ liệu hợp lệ; giữ để không chết pipeline
            meta["parse_error"] = str(e).splitlines()[0]
            return []
