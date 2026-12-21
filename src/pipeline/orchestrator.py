"""Pipeline (M4): Planner → Retriever → Writer → Critic → Editor cho một câu hỏi.

    pipe = Pipeline(llm, retriever, logger, cfg)      # hoặc Pipeline.from_config(cfg, logger)
    res = pipe.run(query)                             # → PipelineResult (res.final: FinalAnswer)
    res = pipe.run(query, passages=[...])             # ngữ cảnh cho sẵn: bỏ qua Planner và Retriever

Luồng (docs/design-decisions.md mục 8):
1. Planner → Plan (tắt bằng pipeline.use_planner = false).
2. Truy xuất cho câu hỏi gốc + truy vấn con, gộp xoay vòng, tổng top_k chunk, cắt theo ngân sách
   (pipeline/retrieval.py). Writer, Critic và Editor nhận CÙNG danh sách passages đó.
3. Writer → bản nháp round 0.
   Cổng "trả lời được không" (pipeline.answerability_check, mặc định tắt): bản nháp là câu trả lời thì hỏi Critic
   chế độ refusal trên câu từ chối cố định; model nói rõ tài liệu không có câu trả lời → bản cuối là câu từ chối
   (stop_reason "unanswerable"), không chạy vòng sửa. Lỗi/không parse được → bỏ qua cổng.
4. Vòng Critic–Editor, tối đa pipeline.max_rounds vòng; dừng khi Critic không đòi sửa, Critic không
   parse được, Editor không đổi gì, Editor chuyển sang câu từ chối, bản mới lặp một bản cũ, hoặc hết vòng.
   Bản cuối là bản mới nhất; không chạy Critic sau lần sửa cuối.
5. FinalAnswer.refused = is_refusal(text); num_rounds = số lần Critic đã chạy.

Lỗi và thời hạn:
- LLMError ở một bước được thử lại pipeline.llm_retries lần, cách nhau retry_backoff_s giây. Lỗi parse không
  retry: Planner/Critic sinh với temperature 0 và seed cố định nên gọi lại cho đúng output cũ.
- Planner lỗi → Plan.fallback (câu hỏi gốc). Retriever lỗi → câu lỗi. Writer lỗi → câu lỗi (không giả làm câu
  từ chối). Critic/Editor lỗi → giữ bản nháp hiện tại, dừng vòng.
- deadline_s tính cho cả câu, kiểm tra trước mỗi bước tuỳ chọn (lần thử lại, Critic, Editor); quá hạn thì bỏ
  các bước đó. Retriever và lần gọi Writer đầu tiên luôn chạy để có câu trả lời. Một lời gọi LLM đang chạy
  không bị ngắt giữa chừng; nó đã có giới hạn llm.timeout_s của wrapper.

Mỗi câu ghi thêm hai loại bản ghi log ngoài log của agent: "retriever" (hoặc "context" với ngữ cảnh cho
sẵn) và "pipeline" (trace đầy đủ). Lỗi của một câu không làm run() raise: kết quả có status "error".
"""

from __future__ import annotations

import time
import traceback
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

from agents import REFUSAL_TEXT, Critic, Editor, Planner, Writer, is_refusal
from agents.base import BaseAgent
from core.config import Config, load_config
from core.llm import LLM, LLMError, get_llm
from core.logger import AgentLogger
from core.schemas import Critique, Draft, FinalAnswer, Passage, Plan, Query
from pipeline.result import (
    DEGRADING_WARNINGS,
    AnswerabilityCheck,
    ContextInfo,
    PipelineResult,
    StepRecord,
    config_fingerprint,
)
from pipeline.retrieval import RetrieverLike, given_context, retrieve_context, validate_given

T = TypeVar("T")

# Trường của agent.last_meta được chép vào StepRecord.info (phần còn lại nằm trong log của agent).
_STEP_INFO_KEYS = (
    "fallback", "parse_error", "n_sub_queries", "mode", "n_issues", "issue_types", "needs_revision",
    "refused", "cited", "no_citation", "invalid_citations", "mixed_refusal", "rule", "changed",
    "lost_citations", "skipped", "answer_found", "evidence_verified_passage",
)


def _same_text(a: str, b: str) -> bool:
    """So hai bản nháp sau chuẩn hoá nhẹ (NFC, gộp khoảng trắng). Không bỏ trích dẫn [k]: Editor chỉ
    thêm/sửa trích dẫn vẫn là một thay đổi."""
    def norm(t: str) -> str:
        return " ".join(unicodedata.normalize("NFC", t or "").split())
    return norm(a) == norm(b)


class StepFailed(Exception):
    """Một bước có LLM vẫn lỗi sau mọi lần thử."""

    def __init__(self, step: str, cause: BaseException | None):
        self.step, self.cause = step, cause
        super().__init__(f"{step}: {type(cause).__name__}: {cause}" if cause else f"{step}: hết thời hạn")


@dataclass
class _State:
    """Trạng thái của một lần run (một câu hỏi)."""

    query: Query
    start: float
    plan: Plan | None = None
    context: ContextInfo | None = None
    passages: list[Passage] = field(default_factory=list)
    drafts: list[Draft] = field(default_factory=list)
    critiques: list[Critique] = field(default_factory=list)
    answerability: AnswerabilityCheck | None = None
    steps: list[StepRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    final: Draft | None = None
    final_checked: bool = False
    stop_reason: str | None = None
    num_rounds: int = 0
    error: str | None = None
    traceback: str | None = None
    llm_calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0

    def warn(self, name: str) -> None:
        if name not in self.warnings:
            self.warnings.append(name)

    def fail(self, error: str, tb: str | None = None) -> None:
        self.error, self.traceback = error, tb
        self.final, self.stop_reason = None, "error"


class Pipeline:
    def __init__(
        self,
        llm: LLM,
        retriever: RetrieverLike | None = None,
        logger: AgentLogger | None = None,
        cfg: Config | None = None,
        *,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.cfg = cfg or load_config()
        self.llm = llm
        self.retriever = retriever
        self.logger = logger
        self.clock = clock
        self.sleep = sleep
        self.planner = Planner(llm, logger, self.cfg)
        self.writer = Writer(llm, logger, self.cfg)
        self.critic = Critic(llm, logger, self.cfg)
        self.editor = Editor(llm, logger, self.cfg)
        self.config_sha1 = config_fingerprint(self.cfg)

    @classmethod
    def from_config(
        cls, cfg: Config | None = None, logger: AgentLogger | None = None, *, with_retriever: bool = True
    ) -> "Pipeline":
        """LLM theo cfg.llm; Retriever của M2 nạp từ index đã dựng (~12 s, RAM ~3,5 GB). Chỉ dùng ngữ
        cảnh cho sẵn thì with_retriever=False để khỏi nạp."""
        cfg = cfg or load_config()
        retriever = None
        if with_retriever:
            from retriever import Retriever  # import nặng (torch), chỉ khi cần

            retriever = Retriever.from_config(cfg)
        return cls(get_llm(cfg), retriever, logger, cfg)

    @property
    def run_id(self) -> str | None:
        return self.logger.run_id if self.logger else None

    # ------------------------------------------------------------ một câu hỏi

    def run(self, query: Query, passages: Sequence[Passage] | None = None) -> PipelineResult:
        """Chạy pipeline cho một câu hỏi. passages != None: ngữ cảnh cho sẵn (bỏ Planner, Retriever).

        Ngữ cảnh cho sẵn sai (rỗng, id trùng, text rỗng) là lỗi của bên gọi → ValueError ngay. Mọi lỗi khác
        của câu này nằm trong kết quả (status "error"), không raise.
        """
        if passages is not None:
            validate_given(passages)
        st = _State(query=query, start=self.clock())
        try:
            self._run(st, passages)
        except Exception as e:  # lỗi bất ngờ: ghi lại, không làm chết cả batch
            st.fail(f"{type(e).__name__}: {e}", traceback.format_exc())
        return self._finish(st, given=passages is not None)

    def _run(self, st: _State, given: Sequence[Passage] | None) -> None:
        q = st.query
        if given is None:
            if self.cfg.pipeline.use_planner:
                try:
                    st.plan = self._step(st, "planner", None, self.planner, lambda: self.planner.run(q))
                    if self.planner.last_meta.get("fallback"):
                        st.warn("planner_fallback")
                except StepFailed:
                    st.plan = Plan.fallback(q)  # như khi Planner không parse được output
                    st.warn("planner_error")
            if not self._retrieve(st):
                return
        else:
            self._given(st, given)

        if not st.passages:  # không có tài liệu → từ chối, không gọi Writer
            st.final = Draft(query_id=q.id, text=REFUSAL_TEXT, round=0)
            st.stop_reason = "no_passages"
            st.warn("no_passages")
            return

        try:
            draft = self._step(st, "writer", 0, self.writer, lambda: self.writer.run(q, st.passages))
        except StepFailed as e:
            st.fail(str(e))  # không có bản nháp → không có câu trả lời (không giả làm câu từ chối)
            return
        st.drafts.append(draft)
        st.final = draft
        if self.cfg.pipeline.answerability_check and not is_refusal(draft.text):
            if self._deadline_passed(st) or self._answerability(st) == "refuse":
                return
        self._revise(st, draft)

    # ------------------------------------------------------------ ngữ cảnh

    def _retrieve(self, st: _State) -> bool:
        if self.retriever is None:
            raise RuntimeError("Pipeline không có retriever; chỉ chạy được với ngữ cảnh cho sẵn")
        t0 = self.clock()
        try:
            passages, info = retrieve_context(self.retriever, st.query, st.plan, self.cfg)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            st.steps.append(StepRecord(step="retriever", ok=False, latency_s=round(self.clock() - t0, 3), error=error))
            self._log_context(st, "retriever", ContextInfo(source="retriever"), error=error)
            st.fail(f"retriever: {error}", traceback.format_exc())
            return False
        st.steps.append(StepRecord(step="retriever", latency_s=round(self.clock() - t0, 3),
                                   info={"n_queries": len(info.queries), "n_passages": len(passages)}))
        st.passages, st.context = passages, info
        self._log_context(st, "retriever", info)
        return True

    def _given(self, st: _State, given: Sequence[Passage]) -> None:
        passages, info = given_context(given, self.cfg)
        st.steps.append(StepRecord(step="context", info={"n_given": len(given), "n_passages": len(passages)}))
        st.passages, st.context = passages, info
        self._log_context(st, "context", info)

    def _log_context(self, st: _State, agent: str, info: ContextInfo, error: str | None = None) -> None:
        if self.logger is None:
            return
        self.logger.log(
            agent,
            input={"queries": [q.model_dump() for q in info.queries], "k": info.k, "source": info.source},
            output=info.hits,
            query_id=st.query.id,
            meta={"n_candidates": info.n_candidates, "n_duplicates": info.n_duplicates,
                  "truncated": info.truncated, "dropped": info.dropped,
                  "passage_tokens_est": info.passage_tokens_est,
                  "passage_ids": [p.id for p in st.passages]},
            duration_s=info.latency_s,
            error=error,
        )

    # ------------------------------------------------------------ cổng "trả lời được không"

    def _answerability(self, st: _State) -> str:
        """Hỏi Critic chế độ refusal (critic_refusal.txt) trên câu từ chối cố định với cùng passages.

        Chỉ từ chối khi model nói rõ answer_found = false. answer_found = true mà đoạn trích không khớp nguyên
        văn vẫn cho qua: model 3B hay diễn đạt lại đoạn trích (lỗi 7.9.7), cổng không được chặn vì lý do đó.
        """
        q = st.query
        probe = Draft(query_id=q.id, text=REFUSAL_TEXT, round=0)
        try:
            self._step(st, "answerability", None, self.critic, lambda: self.critic.run(q, st.passages, probe))
        except StepFailed:
            st.answerability = AnswerabilityCheck(decision="unknown")
            st.warn("answerability_error")
            return "unknown"
        meta = self.critic.last_meta
        found = meta.get("answer_found")
        if meta.get("fallback") == "accept_draft":
            decision = "unknown"
            st.warn("answerability_unparsed")
        else:
            decision = "refuse" if found is False else "answer"
        st.answerability = AnswerabilityCheck(
            decision=decision, answer_found=found, evidence=meta.get("evidence") or "",
            evidence_passage=meta.get("evidence_verified_passage"),
        )
        if decision == "refuse":
            # Critic vừa chấp nhận đúng câu từ chối này (không có over_refusal) → bản cuối đã được kiểm.
            # Bản nháp Writer vẫn nằm trong drafts để phân tích.
            st.final = probe
            st.stop_reason, st.final_checked = "unanswerable", True
        return decision

    # ------------------------------------------------------------ vòng Critic–Editor

    def _revise(self, st: _State, draft: Draft) -> None:
        q, passages = st.query, st.passages
        max_rounds = self.cfg.pipeline.max_rounds
        if max_rounds == 0:
            st.stop_reason = "disabled"
            return
        for r in range(1, max_rounds + 1):
            if self._deadline_passed(st):
                return
            try:
                critique = self._step(st, "critic", r, self.critic, lambda: self.critic.run(q, passages, draft))
            except StepFailed:
                st.stop_reason = "critic_error"  # giữ bản nháp hiện tại
                st.warn("critic_error")
                return
            st.critiques.append(critique)
            st.num_rounds = r
            if self.critic.last_meta.get("fallback") == "accept_draft":
                st.stop_reason = "critic_unparsed"
                st.warn("critic_unparsed")
                return
            if not critique.needs_revision:
                st.stop_reason, st.final_checked = "accepted", True
                return

            if self._deadline_passed(st):
                return
            try:
                new = self._step(st, "editor", r, self.editor,
                                 lambda: self.editor.run(q, passages, draft, critique))
            except StepFailed:
                st.stop_reason = "editor_error"  # giữ bản trước khi sửa
                st.warn("editor_error")
                return
            if new is draft or _same_text(new.text, draft.text):
                st.stop_reason = "no_change"  # bản cũ giữ nguyên làm bản cuối
                return
            st.drafts.append(new)
            st.final = new
            if is_refusal(new.text) and not is_refusal(draft.text):
                st.stop_reason = "refused"  # trạng thái cuối: không cho đảo lại thành câu trả lời
                return
            if any(_same_text(new.text, d.text) for d in st.drafts[:-2]):
                st.stop_reason = "cycle"
                return
            draft = new
        st.stop_reason = "max_rounds"

    # ------------------------------------------------------------ gọi agent

    def _deadline_passed(self, st: _State) -> bool:
        """Quá hạn của cả câu → ghi stop_reason "deadline" (bước tuỳ chọn còn lại bị bỏ)."""
        if self.clock() - st.start < self.cfg.pipeline.deadline_s:
            return False
        st.stop_reason = "deadline"
        st.warn("deadline")
        return True

    def _step(self, st: _State, name: str, round_: int | None, agent: BaseAgent, fn: Callable[[], T]) -> T:
        """Chạy một bước có LLM, thử lại khi LLMError; ghi StepRecord cho mỗi lần thử và cộng token.

        Hết lượt thử (hoặc quá hạn trước lần thử lại) → StepFailed. Lỗi không phải LLMError (lỗi code)
        được raise ngay, không thử lại.
        """
        p = self.cfg.pipeline
        cause: BaseException | None = None
        for attempt in range(1, p.llm_retries + 2):
            if attempt > 1:
                if self.clock() - st.start >= p.deadline_s:
                    st.warn("deadline")
                    break
                self.sleep(p.retry_backoff_s)
            t0 = self.clock()
            try:
                out = fn()
            except Exception as e:
                st.steps.append(StepRecord(step=name, round=round_, attempt=attempt, ok=False,
                                           latency_s=round(self.clock() - t0, 3), error=f"{type(e).__name__}: {e}"))
                if not isinstance(e, LLMError):
                    raise
                cause = e
                continue
            self._record(st, name, round_, attempt, agent, round(self.clock() - t0, 3))
            if attempt > 1:
                st.warn("retried")
            return out
        raise StepFailed(name, cause)

    def _record(self, st: _State, name: str, round_: int | None, attempt: int, agent: BaseAgent,
                latency: float) -> None:
        meta = agent.last_meta
        info = {k: meta[k] for k in _STEP_INFO_KEYS if k in meta}
        llm_meta = meta.get("llm")
        if llm_meta is not None:
            st.llm_calls += 1
            st.prompt_tokens += llm_meta.get("prompt_tokens") or 0
            st.output_tokens += llm_meta.get("output_tokens") or 0
            info.update({k: llm_meta.get(k) for k in ("prompt_tokens", "output_tokens", "latency_s")})
        budget = meta.get("budget") or {}
        if budget.get("truncated") or budget.get("dropped"):
            st.warn(f"{name}_truncated_passages")  # agent phải cắt thêm: bản nháp/câu hỏi quá dài
        st.steps.append(StepRecord(step=name, round=round_, attempt=attempt, latency_s=latency, info=info))

    # ------------------------------------------------------------ kết quả

    def _finish(self, st: _State, given: bool) -> PipelineResult:
        final = None
        if st.final is not None:
            final = FinalAnswer(
                query_id=st.query.id, text=st.final.text, passage_ids=list(st.final.passage_ids),
                refused=is_refusal(st.final.text), num_rounds=st.num_rounds,
            )
        if final is None:
            status = "error"
        elif any(w in DEGRADING_WARNINGS for w in st.warnings):
            status = "degraded"
        else:
            status = "ok"
        res = PipelineResult(
            run_id=self.run_id, query=st.query, status=status, final=final, stop_reason=st.stop_reason,
            final_checked=st.final_checked, plan=st.plan, context=st.context, passages=st.passages,
            drafts=st.drafts, critiques=st.critiques, answerability=st.answerability, steps=st.steps, warnings=st.warnings, error=st.error,
            latency_s=round(self.clock() - st.start, 3), llm_calls=st.llm_calls,
            prompt_tokens=st.prompt_tokens, output_tokens=st.output_tokens, config_sha1=self.config_sha1,
        )
        if self.logger is not None:
            self.logger.log(
                "pipeline",
                input={"query": st.query, "context": "given" if given else "retriever"},
                output=final,
                query_id=st.query.id,
                meta={
                    "status": status, "stop_reason": st.stop_reason, "num_rounds": st.num_rounds,
                    "n_edits": res.n_edits, "final_checked": st.final_checked, "warnings": st.warnings,
                    "answerability": st.answerability.model_dump() if st.answerability else None,
                    "steps": [s.model_dump() for s in st.steps],
                    "sub_queries": [sq.text for sq in st.plan.sub_queries] if st.plan else None,
                    "passage_ids": [p.id for p in st.passages],
                    "llm_calls": st.llm_calls, "prompt_tokens": st.prompt_tokens,
                    "output_tokens": st.output_tokens, "config_sha1": self.config_sha1,
                    "traceback": st.traceback,
                },
                duration_s=res.latency_s,
                error=st.error,
            )
        return res
