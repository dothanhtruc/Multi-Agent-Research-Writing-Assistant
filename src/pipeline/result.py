"""Kiểu kết quả của pipeline: FinalAnswer của core + trace chỉ pipeline cần.

Không đổi schema core (mục 7.1): trạng thái, lỗi, latency từng bước, lý do dừng vòng lặp... nằm ở
PipelineResult, FinalAnswer được bọc bên trong.

status:
- ok       có câu trả lời, mọi bước chạy bình thường;
- degraded có câu trả lời nhưng có bước phải fallback hoặc bị lỗi (xem DEGRADING_WARNINGS);
- error    không có câu trả lời (Retriever hoặc Writer lỗi, hoặc lỗi bất ngờ); final = None.

stop_reason (vì sao pipeline dừng, xem docs/design-decisions.md mục 8):
- disabled        max_rounds = 0, không chạy Critic
- accepted        Critic không đòi sửa (needs_revision = False)
- critic_unparsed Critic không parse được output (fallback accept_draft)
- no_change       Editor trả về text giống bản cũ
- refused         Editor đổi câu trả lời thành câu từ chối (trạng thái cuối, chống dao động)
- cycle           bản mới trùng một bản nháp trước đó
- max_rounds      hết số vòng
- unanswerable    cổng "trả lời được không" (pipeline.answerability_check): Critic chế độ refusal nói tài liệu
                  không có câu trả lời → câu từ chối thay cho câu trả lời của Writer (mục 8.12)
- critic_error / editor_error  LLMError sau khi đã retry
- deadline        quá hạn của cả câu
- no_passages     không có passage nào → câu từ chối, không gọi Writer
- error           không có câu trả lời
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from agents.prompts import load_template
from core.config import DEFAULT_WRITER_TEMPLATE, Config
from core.schemas import Critique, Draft, FinalAnswer, Passage, Plan, Query

Status = Literal["ok", "degraded", "error"]
StopReason = Literal[
    "disabled", "accepted", "critic_unparsed", "no_change", "refused", "cycle", "max_rounds", "unanswerable",
    "critic_error", "editor_error", "deadline", "no_passages", "error",
]
StepName = Literal["planner", "retriever", "context", "writer", "answerability", "critic", "editor"]

# Cảnh báo làm câu thành "degraded". Các cảnh báo khác (vd. agent tự cắt passages, đã retry
# thành công) chỉ để thống kê.
DEGRADING_WARNINGS = frozenset({
    "planner_error", "planner_fallback", "critic_unparsed", "critic_error", "editor_error",
    "answerability_unparsed", "answerability_error", "deadline", "no_passages",
})


class StepRecord(BaseModel):
    """Một lần chạy một bước (mỗi lần thử lại là một bản ghi riêng)."""

    step: StepName
    round: int | None = None  # vòng Critic–Editor (1..max_rounds); Writer là 0
    attempt: int = 1
    ok: bool = True
    latency_s: float = 0.0
    error: str | None = None
    info: dict[str, Any] = Field(default_factory=dict)


class SearchQuery(BaseModel):
    """Một truy vấn thật sự đem đi truy xuất. source = "question" hoặc id truy vấn con (s1, s2...)."""

    source: str
    text: str


class ContextInfo(BaseModel):
    """Ngữ cảnh đưa cho Writer/Critic/Editor đến từ đâu và được chọn thế nào."""

    source: Literal["retriever", "given"]
    queries: list[SearchQuery] = Field(default_factory=list)
    k: int | None = None                 # số ứng viên mỗi truy vấn = trần tổng số chunk
    hits: list[dict[str, Any]] = Field(default_factory=list)  # passage đã chọn: chunk_id, passage_id, score, query, rank
    n_candidates: int = 0                # tổng số ứng viên trả về từ mọi truy vấn
    n_duplicates: int = 0                # ứng viên bị bỏ vì trùng chunk id
    truncated: list[str] = Field(default_factory=list)  # bị cắt để vừa ngân sách token
    dropped: list[str] = Field(default_factory=list)    # bị bỏ vì hết ngân sách
    passage_tokens_est: int = 0
    latency_s: float = 0.0


class AnswerabilityCheck(BaseModel):
    """Kết quả cổng "trả lời được không" (chỉ chạy khi bật và bản nháp Writer là câu trả lời).

    decision: refuse = model nói rõ tài liệu không có câu trả lời (answer_found = false) → bản cuối là câu từ
    chối; answer = model nói có (kể cả khi đoạn trích không khớp nguyên văn) → chạy tiếp vòng Critic–Editor;
    unknown = lỗi LLM hoặc không parse được → giữ bản nháp, chạy tiếp như khi tắt cổng.
    """

    decision: Literal["answer", "refuse", "unknown"]
    answer_found: bool | None = None
    evidence: str = ""
    evidence_passage: int | None = None  # đoạn trích có thật ở tài liệu [k]; None: không tìm thấy nguyên văn


class PipelineResult(BaseModel):
    run_id: str | None = None
    query: Query
    status: Status
    final: FinalAnswer | None = None
    stop_reason: StopReason | None = None
    final_checked: bool = False          # bản cuối đã được Critic chấp nhận
    plan: Plan | None = None
    context: ContextInfo | None = None
    passages: list[Passage] = Field(default_factory=list)  # đúng danh sách Writer/Critic/Editor đã thấy
    drafts: list[Draft] = Field(default_factory=list)
    critiques: list[Critique] = Field(default_factory=list)
    answerability: AnswerabilityCheck | None = None  # None: cổng tắt hoặc không chạy (Writer đã từ chối)
    steps: list[StepRecord] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    latency_s: float = 0.0
    llm_calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    config_sha1: str | None = None

    @property
    def n_edits(self) -> int:
        """Số bản nháp Editor tạo ra và được giữ lại (không tính bản giữ nguyên)."""
        return max(0, len(self.drafts) - 1)


def config_fingerprint(cfg: Config) -> str:
    """sha1 của config (bỏ paths vì khác nhau giữa các máy) để biết hai lần chạy có cùng cấu hình.

    agents.writer.template thêm ở M6b: bằng mặc định thì bỏ khỏi hash (run M4–M6a giữ nguyên mã, chạy tiếp được);
    khác mặc định thì hash cả sha1 nội dung prompt, nên sửa file prompt giữa chừng không trộn được vào run cũ.
    """
    data = cfg.model_dump(mode="json", exclude={"paths"})
    writer = data["agents"]["writer"]
    template = writer.pop("template")
    if template != DEFAULT_WRITER_TEMPLATE:
        writer["template"] = {"name": template, "sha1": load_template(template).sha1}
    return hashlib.sha1(json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
