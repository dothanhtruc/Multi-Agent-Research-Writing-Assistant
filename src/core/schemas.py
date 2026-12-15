"""Schema dữ liệu dùng chung giữa các agent.

Luồng: Query → Plan → list[Passage] → Draft → Critique → FinalAnswer
Mọi object mang query_id để nối log của cùng một câu hỏi.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator


class Query(BaseModel):
    """Câu hỏi/yêu cầu đầu vào của người dùng."""

    id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------- Planner


class SubQuery(BaseModel):
    """Một truy vấn con. depends_on: id các truy vấn con phải xử lý trước (multi-hop)."""

    id: str
    text: str
    depends_on: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    """Output của Planner: câu hỏi được phân rã thành các truy vấn con.

    Không có trường suy luận dạng văn bản tự do: model nhỏ dễ bịa ở đó, tốn token
    và không agent nào phía sau dùng đến.

    Validate: id không trùng, depends_on chỉ trỏ tới id có trong plan, không tự phụ
    thuộc, không có vòng. Output của model đi qua `Plan.parse_or_fallback(...)`:
    sai thì quay về một truy vấn con duy nhất là câu hỏi gốc.
    """

    query_id: str
    sub_queries: list[SubQuery] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_graph(self) -> "Plan":
        ids = [sq.id for sq in self.sub_queries]
        if len(set(ids)) != len(ids):
            raise ValueError(f"id truy vấn con bị trùng: {ids}")
        known = set(ids)
        for sq in self.sub_queries:
            unknown = set(sq.depends_on) - known
            if unknown:
                raise ValueError(f"{sq.id} phụ thuộc id không tồn tại: {sorted(unknown)}")
            if sq.id in sq.depends_on:
                raise ValueError(f"{sq.id} tự phụ thuộc chính nó")
        self.execution_order()  # raise nếu có vòng
        return self

    def execution_order(self) -> list[SubQuery]:
        """Thứ tự chạy thoả depends_on (topological sort, giữ thứ tự gốc khi hoà)."""
        remaining = list(self.sub_queries)
        done: set[str] = set()
        order: list[SubQuery] = []
        while remaining:
            ready = [sq for sq in remaining if set(sq.depends_on) <= done]
            if not ready:
                raise ValueError(f"depends_on có vòng giữa: {[sq.id for sq in remaining]}")
            for sq in ready:
                order.append(sq)
                done.add(sq.id)
                remaining.remove(sq)
        return order

    @classmethod
    def fallback(cls, query: Query) -> "Plan":
        """Plan tối giản: một truy vấn con duy nhất là câu hỏi gốc."""
        return cls(query_id=query.id, sub_queries=[SubQuery(id="s1", text=query.text)])

    @classmethod
    def parse_or_fallback(cls, data: dict[str, Any] | str, query: Query) -> tuple["Plan", str | None]:
        """Parse output của model (dict hoặc chuỗi JSON) thành Plan.

        Trả về (plan, lỗi). lỗi = None nếu parse được; nếu không, plan là fallback
        và lỗi là mô tả ngắn để ghi log.
        """
        try:
            if isinstance(data, str):
                data = json.loads(data)
            if not isinstance(data, dict):
                raise ValueError(f"cần object JSON, nhận {type(data).__name__}")
            # query_id luôn lấy từ Query, không tin giá trị model sinh ra
            return cls.model_validate({**data, "query_id": query.id}), None
        except (ValidationError, ValueError) as e:
            return cls.fallback(query), f"{type(e).__name__}: {e}".splitlines()[0]


# ---------------------------------------------------------------- Retriever / Writer


class Passage(BaseModel):
    """Một đoạn tài liệu do Retriever trả về."""

    id: str
    text: str
    source: str  # vd. "Vietnamese_RAG/viQuAD"
    score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Draft(BaseModel):
    """Bản nháp do Writer (vòng 0) hoặc Editor (vòng >= 1) tạo ra."""

    query_id: str
    text: str
    passage_ids: list[str] = Field(default_factory=list)
    round: int = 0


# ---------------------------------------------------------------- Critic

IssueType = Literal[
    "unsupported_claim",
    "missing_info",
    "over_refusal",
    "contradiction",
    "irrelevant",
    "language",
    "other",
]

# Định nghĩa một dòng cho từng loại lỗi: nguồn duy nhất, dùng lại trong prompt của Critic.
ISSUE_TYPE_DESCRIPTIONS: dict[str, str] = {
    "unsupported_claim": "Bản nháp nêu thông tin mà passages KHÔNG có (kể cả bịa khi thiếu thông tin).",
    "missing_info": "Passages CÓ thông tin cần cho câu trả lời nhưng bản nháp bỏ sót.",
    "over_refusal": "Bản nháp từ chối trả lời dù passages đã đủ thông tin.",
    "contradiction": "Bản nháp mâu thuẫn với passages hoặc tự mâu thuẫn.",
    "irrelevant": "Bản nháp có nội dung lạc đề, không phục vụ câu hỏi.",
    "language": "Lỗi diễn đạt, ngữ pháp, hoặc không viết bằng tiếng Việt.",
    "other": "Lỗi khác không thuộc các loại trên.",
}


class CritiqueIssue(BaseModel):
    type: IssueType
    description: str
    severity: Literal["low", "medium", "high"] = "medium"
    span: str | None = None  # trích nguyên văn đoạn lỗi trong bản nháp, để Editor biết sửa chỗ nào


class Critique(BaseModel):
    """Output có cấu trúc của Critic cho một bản nháp.

    needs_revision là điều kiện dừng của vòng Critic–Editor (False → dừng).
    issues rỗng ⇒ needs_revision bị ép về False. Có issues nhưng needs_revision=False
    vẫn hợp lệ (vd. chỉ có lỗi nhẹ, Critic chấp nhận bản nháp).
    Câu hỏi không trả lời được và bản nháp đã từ chối đúng → issues rỗng.
    """

    query_id: str
    round: int = 0
    issues: list[CritiqueIssue] = Field(default_factory=list)
    needs_revision: bool

    @model_validator(mode="after")
    def _no_issues_no_revision(self) -> "Critique":
        if not self.issues:
            self.needs_revision = False
        return self


# ---------------------------------------------------------------- Editor / output


class FinalAnswer(BaseModel):
    """Câu trả lời cuối của pipeline."""

    query_id: str
    text: str
    passage_ids: list[str] = Field(default_factory=list)
    refused: bool = False  # True khi hệ thống từ chối vì thiếu thông tin
    num_rounds: int = 0    # số vòng Critic–Editor đã chạy
