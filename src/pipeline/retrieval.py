"""Bước lấy ngữ cảnh của pipeline: Plan → các truy vấn → gộp kết quả → passages cho Writer.

Quy tắc (docs/design-decisions.md mục 8):
1. Truy vấn = câu hỏi gốc (nếu include_question) + các truy vấn con theo Plan.execution_order(),
   bỏ truy vấn trùng sau chuẩn hoá. depends_on chỉ dùng để sắp thứ tự: Planner đã được yêu cầu viết
   mỗi truy vấn con đọc riêng vẫn hiểu được, nên mỗi truy vấn được truy xuất độc lập.
2. Mỗi truy vấn lấy k = retriever.top_k ứng viên (một lần retrieve_batch).
3. Gộp xoay vòng theo hạng (hạng 1 của từng truy vấn theo thứ tự trên, rồi hạng 2, ...), khử trùng theo
   chunk id, dừng khi đủ k chunk TỔNG: ngữ cảnh có cùng kích thước dù bật hay tắt Planner.
4. Giữ thứ tự gộp (liên quan nhất trước), không xáo, rồi cắt theo agents.max_passage_tokens bằng chính
   fit_passages của M3. Danh sách này được đưa nguyên cho Writer, Critic và Editor.

Ngữ cảnh cho sẵn (given_context): giữ nguyên thứ tự bên gọi đưa vào (bên gọi tự xáo nếu cần), không
giới hạn số passage, chỉ cắt theo ngân sách token.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from agents.common import estimate_tokens, fit_passages, format_passages, normalize_for_match
from core.config import Config
from core.schemas import Passage, Plan, Query
from pipeline.result import ContextInfo, SearchQuery


@runtime_checkable
class RetrieverLike(Protocol):
    """Thứ pipeline cần ở Retriever của M2: top-k Passage cho từng truy vấn."""

    def retrieve_batch(self, queries: Sequence[str], k: int | None = None) -> list[list[Passage]]: ...


def build_queries(query: Query, plan: Plan | None, include_question: bool = True) -> list[SearchQuery]:
    """Danh sách truy vấn đem đi truy xuất, theo thứ tự ưu tiên khi gộp.

    plan = None (tắt Planner) → chỉ câu hỏi gốc. Không còn truy vấn nào (vd. include_question=False
    mà truy vấn con rỗng) → quay về câu hỏi gốc.
    """
    items: list[SearchQuery] = []
    if include_question or plan is None:
        items.append(SearchQuery(source="question", text=query.text.strip()))
    if plan is not None:
        items.extend(SearchQuery(source=sq.id, text=sq.text.strip()) for sq in plan.execution_order())
    out: list[SearchQuery] = []
    seen: set[str] = set()
    for item in items:
        key = normalize_for_match(item.text)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out or [SearchQuery(source="question", text=query.text.strip())]


def merge_round_robin(
    results: Sequence[Sequence[Passage]], limit: int
) -> tuple[list[tuple[Passage, int, int]], int]:
    """Gộp xoay vòng theo hạng, khử trùng theo Passage.id (chunk id).

    Trả về ([(passage, chỉ số truy vấn, hạng 1-based)], số ứng viên bị bỏ vì trùng). Chỉ đếm trùng
    trong phần đã duyệt trước khi đủ `limit`.
    """
    selected: list[tuple[Passage, int, int]] = []
    seen: set[str] = set()
    duplicates = 0
    depth = max((len(r) for r in results), default=0)
    for rank in range(depth):
        for qi, hits in enumerate(results):
            if rank >= len(hits):
                continue
            p = hits[rank]
            if p.id in seen:
                duplicates += 1
                continue
            seen.add(p.id)
            selected.append((p, qi, rank + 1))
            if len(selected) >= limit:
                return selected, duplicates
    return selected, duplicates


def _fit(passages: Sequence[Passage], cfg: Config) -> tuple[list[Passage], dict[str, list[str]], int]:
    shown, info = fit_passages(passages, cfg.agents.max_passage_tokens, cfg.agents.chars_per_token)
    tokens = estimate_tokens(format_passages(shown), cfg.agents.chars_per_token) if shown else 0
    return shown, info, tokens


def retrieve_context(
    retriever: RetrieverLike, query: Query, plan: Plan | None, cfg: Config
) -> tuple[list[Passage], ContextInfo]:
    """Truy xuất cho câu hỏi + các truy vấn con, gộp, cắt theo ngân sách. Lỗi của retriever được raise."""
    k = cfg.retriever.top_k
    queries = build_queries(query, plan, cfg.pipeline.include_question)
    start = time.perf_counter()
    results = retriever.retrieve_batch([q.text for q in queries], k)
    latency = time.perf_counter() - start
    if len(results) != len(queries):
        raise RuntimeError(f"retriever trả {len(results)} danh sách cho {len(queries)} truy vấn")
    selected, duplicates = merge_round_robin(results, k)
    shown, fit_info, tokens = _fit([p for p, _, _ in selected], cfg)
    hits = [
        {
            "chunk_id": p.id,
            "passage_id": p.metadata.get("passage_id", p.id),
            "score": None if p.score is None else round(float(p.score), 4),
            "query": queries[qi].source,
            "rank": rank,
            "source": p.source,
        }
        for p, qi, rank in selected
    ]
    info = ContextInfo(
        source="retriever", queries=queries, k=k, hits=hits,
        n_candidates=sum(len(r) for r in results), n_duplicates=duplicates,
        truncated=fit_info["truncated"], dropped=fit_info["dropped"],
        passage_tokens_est=tokens, latency_s=round(latency, 3),
    )
    return shown, info


def validate_given(passages: Sequence[Passage]) -> None:
    """Ngữ cảnh cho sẵn phải có ít nhất một passage, id không trùng (vì [k] được đổi thành id), text
    không rỗng. Sai là lỗi của bên gọi → ValueError. Muốn truy xuất thì truyền None, không truyền []."""
    if not passages:
        raise ValueError("passages cho sẵn rỗng; muốn truy xuất thì truyền passages=None")
    ids = [p.id for p in passages]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError(f"passage id bị trùng: {dup}")
    empty = [p.id for p in passages if not p.text.strip()]
    if empty:
        raise ValueError(f"passage rỗng: {empty}")


def given_context(passages: Sequence[Passage], cfg: Config) -> tuple[list[Passage], ContextInfo]:
    """Ngữ cảnh cho sẵn: giữ thứ tự, không giới hạn số passage, chỉ cắt theo ngân sách token."""
    validate_given(passages)
    shown, fit_info, tokens = _fit(list(passages), cfg)
    hits = [
        {"chunk_id": p.id, "passage_id": p.metadata.get("passage_id", p.id), "score": p.score,
         "query": None, "rank": i, "source": p.source}
        for i, p in enumerate(passages, start=1)
    ]
    info = ContextInfo(
        source="given", hits=hits, n_candidates=len(passages),
        truncated=fit_info["truncated"], dropped=fit_info["dropped"], passage_tokens_est=tokens,
    )
    return shown, info
