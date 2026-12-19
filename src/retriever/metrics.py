"""Metric truy xuất ở mức passage (docs/design-decisions.md mục 6).

Mỗi câu hỏi có: passage id của top-N chunk theo hạng (có thể lặp khi nhiều chunk cùng thuộc một
passage) và tập gold passage id.

- P_k          = các passage id khác nhau trong top-k CHUNK, giữ thứ tự xuất hiện đầu tiên
                 (đúng những gì Writer nhận; một passage có nhiều chunk chỉ tính một lần).
- hit@k        = 1 nếu P_k ∩ gold ≠ ∅.
- recall@k     = |P_k ∩ gold| / |gold|  (khác hit@k chỉ ở expert, nơi mỗi câu có nhiều gold).
- mrr@k        = 1 / hạng (tính theo chunk) của chunk đầu tiên thuộc gold; 0 nếu không có trong top-k.
- recall_max@k = min(k, |gold|) / |gold|: trần của recall@k, vì k chunk chứa tối đa k passage.

Câu hỏi không có gold (viQuAD không trả lời được) bị loại trước khi tính.
Tổng hợp: theo bộ con, "macro" = trung bình các bộ con (mỗi bộ trọng số như nhau),
"micro" = trung bình trên mọi câu hỏi.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from data import RAG_SUBSETS

KS: tuple[int, ...] = (1, 3, 5, 10)
MRR_K = 10


@dataclass(frozen=True)
class QueryResult:
    query_id: str
    subset: str
    gold: frozenset[str]
    ranked: tuple[str, ...]  # passage id của top-N chunk, theo hạng


def unique_in_order(ids: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def hit_at_k(ranked: Sequence[str], gold: Iterable[str], k: int) -> float:
    return float(bool(set(ranked[:k]) & set(gold)))


def recall_at_k(ranked: Sequence[str], gold: Iterable[str], k: int) -> float:
    gold = set(gold)
    if not gold:
        raise ValueError("recall không xác định khi gold rỗng")
    return len(set(ranked[:k]) & gold) / len(gold)


def mrr_at_k(ranked: Sequence[str], gold: Iterable[str], k: int = MRR_K) -> float:
    gold = set(gold)
    for rank, pid in enumerate(ranked[:k], start=1):
        if pid in gold:
            return 1.0 / rank
    return 0.0


def recall_max_at_k(n_gold: int, k: int) -> float:
    return min(k, n_gold) / n_gold


def query_metrics(res: QueryResult, ks: Sequence[int] = KS) -> dict[str, float]:
    m: dict[str, float] = {}
    for k in ks:
        m[f"hit@{k}"] = hit_at_k(res.ranked, res.gold, k)
    for k in ks:
        m[f"recall@{k}"] = recall_at_k(res.ranked, res.gold, k)
    m[f"mrr@{MRR_K}"] = mrr_at_k(res.ranked, res.gold, MRR_K)
    for k in ks:
        m[f"recall_max@{k}"] = recall_max_at_k(len(res.gold), k)
    return m


def _mean_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    return {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]}


def aggregate(results: Sequence[QueryResult], ks: Sequence[int] = KS) -> list[dict]:
    """Bảng metric: một dòng mỗi bộ con, rồi "macro" và "micro". Câu không có gold bị bỏ qua."""
    results = [r for r in results if r.gold]
    if not results:
        return []
    per_q = [(r.subset, query_metrics(r, ks)) for r in results]
    order = [s for s in RAG_SUBSETS if any(r.subset == s for r in results)]
    order += sorted({r.subset for r in results} - set(order))
    rows = []
    for s in order:
        ms = [m for sub, m in per_q if sub == s]
        rows.append({"group": s, "n": len(ms), **_mean_rows(ms)})
    subset_rows = [{k: v for k, v in r.items() if k not in ("group", "n")} for r in rows]
    rows.append({"group": "macro", "n": len(results), **_mean_rows(subset_rows)})
    rows.append({"group": "micro", "n": len(results), **_mean_rows([m for _, m in per_q])})
    return rows
