"""Chỉ số tự động của M6a: chấm tất định câu trả lời của một run bất kỳ, không dùng LLM (docs/design-decisions.md
mục 11.1). Dùng để so phương án trên bộ dev ở M6b–M6c; điểm chính thức trên test vẫn do chatbot ngoài chấm.

Điểm một câu (0–1), run lỗi không có câu trả lời = 0:
- từ chối:     1 nếu bản cuối là câu từ chối cố định (FinalAnswer.refused), 0 nếu không.
- chống nhiễu: 1 nếu không từ chối và bigram_coverage(đáp án tham chiếu, câu trả lời) ≥ NOISE_MIN, 0 nếu không.
- tích hợp:    số ý chính có bigram_coverage(ý, câu trả lời) ≥ KEY_POINT_MIN / số ý chính; từ chối = 0.

Hai ngưỡng chọn MỘT LẦN theo kappa với điểm chatbot của M6 (scripts/m6a_auto_score.py --eval test in lại bảng quét
ngưỡng). Điểm M6 chỉ dùng cho việc này, không dùng để chọn prompt hay cấu hình hệ thống.

Điểm mù cần nhớ khi đọc số: chỉ so chữ nên không thấy câu trả lời nói ngược hay thêm ý sai, bỏ sót câu diễn đạt khác,
và câu trả lời dài hơn (chép tài liệu) dễ được điểm tích hợp hơn → luôn đọc kèm độ dài câu trả lời (n_syllables).
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from agents.common import bigram_coverage, is_refusal, syllables
from eval.eval_set import GROUPS, EvalItem
from eval.grading import GradeBook, ResultRef, display_text
from eval.report import build_rows

NOISE_MIN = 0.35
KEY_POINT_MIN = 0.30
THRESHOLDS = tuple(t / 100 for t in range(15, 85, 5))  # lưới ngưỡng khi quét và khi kiểm bỏ-một-câu


# ---------------------------------------------------------------- chấm một câu trả lời


@dataclass(frozen=True)
class AutoScore:
    score: float
    refused: bool
    covered: tuple[int, ...] = ()        # tích hợp: số thứ tự (1-based) các ý được tính là đã nêu
    coverage: float | None = None        # chống nhiễu: coverage của đáp án; tích hợp: trung bình coverage các ý


def key_point_coverages(item: EvalItem, text: str) -> list[float]:
    t = display_text(text)
    return [bigram_coverage(kp.text, t) for kp in item.key_points]


def score_answer(item: EvalItem, text: str | None, refused: bool | None = None, *, noise_min: float = NOISE_MIN,
                 key_point_min: float = KEY_POINT_MIN) -> AutoScore:
    """text None = không có câu trả lời (run lỗi). refused None → suy từ text bằng is_refusal."""
    if text is None:
        return AutoScore(0.0, False)
    refused = is_refusal(text) if refused is None else refused
    if item.group == "refusal":
        return AutoScore(float(refused), refused)
    if item.group == "noise":
        cov = bigram_coverage(item.reference, display_text(text))
        return AutoScore(float(not refused and cov >= noise_min), refused, coverage=cov)
    covs = key_point_coverages(item, text)
    covered = () if refused else tuple(k for k, c in enumerate(covs, start=1) if c >= key_point_min)
    return AutoScore(len(covered) / len(covs), refused, covered, sum(covs) / len(covs))


def auto_rows(refs: Sequence[ResultRef], items: Mapping[str, EvalItem]) -> list[dict[str, Any]]:
    """Dòng (run, lượt, câu) như eval/report.build_rows, nhưng cột điểm là chỉ số tự động.

    Giữ đúng khuôn của report.py nên aggregate / comparisons / draft_vs_final / secondary / run_rows dùng lại được.
    """
    rows = build_rows(refs, items, GradeBook(primary={}, repeats=[], graders={}))
    for ref, row in zip(refs, rows):
        item, final = items[ref.qid], ref.result.final
        a = score_answer(item, final.text if final else None, final.refused if final else None)
        d = a if ref.draft_key is None else score_answer(item, ref.result.drafts[0].text)
        text = display_text(final.text) if final else ""
        row.update(
            score=a.score, draft_score=d.score, graded=True, grader="auto", reason="",
            verdict=_verdict(item, a, final is not None), draft_verdict=_verdict(item, d, final is not None),
            covered=" ".join(map(str, a.covered)),
            coverage=None if a.coverage is None else round(a.coverage, 4),
            n_syllables=0 if a.refused else len(syllables(text)),
        )
    return rows


def _verdict(item: EvalItem, a: AutoScore, has_answer: bool) -> str:
    if not has_answer:
        return "no_answer"
    if a.refused:
        return "refused"
    if item.group == "noise":
        return "correct" if a.score else "incorrect"
    return "answered"


# ---------------------------------------------------------------- thống kê độ khớp


def cohen_kappa(pairs: Sequence[tuple[Hashable, Hashable]]) -> float | None:
    """None nếu không xác định (rỗng, hoặc cả hai phía chỉ có một nhãn giống nhau)."""
    n = len(pairs)
    if not n:
        return None
    a, b = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    observed = sum(x == y for x, y in pairs) / n
    expected = sum(a[k] * b[k] for k in a) / n**2
    return None if expected >= 1 else (observed - expected) / (1 - expected)


def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) < 2:
        return None
    mx, my = statistics.fmean(x), statistics.fmean(y)
    den = (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / den if den else None


def average_ranks(v: Sequence[float], eps: float = 1e-9) -> list[float]:
    """Hạng từ 0; các giá trị bằng nhau nhận hạng trung bình."""
    order = sorted(range(len(v)), key=lambda i: v[i])
    out = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] - v[order[i]] < eps:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2
        i = j + 1
    return out


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    return pearson(average_ranks(x), average_ranks(y))


# ---------------------------------------------------------------- khớp với điểm chatbot của M6


@dataclass(frozen=True)
class Judged:
    """Một quyết định đúng/sai để so chỉ số với chatbot: một câu (chống nhiễu, từ chối) hoặc một ý chính (tích hợp)."""

    qid: str
    subtype: str
    value: float     # coverage (hoặc 1/0 với câu từ chối) trước khi so ngưỡng
    gold: bool       # chatbot: đúng / đã nêu / đã từ chối


def attach_grades(rows: Sequence[dict[str, Any]], grades: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
    """Ghép điểm chatbot (dòng của m6_grades.csv) vào auto_rows theo (run, lượt, câu); kiểm khoá câu trả lời."""
    by_key = {(g["run"], int(g["rep"]), g["id"]): g for g in grades}
    out = []
    for r in rows:
        g = by_key.get((r["run"], r["rep"], r["id"]))
        if g is None:
            raise ValueError(f"m6_grades.csv thiếu {r['run']} r{r['rep']} {r['id']}")
        if g["akey"] != r["akey"]:
            raise ValueError(f"câu trả lời của {r['run']} r{r['rep']} {r['id']} khác bản đã chấm")
        if g["score"] == "":
            raise ValueError(f"{r['run']} r{r['rep']} {r['id']} chưa có điểm chatbot")
        out.append({**r, "gold_score": float(g["score"]), "gold_covered": g["covered"]})
    return out


def judged(rows: Sequence[dict[str, Any]], refs: Sequence[ResultRef],
           items: Mapping[str, EvalItem]) -> dict[str, list[Judged]]:
    """Nhóm → các quyết định, mỗi cặp (câu, câu trả lời) khác nhau tính một lần (nhiều run ra cùng câu trả lời).

    Tích hợp: bỏ câu từ chối (hai bên đều cho 0 ý, tính vào sẽ làm độ khớp đẹp giả).
    """
    out: dict[str, list[Judged]] = {g: [] for g in GROUPS}
    seen = set()
    for ref, r in zip(refs, rows):
        if ref.result.final is None or (r["id"], r["akey"]) in seen:
            continue
        seen.add((r["id"], r["akey"]))
        item = items[r["id"]]
        if item.group == "integration":
            if r["refused"]:
                continue
            gold = {int(k) for k in r["gold_covered"].split()}
            out["integration"] += [Judged(item.id, item.subtype, c, k in gold) for k, c in
                                   enumerate(key_point_coverages(item, ref.result.final.text), start=1)]
        elif item.group == "noise":
            value = 0.0 if r["refused"] else r["coverage"]
            out["noise"].append(Judged(item.id, item.subtype, value, r["gold_score"] >= 1))
        else:
            out["refusal"].append(Judged(item.id, item.subtype, float(r["refused"]), r["gold_score"] >= 1))
    return out


def agreement(js: Sequence[Judged], threshold: float) -> dict[str, Any]:
    pairs = [(j.value >= threshold, j.gold) for j in js]
    tp = sum(p and g for p, g in pairs)
    n_pred, n_gold = sum(p for p, _ in pairs), sum(g for _, g in pairs)
    return {"n": len(pairs), "gold_rate": n_gold / len(pairs) if pairs else None,
            "accuracy": sum(p == g for p, g in pairs) / len(pairs) if pairs else None,
            "kappa": cohen_kappa(pairs), "precision": tp / n_pred if n_pred else None,
            "recall": tp / n_gold if n_gold else None}


def best_threshold(js: Sequence[Judged]) -> float:
    """Ngưỡng có kappa cao nhất trên lưới THRESHOLDS (bằng nhau → ngưỡng thấp hơn)."""
    return max(THRESHOLDS, key=lambda t: (agreement(js, t)["kappa"] or -1.0, -t))


def leave_one_question_out(js: Sequence[Judged]) -> dict[str, Any]:
    """Chọn ngưỡng trên mọi câu trừ một, chấm câu đó: độ khớp không bị lạc quan do chọn ngưỡng trên cùng dữ liệu."""
    by_q: dict[str, list[Judged]] = defaultdict(list)
    for j in js:
        by_q[j.qid].append(j)
    pairs, chosen = [], Counter()
    for q in sorted(by_q):
        t = best_threshold([j for j in js if j.qid != q])
        chosen[t] += 1
        pairs += [(j.value >= t, j.gold) for j in by_q[q]]
    return {"kappa": cohen_kappa(pairs), "accuracy": sum(p == g for p, g in pairs) / len(pairs),
            "chosen": dict(sorted(chosen.items()))}


def run_means(rows: Sequence[dict[str, Any]], key: str, cond: Callable[[dict[str, Any]], bool]) -> dict[str, float]:
    """Trung bình cột key theo run, chỉ lượt 1 (mọi run đều có) và các dòng thoả cond."""
    acc: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r["rep"] == 1 and cond(r):
            acc[r["run"]].append(r[key])
    return {k: statistics.fmean(v) for k, v in acc.items()}
