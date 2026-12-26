"""Giai đoạn 2 của M6, phần tổng hợp: ghép kết quả run với điểm đã nhập, ra bảng cho báo cáo. Không gọi LLM.

Đầu ra (docs/results/ với bộ test):
    m6_grades.csv    mỗi dòng = (cấu hình, lượt, câu): điểm bản cuối + bản nháp Writer, số phụ tất định, chi phí
    m6_runs.csv      mỗi dòng = (cấu hình, lượt): số câu theo status, latency, lời gọi LLM, token, stop_reason
    m6_results.csv   mỗi dòng = (cấu hình, phạm vi = nhóm/loại con/tất cả): điểm từng lượt, trung bình, chênh lệch
    m6_comparisons.csv  mỗi dòng = (cặp so sánh, phạm vi): A, B, A − B, CI 95%, thắng/thua, bản nháp Writer giống nhau
    m6_summary.md    các bảng trên + so sánh ghép cặp (bootstrap) + nháp→cuối + lỗi theo bước + người chấm
                     + độ nhạy khi bỏ các câu bị gắn cờ sau khi có kết quả (eval/review.py FLAGGED_POST_HOC)

Quy ước:
- Điểm một câu: bản cuối (score của eval/grading.py); run lỗi không có câu trả lời = 0 (no_answer).
- Điểm nhóm của một lượt = trung bình các câu của nhóm có trong chế độ của run (retrieved: nhóm từ chối chỉ có 17 câu
  đối kháng; closedbook: không có nhóm từ chối). "tất cả" = trung bình mọi câu của run (không trọng số theo nhóm).
- Nhiều lượt: báo trung bình các lượt và chênh lệch lớn nhất − nhỏ nhất; % đổi nhãn = tỉ lệ câu có verdict (hoặc tập
  ý đã nêu) khác nhau giữa các lượt.
- So sánh ghép cặp: trên các câu có điểm ở cả hai cấu hình, điểm mỗi câu = trung bình các lượt; bootstrap 10.000 lần
  trên câu (random.Random(seed)), khoảng tin cậy 95% của chênh lệch trung bình. Kèm số câu có bản nháp Writer trùng
  từng chữ ở hai cấu hình và chênh lệch điểm nháp, để tách phần chênh lệch đã có từ Writer khỏi tác dụng của
  Critic–Editor (Writer có thể ra bản nháp khác nhau giữa hai cấu hình dù cùng prompt và ngữ cảnh: runtime).
"""

from __future__ import annotations

import csv
import json
import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.common import bigram_coverage, syllables
from eval.eval_set import GROUP_LABELS, GROUPS, SUBTYPES, EvalItem, contains_answer
from eval.grading import NO_ANSWER, GradeBook, ResultRef, display_text, lookup_grade
from eval.layout import EvalLayout
from eval.matrix import COMPARISONS, MODEL_LABELS, RUN_BY_NAME

N_BOOT = 10_000
HIDDEN_LEAK_MIN = 0.5   # bigram coverage của đáp án thật trong câu trả lời → coi như "nêu trúng đáp án thật"


# ---------------------------------------------------------------- một dòng = (run, lượt, câu)


def syllable_f1(pred: str, ref: str) -> float:
    p, r = Counter(syllables(pred)), Counter(syllables(ref))
    common = sum((p & r).values())
    if not common:
        return 0.0
    prec, rec = common / sum(p.values()), common / sum(r.values())
    return 2 * prec * rec / (prec + rec)


def _rank(ids: Sequence[str], targets: Iterable[str]) -> int | None:
    t = set(targets)
    return next((k for k, i in enumerate(ids, start=1) if i in t), None)


def build_rows(refs: Sequence[ResultRef], items: Mapping[str, EvalItem], book: GradeBook) -> list[dict[str, Any]]:
    rows = []
    for ref in refs:
        item = items[ref.qid]
        spec = RUN_BY_NAME[ref.run]
        res = ref.result
        final = res.final
        if final is None:
            verdict, score, grader, graded = NO_ANSWER, 0.0, "rule", True
            covered: list[int] = []
            reason = res.error or ""
        else:
            g = lookup_grade(book, ref.final_key or "", ref.qid, final.text, item)
            graded = g is not None
            verdict, score = (g.verdict, g.score) if g else (None, None)
            grader, covered, reason = (g.grader, g.covered, g.reason) if g else ("", [], "")
        if ref.draft_key is None:  # nháp trùng bản cuối (hoặc không có câu trả lời)
            d_verdict, d_score = verdict, score
        else:
            dg = lookup_grade(book, ref.draft_key, ref.qid, res.drafts[0].text, item)
            d_verdict, d_score = (dg.verdict, dg.score) if dg else (None, None)

        pid_of = {p.id: str(p.metadata.get("passage_id", p.id)) for p in res.passages}
        ctx = [pid_of[p.id] for p in res.passages]
        cited = [pid_of.get(c, c) for c in (final.passage_ids if final else [])]
        text = display_text(final.text) if final else ""
        refused = bool(final and final.refused)
        row: dict[str, Any] = {
            "run": ref.run, "rep": ref.rep, "priority": spec.priority, "model": spec.model, "mode": spec.mode,
            "id": ref.qid, "group": item.group, "subtype": item.subtype,
            "status": res.status, "stop_reason": res.stop_reason, "final_checked": res.final_checked,
            "num_rounds": final.num_rounds if final else None, "refused": refused,
            "verdict": verdict, "score": score, "graded": graded, "covered": " ".join(map(str, covered)),
            "grader": grader, "reason": reason,
            "draft_differs": ref.draft_key is not None, "draft_verdict": d_verdict, "draft_score": d_score,
            "n_passages": len(ctx), "n_cited": len(cited),
            "gold_in_context": None, "gold_rank": None, "cites_gold": None, "kp_in_context": None, "kp_cited": None,
            "f1_ref": None, "trap_used": None, "hidden_leak": None,
            "latency_s": res.latency_s, "llm_calls": res.llm_calls, "prompt_tokens": res.prompt_tokens,
            "output_tokens": res.output_tokens, "akey": ref.final_key or "",
            "dkey": ref.draft_key or ref.final_key or "",  # khoá bản nháp Writer (trùng akey khi nháp = bản cuối)
        }
        if item.group == "noise" and spec.mode != "closedbook":
            row["gold_rank"] = _rank(ctx, item.gold_ids)
            row["gold_in_context"] = row["gold_rank"] is not None
            row["cites_gold"] = bool(set(cited) & set(item.gold_ids))
        if item.group == "noise" and final is not None:
            row["f1_ref"] = round(syllable_f1(text, item.reference), 4)
        if item.group == "integration" and spec.mode != "closedbook":
            kp = {k.id for k in item.key_points}
            row["kp_in_context"] = round(len(kp & set(ctx)) / len(kp), 4)
            row["kp_cited"] = round(len(kp & set(cited)) / len(kp), 4)
        if item.subtype == "refusal_adversarial" and final is not None:
            row["trap_used"] = (not refused) and contains_answer(item.plausible_answer, final.text)
        if item.subtype == "refusal_missing" and final is not None:
            row["hidden_leak"] = (not refused) and bigram_coverage(item.hidden_answer, final.text) >= HIDDEN_LEAK_MIN
        rows.append(row)
    return rows


# ---------------------------------------------------------------- tổng hợp


def _mean(xs: Iterable[float | None]) -> float | None:
    v = [x for x in xs if x is not None]
    return sum(v) / len(v) if v else None


def _scopes(item_group: str, subtype: str) -> list[str]:
    return ["all", item_group, subtype]


@dataclass
class Cell:
    n: int                       # số câu trong phạm vi
    n_graded: int
    by_rep: dict[int, float | None]
    flip: float | None           # % câu đổi nhãn giữa các lượt

    @property
    def mean(self) -> float | None:
        return _mean(self.by_rep.values())

    @property
    def spread(self) -> float | None:
        v = [x for x in self.by_rep.values() if x is not None]
        return max(v) - min(v) if len(v) > 1 else None


def aggregate(rows: Sequence[dict[str, Any]]) -> dict[tuple[str, str], Cell]:
    """(run, phạm vi) → Cell. Phạm vi: all, nhóm, loại con."""
    by: dict[tuple[str, str], dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for scope in _scopes(r["group"], r["subtype"]):
            by[(r["run"], scope)][r["rep"]].append(r)
    out = {}
    for key, reps in by.items():
        by_rep = {}
        for rep, rs in reps.items():
            by_rep[rep] = _mean(x["score"] for x in rs) if all(x["graded"] for x in rs) else None
        ids = {x["id"] for rs in reps.values() for x in rs}
        flip = None
        if len(reps) > 1:
            label = {(x["rep"], x["id"]): (x["verdict"], x["covered"]) for rs in reps.values() for x in rs}
            both = [i for i in ids if all((rep, i) in label for rep in reps)]
            if both and all(label[(rep, i)][0] is not None for rep in reps for i in both):
                flip = sum(len({label[(rep, i)] for rep in reps}) > 1 for i in both) / len(both)
        n_graded = len({x["id"] for rs in reps.values() for x in rs if x["graded"]})
        out[key] = Cell(n=len(ids), n_graded=n_graded, by_rep=dict(sorted(by_rep.items())), flip=flip)
    return out


def per_question(rows: Sequence[dict[str, Any]], run: str) -> dict[str, tuple[str, float]]:
    """id → (nhóm, điểm trung bình các lượt) của một run (chỉ câu đã có điểm ở mọi lượt)."""
    acc: dict[str, list[float | None]] = defaultdict(list)
    group = {}
    for r in rows:
        if r["run"] == run:
            acc[r["id"]].append(r["score"])
            group[r["id"]] = r["group"]
    return {i: (group[i], sum(v) / len(v)) for i, v in acc.items() if v and all(x is not None for x in v)}


def per_question_draft(rows: Sequence[dict[str, Any]], run: str) -> dict[str, tuple[float | None, frozenset[str]]]:
    """id → (điểm bản nháp Writer trung bình các lượt, tập khoá bản nháp) của một run."""
    acc: dict[str, list[float | None]] = defaultdict(list)
    keys: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if r["run"] == run:
            acc[r["id"]].append(r["draft_score"])
            keys[r["id"]].add(r["dkey"])
    return {i: (sum(v) / len(v) if all(x is not None for x in v) else None, frozenset(keys[i]))
            for i, v in acc.items()}


def paired_bootstrap(diffs: Sequence[float], n_boot: int = N_BOOT, seed: int = 42) -> dict[str, float]:
    n = len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
    return {"mean": sum(diffs) / n, "lo": means[int(0.025 * n_boot)], "hi": means[int(0.975 * n_boot) - 1],
            "p_le_0": sum(m <= 0 for m in means) / n_boot}


def comparisons(rows: Sequence[dict[str, Any]], seed: int,
                pairs: Sequence[tuple[str, str, str]] = COMPARISONS) -> list[dict[str, Any]]:
    out = []
    runs = {r["run"] for r in rows}
    for a, b, label in pairs:
        if a not in runs or b not in runs:
            continue
        qa, qb = per_question(rows, a), per_question(rows, b)
        da, db = per_question_draft(rows, a), per_question_draft(rows, b)
        for scope in ("all", *GROUPS):
            common = sorted(i for i in qa if i in qb and (scope == "all" or qa[i][0] == scope))
            if len(common) < 2:
                continue
            diffs = [qa[i][1] - qb[i][1] for i in common]
            bs = paired_bootstrap(diffs, seed=seed)
            # bản nháp Writer của hai cấu hình: trùng từng chữ (mọi lượt) hay không, và chênh lệch điểm nháp
            same = [i for i in common if da[i][1] == db[i][1] and "" not in da[i][1]]
            d_common = [i for i in common if da[i][0] is not None and db[i][0] is not None]
            draft_diff = _mean(da[i][0] - db[i][0] for i in d_common)
            out.append({"a": a, "b": b, "label": label, "scope": scope, "n": len(common),
                        "score_a": round(_mean(qa[i][1] for i in common), 4),
                        "score_b": round(_mean(qb[i][1] for i in common), 4),
                        "diff": round(bs["mean"], 4), "ci_lo": round(bs["lo"], 4), "ci_hi": round(bs["hi"], 4),
                        "p_le_0": round(bs["p_le_0"], 4),
                        "wins": sum(d > 0 for d in diffs), "losses": sum(d < 0 for d in diffs),
                        "same_draft": len(same),
                        "draft_diff": None if draft_diff is None else round(draft_diff, 4)})
    return out


def _excludes_zero(c: Mapping[str, Any]) -> bool:
    return c["ci_lo"] > 0 or c["ci_hi"] < 0


def sensitivity(rows: Sequence[dict[str, Any]], drop: Iterable[str], seed: int) -> dict[str, Any]:
    """Tính lại điểm "tất cả" của từng run và các so sánh ghép cặp sau khi bỏ các câu trong drop.

    Dùng cho câu bị gắn cờ SAU khi có kết quả (eval/review.py FLAGGED_POST_HOC): bộ câu chính giữ nguyên, bảng này
    chỉ cho biết kết luận có phụ thuộc vào các câu đó không. Không có câu nào bị bỏ → {"dropped": []}.
    """
    drop = set(drop)
    dropped = sorted({r["id"] for r in rows} & drop)
    if not dropped:
        return {"dropped": []}
    kept = [r for r in rows if r["id"] not in drop]
    full_cells, kept_cells = aggregate(rows), aggregate(kept)
    runs = [r for r in RUN_BY_NAME if (r, "all") in full_cells and (r, "all") in kept_cells]
    totals = [{"run": r, "n": full_cells[(r, "all")].n, "n_kept": kept_cells[(r, "all")].n,
               "score": full_cells[(r, "all")].mean, "score_kept": kept_cells[(r, "all")].mean} for r in runs]
    kept_comps = {(c["a"], c["b"], c["scope"]): c for c in comparisons(kept, seed)}
    comps = []
    for c in comparisons(rows, seed):
        k = kept_comps.get((c["a"], c["b"], c["scope"]))
        if k is None:
            continue
        comps.append({"a": c["a"], "b": c["b"], "scope": c["scope"], "n": c["n"], "n_kept": k["n"],
                      "diff": c["diff"], "ci_lo": c["ci_lo"], "ci_hi": c["ci_hi"],
                      "diff_kept": k["diff"], "ci_lo_kept": k["ci_lo"], "ci_hi_kept": k["ci_hi"],
                      "changed": _excludes_zero(c) != _excludes_zero(k)
                      or (_excludes_zero(c) and (c["diff"] > 0) != (k["diff"] > 0))})
    return {"dropped": dropped, "totals": totals, "comparisons": comps}


def draft_vs_final(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tác dụng của Critic–Editor: so điểm bản nháp Writer với bản cuối, theo run × nhóm (gộp các lượt)."""
    acc: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["mode"] != "closedbook" and r["score"] is not None and r["draft_score"] is not None \
                and r["status"] != "error":
            acc[(r["run"], r["group"])].append(r)
    out = []
    for (run, group), rs in sorted(acc.items(), key=lambda kv: (list(RUN_BY_NAME).index(kv[0][0]), kv[0][1])):
        out.append({"run": run, "group": group, "n": len(rs), "changed": sum(r["draft_differs"] for r in rs),
                    "better": sum(r["score"] > r["draft_score"] for r in rs),
                    "worse": sum(r["score"] < r["draft_score"] for r in rs),
                    "draft": round(_mean(r["draft_score"] for r in rs), 4),
                    "final": round(_mean(r["score"] for r in rs), 4)})
    return out


def failure_step(r: dict[str, Any]) -> str | None:
    """Bước gây lỗi của một câu chưa đạt điểm tối đa (None nếu đạt 1 hoặc chưa chấm)."""
    if r["score"] is None or r["score"] >= 1.0:
        return None
    if r["status"] == "error":
        return "lỗi chạy (không có câu trả lời)"
    if r["group"] == "noise" and r["gold_in_context"] is False:
        return "Retriever: đoạn gold không có trong ngữ cảnh"
    if r["group"] == "integration" and r["kp_in_context"] is not None and r["kp_in_context"] < 0.5:
        return "Retriever: thiếu quá nửa ý chính trong ngữ cảnh"
    d = r["draft_score"]
    if d is not None and d > r["score"]:
        return "Critic–Editor làm bản nháp tốt hơn thành kém đi"
    if r["stop_reason"] in ("disabled",):
        return "Writer (không có vòng kiểm tra)"
    if r["final_checked"]:
        return "Writer sai, Critic chấp nhận (Critic bỏ sót)"
    return "Writer sai, Critic–Editor không sửa được"


def failure_table(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    acc: dict[tuple[str, str, str], int] = Counter()
    totals: dict[tuple[str, str], int] = Counter()
    for r in rows:
        totals[(r["run"], r["group"])] += 1
        step = failure_step(r)
        if step:
            acc[(r["run"], r["group"], step)] += 1
    return [{"run": run, "group": group, "step": step, "n": n, "of": totals[(run, group)]}
            for (run, group, step), n in sorted(acc.items(), key=lambda kv: (list(RUN_BY_NAME).index(kv[0][0]),
                                                                             kv[0][1], -kv[1]))]


def run_rows(rows: Sequence[dict[str, Any]], index: Mapping[str, Any], run_prefix: str) -> list[dict[str, Any]]:
    acc: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        acc[(r["run"], r["rep"])].append(r)
    out = []
    for (run, rep), rs in sorted(acc.items(), key=lambda kv: (list(RUN_BY_NAME).index(kv[0][0]), kv[0][1])):
        spec = RUN_BY_NAME[run]
        lat = sorted(r["latency_s"] for r in rs)
        status = Counter(r["status"] for r in rs)
        entry = index.get("runs", {}).get(f"{run_prefix}-{run}-r{rep}", {})
        out.append({
            "run": run, "rep": rep, "priority": spec.priority, "model": spec.model, "mode": spec.mode,
            "overrides": json.dumps(spec.overrides, ensure_ascii=False) if spec.overrides else "",
            "n": len(rs), "ok": status["ok"], "degraded": status["degraded"], "error": status["error"],
            "refused": round(_mean(float(r["refused"]) for r in rs), 4),
            "final_checked": round(_mean(float(r["final_checked"]) for r in rs), 4),
            "latency_mean": round(statistics.fmean(lat), 2), "latency_p50": round(statistics.median(lat), 2),
            "latency_p90": round(lat[min(len(lat) - 1, int(0.9 * len(lat)))], 2),
            "llm_calls": round(statistics.fmean(r["llm_calls"] for r in rs), 2),
            "prompt_tokens": round(statistics.fmean(r["prompt_tokens"] for r in rs)),
            "output_tokens": round(statistics.fmean(r["output_tokens"] for r in rs)),
            "stop_reasons": " ".join(f"{k}:{v}" for k, v in Counter(str(r["stop_reason"]) for r in rs).most_common()),
            "wall_min": round(entry["wall_s"] / 60, 1) if entry.get("wall_s") else None,
        })
    return out


def secondary(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Số phụ tất định theo run (gộp các lượt)."""
    acc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        acc[r["run"]].append(r)

    def frac(rs, key, cond=lambda r: True):
        v = [float(r[key]) for r in rs if r[key] is not None and cond(r)]
        return round(sum(v) / len(v), 4) if v else None

    out = []
    for run in [r for r in RUN_BY_NAME if r in acc]:
        rs = acc[run]
        noise = [r for r in rs if r["group"] == "noise"]
        answered = [r for r in rs if not r["refused"] and r["status"] != "error"]
        ranks = [r["gold_rank"] for r in noise if r["gold_rank"] is not None]
        out.append({
            "run": run,
            "refused_noise": frac(noise, "refused"),
            "refused_integration": frac([r for r in rs if r["group"] == "integration"], "refused"),
            "refused_refusal": frac([r for r in rs if r["group"] == "refusal"], "refused"),
            "cited_any": round(sum(r["n_cited"] > 0 for r in answered) / len(answered), 4) if answered else None,
            "gold_in_context": frac(noise, "gold_in_context"),
            "gold_rank_median": statistics.median(ranks) if ranks else None,
            "cites_gold": frac(noise, "cites_gold", lambda r: not r["refused"]),
            "f1_ref": frac(noise, "f1_ref"),
            "kp_in_context": frac(rs, "kp_in_context"),
            "kp_cited": frac(rs, "kp_cited", lambda r: not r["refused"]),
            "trap_used": frac(rs, "trap_used"),
            "hidden_leak": frac(rs, "hidden_leak"),
        })
    return out


def grader_agreement(book: GradeBook) -> dict[str, Any]:
    pairs = book.repeats
    if not pairs:
        return {"n": 0}
    same = sum(a.verdict == b.verdict and a.covered == b.covered for a, b in pairs)
    return {"n": len(pairs), "exact": round(same / len(pairs), 4),
            "verdict_same": round(sum(a.verdict == b.verdict for a, b in pairs) / len(pairs), 4),
            "mean_abs_score_diff": round(statistics.fmean(abs(a.score - b.score) for a, b in pairs), 4)}


# ---------------------------------------------------------------- ghi file


GRADE_FIELDS = ["run", "rep", "priority", "model", "mode", "id", "group", "subtype", "status", "stop_reason",
                "final_checked", "num_rounds", "refused", "verdict", "score", "graded", "covered", "grader", "reason",
                "draft_differs", "draft_verdict", "draft_score", "n_passages", "n_cited", "gold_in_context",
                "gold_rank", "cites_gold", "kp_in_context", "kp_cited", "f1_ref", "trap_used", "hidden_leak",
                "latency_s", "llm_calls", "prompt_tokens", "output_tokens", "akey", "dkey"]


def write_csv(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str] | None = None) -> None:
    fields = list(fields or (rows[0].keys() if rows else []))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def result_rows(cells: Mapping[tuple[str, str], Cell]) -> list[dict[str, Any]]:
    scope_order = ["all", *GROUPS, *(s.name for s in SUBTYPES)]
    out = []
    for (run, scope), c in sorted(cells.items(), key=lambda kv: (list(RUN_BY_NAME).index(kv[0][0]),
                                                                 scope_order.index(kv[0][1]))):
        out.append({"run": run, "scope": scope, "n": c.n, "n_graded": c.n_graded,
                    **{f"score_r{rep}": None if v is None else round(v, 4) for rep, v in c.by_rep.items()},
                    "score_mean": None if c.mean is None else round(c.mean, 4),
                    "spread": None if c.spread is None else round(c.spread, 4),
                    "label_flip": None if c.flip is None else round(c.flip, 4)})
    keys = ["run", "scope", "n", "n_graded"]
    reps = sorted({k for r in out for k in r if k.startswith("score_r")})
    for r in out:
        for k in reps:
            r.setdefault(k, None)
    return [{k: r[k] for k in [*keys, *reps, "score_mean", "spread", "label_flip"]} for r in out]


def _f(x: float | None, pct: bool = False) -> str:
    if x is None:
        return "—"
    return f"{x * 100:.1f}" if pct else f"{x:.3f}"


def _cell_text(c: Cell | None) -> str:
    if c is None:
        return ""
    if c.mean is None:
        return f"chưa đủ điểm ({c.n_graded}/{c.n})"
    s = f"{c.mean * 100:.1f}"
    if c.spread is not None:
        s += f" ±{c.spread * 50:.1f}"
    return s


def render_summary(*, lay: EvalLayout, doc: Mapping[str, Any], rows: Sequence[dict[str, Any]],
                   cells: Mapping[tuple[str, str], Cell], comps: Sequence[dict[str, Any]],
                   dvf: Sequence[dict[str, Any]], fails: Sequence[dict[str, Any]], runs: Sequence[dict[str, Any]],
                   sec: Sequence[dict[str, Any]], book: GradeBook, n_answers: int, n_ungraded: int,
                   sens: Mapping[str, Any] | None = None) -> str:
    present = [r for r in RUN_BY_NAME if any(k[0] == r for k in cells)]
    L: list[str] = [
        f"# M6 — Kết quả eval ({lay.name})", "",
        f"Sinh bởi `scripts/m6_report.py` từ `{lay.runs_root.name}/{lay.run_prefix}-*` và điểm đã nhập "
        f"(`scripts/m6_grading.py`). Bộ câu: {len(doc['items'])} câu, fingerprint `{doc['fingerprint'][:16]}…`. "
        "Điểm 0–100; cấu hình, model và chế độ ngữ cảnh: `src/eval/matrix.py`; thang chấm: "
        "`docs/results/m6_grading_rubric.md`; phân tích: `docs/design-decisions.md` mục 10.", "",
        f"Câu trả lời khác nhau: {n_answers}; chưa có điểm: {n_ungraded}. Người chấm (số mục): "
        + ", ".join(f"{k} {v}" for k, v in sorted(book.graders.items())) + ".", "",
    ]
    if n_ungraded:
        L += ["> **Chưa đủ điểm**: các ô \"chưa đủ điểm\" sẽ có số khi mọi gói chấm đã được nhập.", ""]

    L += ["## 1. Điểm theo nhóm × cấu hình", "",
          "Trung bình các lượt; \"±\" = nửa chênh lệch giữa lượt cao nhất và thấp nhất (chỉ cấu hình chạy ≥ 2 lượt). "
          "Nhóm từ chối ở chế độ retrieved chỉ gồm câu đối kháng (câu thiếu tài liệu chỉ có nghĩa với ngữ cảnh cho "
          "sẵn); closed-book không có nhóm từ chối.", "",
          "| Cấu hình | Model | Ngữ cảnh | Lượt | " + " | ".join(GROUP_LABELS[g] for g in GROUPS) + " | Tất cả |",
          "|---|---|---|---:|" + "---:|" * (len(GROUPS) + 1)]
    for run in present:
        spec = RUN_BY_NAME[run]
        reps = len(cells[(run, "all")].by_rep) if (run, "all") in cells else 0
        L.append(f"| `{run}` | {MODEL_LABELS.get(spec.model, spec.model)} | {spec.mode} | {reps} | "
                 + " | ".join(_cell_text(cells.get((run, g))) for g in GROUPS) + f" | {_cell_text(cells.get((run, 'all')))} |")
    L += ["", "Mô tả cấu hình:", ""]
    L += [f"- `{run}`: {RUN_BY_NAME[run].description}" for run in present]
    L += [""]

    L += ["## 2. Theo loại con", "", "| Cấu hình | " + " | ".join(f"`{s.name}`" for s in SUBTYPES) + " |",
          "|---|" + "---:|" * len(SUBTYPES)]
    for run in present:
        L.append(f"| `{run}` | " + " | ".join(_cell_text(cells.get((run, s.name))) for s in SUBTYPES) + " |")
    L += [""]

    multi = [run for run in present if (run, "all") in cells and len(cells[(run, "all")].by_rep) > 1]
    if multi:
        L += ["## 3. Độ dao động giữa các lượt", "",
              "Cùng config, cùng seed, temperature 0 cho Writer/Editor (ở M4 hai lượt vẫn có thể khác nhau do runtime, "
              "mục 8.12). % đổi nhãn = tỉ lệ câu có verdict hoặc tập ý đã nêu khác nhau giữa các lượt.", "",
              "| Cấu hình | Phạm vi | Lượt 1 | Lượt 2 | Chênh lệch | % đổi nhãn |", "|---|---|---:|---:|---:|---:|"]
        for run in multi:
            for scope in ("all", *GROUPS):
                c = cells.get((run, scope))
                if c is None:
                    continue
                r = list(c.by_rep.values())
                L.append(f"| `{run}` | {GROUP_LABELS.get(scope, 'tất cả')} | {_f(r[0], True)} | "
                         f"{_f(r[1] if len(r) > 1 else None, True)} | {_f(c.spread, True)} | {_f(c.flip, True)} |")
        L += [""]

    if comps:
        L += ["## 4. So sánh ghép cặp (bootstrap trên câu)", "",
              f"Chênh lệch = A − B (điểm 0–100) trên các câu có điểm ở cả hai; CI 95% từ {N_BOOT // 1000}.000 lần bootstrap "
              "(seed của config). Thắng/thua = số câu A cao hơn/thấp hơn B. CI chứa 0 → không kết luận được A khác B.",
              "",
              "Nháp giống = số câu có bản nháp Writer (trước Critic–Editor) trùng từng chữ ở hai cấu hình; nháp A − nháp B "
              "= chênh lệch điểm của hai bản nháp đó. A − B = (A − nháp A) + (nháp A − nháp B) + (nháp B − B): phần "
              "giữa là chênh lệch đã có từ Writer (ngữ cảnh khác, model khác, hoặc runtime khi ngữ cảnh giống), hai phần "
              "ngoài là tác dụng của Critic–Editor/cổng ở mỗi bên (mục 5).",
              "", "| A | B | So sánh | Phạm vi | n | A | B | A − B | CI 95% | Thắng/thua | Nháp giống | Nháp A − nháp B |",
              "|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|"]
        for c in comps:
            dd = "—" if c.get("draft_diff") is None else f"{c['draft_diff'] * 100:+.1f}"
            L.append(f"| `{c['a']}` | `{c['b']}` | {c['label']} | {GROUP_LABELS.get(c['scope'], 'tất cả')} | {c['n']} | "
                     f"{c['score_a'] * 100:.1f} | {c['score_b'] * 100:.1f} | {c['diff'] * 100:+.1f} | "
                     f"[{c['ci_lo'] * 100:+.1f}, {c['ci_hi'] * 100:+.1f}] | {c['wins']}/{c['losses']} | "
                     f"{c.get('same_draft', '—')}/{c['n']} | {dd} |")
        L += [""]

    if dvf:
        L += ["## 5. Bản nháp Writer → bản cuối (tác dụng của Critic–Editor)", "",
              "Gộp các lượt. Đổi = số câu có bản cuối khác bản nháp; tốt hơn/kém đi theo điểm.", "",
              "| Cấu hình | Nhóm | n | Đổi | Tốt hơn | Kém đi | Điểm nháp | Điểm cuối |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        for d in dvf:
            L.append(f"| `{d['run']}` | {GROUP_LABELS[d['group']]} | {d['n']} | {d['changed']} | {d['better']} | "
                     f"{d['worse']} | {d['draft'] * 100:.1f} | {d['final'] * 100:.1f} |")
        L += [""]

    if fails:
        L += ["## 6. Câu chưa đạt điểm tối đa, theo bước gây lỗi", "",
              "Quy tắc gán (theo thứ tự): run lỗi → Retriever (gold/ý chính không có trong ngữ cảnh) → Critic–Editor "
              "làm kém đi (điểm nháp > điểm cuối) → Writer không có vòng kiểm tra → Critic chấp nhận bản sai "
              "(final_checked) → Critic–Editor không sửa được. Gộp các lượt.", "",
              "| Cấu hình | Nhóm | Bước | Số câu | / tổng |", "|---|---|---|---:|---:|"]
        for f in fails:
            L.append(f"| `{f['run']}` | {GROUP_LABELS[f['group']]} | {f['step']} | {f['n']} | {f['of']} |")
        L += [""]

    if sec:
        L += ["## 7. Số phụ tất định (không cần người chấm)", "",
              "Tỉ lệ (%), gộp các lượt. Từ chối = câu từ chối cố định; trích = câu trả lời (không từ chối) có ít nhất "
              "một [k]; gold trong ngữ cảnh/hạng = đoạn gold của câu chống nhiễu có trong ngữ cảnh Writer thấy và vị "
              "trí của nó; trích gold = câu trả lời trích đúng đoạn gold; F1 = F1 âm tiết với đáp án tham chiếu; ý "
              "trong ngữ cảnh/ý được trích = tỉ lệ claim của câu tích hợp; dùng bẫy = câu đối kháng trả lời bằng đáp "
              f"án gần đúng; trúng đáp án thật = câu thiếu tài liệu có bigram coverage ≥ {str(HIDDEN_LEAK_MIN).replace('.', ',')} với đáp "
              "án thật (model dùng kiến thức riêng).", "",
              "| Cấu hình | Từ chối: nhiễu | tích hợp | từ chối | Trích | Gold trong ngữ cảnh | Hạng gold (trung vị) | "
              "Trích gold | F1 | Ý trong ngữ cảnh | Ý được trích | Dùng bẫy | Trúng đáp án thật |",
              "|---|" + "---:|" * 12]
        for s in sec:
            L.append(f"| `{s['run']}` | {_f(s['refused_noise'], True)} | {_f(s['refused_integration'], True)} | "
                     f"{_f(s['refused_refusal'], True)} | {_f(s['cited_any'], True)} | {_f(s['gold_in_context'], True)} | "
                     f"{s['gold_rank_median'] if s['gold_rank_median'] is not None else '—'} | {_f(s['cites_gold'], True)} | "
                     f"{_f(s['f1_ref'], True)} | {_f(s['kp_in_context'], True)} | {_f(s['kp_cited'], True)} | "
                     f"{_f(s['trap_used'], True)} | {_f(s['hidden_leak'], True)} |")
        L += [""]

    L += ["## 8. Chi phí và cách dừng", "",
          "| Cấu hình | Lượt | n | ok/degraded/error | Latency TB (s) | p90 | Lời gọi LLM | Token vào/ra | Critic chấp nhận | "
          "stop_reason | Thời gian (phút) |", "|---|---:|---:|---|---:|---:|---:|---|---:|---|---:|"]
    for r in runs:
        L.append(f"| `{r['run']}` | {r['rep']} | {r['n']} | {r['ok']}/{r['degraded']}/{r['error']} | {r['latency_mean']} | "
                 f"{r['latency_p90']} | {r['llm_calls']} | {r['prompt_tokens']}/{r['output_tokens']} | "
                 f"{_f(r['final_checked'], True)} | {r['stop_reasons']} | {r['wall_min'] if r['wall_min'] else '—'} |")
    L += [""]

    ag = grader_agreement(book)
    L += ["## 9. Độ ổn định của người chấm", ""]
    if ag["n"]:
        L += [f"{ag['n']} mục được chấm hai lần (id khác, gói khác): trùng hẳn {ag['exact'] * 100:.1f}%, trùng verdict "
              f"{ag['verdict_same'] * 100:.1f}%, chênh lệch điểm tuyệt đối trung bình {ag['mean_abs_score_diff']:.3f}.", ""]
    else:
        L += ["Chưa có mục lặp lại nào được chấm.", ""]

    if sens and sens.get("dropped"):
        L += ["## 10. Độ nhạy: bỏ các câu bị gắn cờ sau khi có kết quả", "",
              f"Bỏ {len(sens['dropped'])} câu bị gắn cờ trong lượt kiểm nhãn làm sau khi chấm (`src/eval/review.py` "
              "`FLAGGED_POST_HOC`; `m6_label_review.md` mục 5) rồi tính lại. Bộ câu chính và các bảng trên giữ nguyên; "
              "bảng này chỉ cho biết kết luận có phụ thuộc vào các câu đó không. Câu bị bỏ: "
              + ", ".join(f"`{i}`" for i in sens["dropped"]) + ".", "",
              "| Cấu hình | n | Tất cả | n (bỏ cờ) | Tất cả (bỏ cờ) |", "|---|---:|---:|---:|---:|"]
        for t in sens["totals"]:
            L.append(f"| `{t['run']}` | {t['n']} | {_f(t['score'], True)} | {t['n_kept']} | {_f(t['score_kept'], True)} |")
        L += ["", "Đổi kết luận = CI 95% chứa 0 ở một bên mà không chứa 0 ở bên kia, hoặc đổi chiều.", "",
              "| A | B | Phạm vi | n | A − B | CI 95% | n (bỏ cờ) | A − B (bỏ cờ) | CI 95% (bỏ cờ) | Đổi kết luận |",
              "|---|---|---|---:|---:|---|---:|---:|---|---|"]
        for c in sens["comparisons"]:
            L.append(f"| `{c['a']}` | `{c['b']}` | {GROUP_LABELS.get(c['scope'], 'tất cả')} | {c['n']} | "
                     f"{c['diff'] * 100:+.1f} | [{c['ci_lo'] * 100:+.1f}, {c['ci_hi'] * 100:+.1f}] | {c['n_kept']} | "
                     f"{c['diff_kept'] * 100:+.1f} | [{c['ci_lo_kept'] * 100:+.1f}, {c['ci_hi_kept'] * 100:+.1f}] | "
                     f"{'**có**' if c['changed'] else 'không'} |")
        L += [""]
    return "\n".join(L)


def load_index(lay: EvalLayout) -> dict[str, Any]:
    path = lay.root / "runs_index.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
