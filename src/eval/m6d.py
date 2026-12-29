"""M6d: so sánh cuối và tổng kết phần cải thiện, chỉ từ kết quả đã lưu (docs/design-decisions.md mục 11.5).

Không chạy model, không chấm, không chọn lại cấu hình. Quy ước:
- v1 = hệ thống đầy đủ (`full`, `full-given`), v2 = cấu hình chọn trên dev ở M6b (`configs/m6b.yaml`) = `rag1`,
  `rag1-given` của M6. Chênh lệch luôn ghi v2 − v1, tức ngược dấu với m6_comparisons.csv.
- Điểm test do chatbot chấm (m6_grades.csv), điểm dev là chỉ số tự động (m6a/m6b/m6c_*_scores.csv): hai thang khác
  nhau, chỉ so chiều.
- Trên dev, V1–V7 so với D (`v0`), F/R/R2 so với L (`w-base`): không trộn mốc. V5, V6 chỉ có retrieved.
- Tiêu chí đạt/không đạt lấy nguyên từ eval/m6b.py và eval/m6c.py, không đặt tiêu chí mới.
"""

from __future__ import annotations

import csv
import statistics
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from eval import m6b, m6c
from eval.eval_set import GROUPS, SUBTYPES
from eval.report import N_BOOT, paired_bootstrap, per_question, per_question_draft

EPS = 1e-9
MODES = {"retrieved": "", "given": "-given"}
V1, V2 = "full", "rag1"
ANSWERABLE = m6c.ANSWERABLE

# (A, B, nhãn): chênh lệch A − B, có ở cả test (M6) và dev (M6a). MAIN tính vào số ô cùng/ngược chiều.
MAIN_PAIRS = (("rag1", "full", "v2 − v1, retrieved"), ("rag1-given", "full-given", "v2 − v1, given"),
              ("ft", "base", "F − L, retrieved"), ("ft-given", "base-given", "F − L, given"))
EXTRA_PAIRS = (("full", "closedbook", "có − không tài liệu"),
               ("base", "full", "L − D, retrieved"), ("base-given", "full-given", "L − D, given"))

# phương án → (nhãn ngắn, bộ tiêu chí); thứ tự là thứ tự trong bảng
M6B_VARIANTS = tuple(f"v{i}" for i in range(1, 8))
M6C_VARIANTS = {"w-ft": "F", "w-rag": "R", "w-rag2": "R2"}

FLOATS = ("score", "draft_score", "latency_s", "copied", "kp_in_context")
Row = dict[str, Any]


def read_rows(path: Path) -> list[Row]:
    """Đọc *_grades.csv hoặc *_scores.csv, đổi kiểu các cột dùng ở đây."""
    with open(path, encoding="utf-8", newline="") as f:
        rows: list[Row] = list(csv.DictReader(f))
    for r in rows:
        for k in FLOATS:
            if k in r:
                r[k] = float(r[k]) if r[k] != "" else None
        r["refused"] = r["refused"] == "True"
        r["rep"] = int(r.get("rep") or 1)
        r.setdefault("dkey", r["akey"])
    return rows


# ---------------------------------------------------------------- đối chiếu config


def flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        out.update(flatten(v, f"{prefix}{k}.") if isinstance(v, Mapping) else {prefix + k: v})
    return out


def config_diff(run: Mapping[str, Any], selected: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Trường khác nhau: tên → (giá trị trong run, giá trị trong cấu hình chọn); None = không có trường này."""
    a, b = flatten(run), flatten(selected)
    return {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


# ---------------------------------------------------------------- (A) v1 và v2 trên test


@lru_cache(maxsize=None)
def _boot(diffs: tuple[float, ...], seed: int, n_boot: int) -> tuple[float, float]:
    """CI 95%; nhớ kết quả vì nhiều phạm vi trùng bộ câu (integration = integration_expert, bảng A và C)."""
    b = paired_bootstrap(diffs, n_boot, seed)
    return b["lo"], b["hi"]


def paired(rows: Sequence[Row], a: str, b: str, scope: str, seed: int, n_boot: int = N_BOOT) -> Row | None:
    """a − b trên các câu chung của phạm vi, cùng cách tính với eval.report.comparisons nhưng nhận cả loại con và
    không làm tròn tới 4 chữ số (làm tròn hai lần gây lệch 0,1 điểm khi in)."""
    rs = [r for r in rows if r["run"] in (a, b) and scope in ("all", r["group"], r["subtype"])]
    qa, qb = per_question(rs, a), per_question(rs, b)
    ids = sorted(set(qa) & set(qb))
    if len(ids) < 2:
        return None
    diffs = tuple(qa[i][1] - qb[i][1] for i in ids)
    lo, hi = _boot(diffs, seed, n_boot)
    da, db = per_question_draft(rs, a), per_question_draft(rs, b)
    drafts = [da[i][0] - db[i][0] for i in ids if da[i][0] is not None and db[i][0] is not None]
    return {"n": len(ids), "score_a": round(statistics.fmean(qa[i][1] for i in ids), 6),
            "score_b": round(statistics.fmean(qb[i][1] for i in ids), 6),
            "diff": round(statistics.fmean(diffs), 6), "ci_lo": round(lo, 6), "ci_hi": round(hi, 6),
            "wins": sum(d > 0 for d in diffs), "losses": sum(d < 0 for d in diffs),
            "same_draft": sum(da[i][1] == db[i][1] and "" not in da[i][1] for i in ids),
            "draft_diff": round(statistics.fmean(drafts), 6) if drafts else None}


def v1_v2_table(grades: Sequence[Row], flagged: Iterable[str], seed: int, n_boot: int = N_BOOT) -> list[Row]:
    """v2 − v1 theo chế độ × (tất cả, nhóm, loại con), kèm kết quả khi bỏ câu bị gắn cờ sau khi chấm."""
    flagged = set(flagged)
    kept = [r for r in grades if r["id"] not in flagged]
    out = []
    for mode, suffix in MODES.items():
        for scope in ("all", *GROUPS, *(s.name for s in SUBTYPES)):
            c = paired(grades, V2 + suffix, V1 + suffix, scope, seed, n_boot)
            if c is None:
                continue
            k = paired(kept, V2 + suffix, V1 + suffix, scope, seed, n_boot)
            out.append({"mode": mode, "scope": scope, "n": c["n"], "v1": c["score_b"], "v2": c["score_a"],
                        "diff": c["diff"], "ci_lo": c["ci_lo"], "ci_hi": c["ci_hi"], "wins": c["wins"],
                        "losses": c["losses"], "same_draft": c["same_draft"], "draft_diff": c["draft_diff"],
                        "n_kept": k["n"], "diff_kept": k["diff"], "ci_lo_kept": k["ci_lo"], "ci_hi_kept": k["ci_hi"]})
    return out


def identical_reps(grades: Sequence[Row], run: str) -> tuple[int, int]:
    """(số câu có câu trả lời giống hệt ở mọi lượt, số câu)."""
    keys: dict[str, set[str]] = {}
    for r in grades:
        if r["run"] == run:
            keys.setdefault(r["id"], set()).add(r["akey"])
    return sum(len(v) == 1 for v in keys.values()), len(keys)


# ---------------------------------------------------------------- (B) mọi hướng đã thử trên dev


def refusal_counts(rows: Sequence[Row], runs: Iterable[str]) -> dict[str, tuple[int, int]]:
    """nhóm → (số câu trả lời là câu từ chối, tổng), gộp các run, chỉ lượt 1. Nhóm refusal: từ chối đúng."""
    runs = set(runs)
    out = {}
    for g in ("refusal", *ANSWERABLE):
        rs = [r["refused"] for r in rows if r["run"] in runs and r["rep"] == 1 and r["group"] == g]
        out[g] = (sum(rs), len(rs))
    return out


def m6b_verdict(rows: Sequence[Row], cand: str) -> list[str]:
    """Lý do không đạt theo tiêu chí M6b (rỗng = đạt), cùng ngưỡng với choose_prompt và accept_step."""
    x = m6b.compare(rows, cand, "v0", n_boot=1)
    rounds = cand == "v7"
    need = m6b.MIN_GAIN_ROUNDS if rounds else m6b.MIN_GAIN
    why = m6b.rejected(x, check_latency=not rounds)
    if x.gain < need - m6b.EPS:
        why.append(f"điểm {x.gain * 100:+.1f} (cần ≥ +{need * 100:.0f})")
    return why


def _dev_row(rows: Sequence[Row], cand: str, base: str, name: str, rule: str, why: list[str] | None, seed: int,
             n_boot: int) -> Row:
    x = m6b.compare(rows, cand, base, seed=seed, n_boot=n_boot, latency_base=base)
    y = m6b.compare([r for r in rows if r["group"] != "integration"], cand, base, seed=seed, n_boot=n_boot,
                    latency_base=base)
    runs = lambda v: [v + MODES[m] for m in x.modes]
    c, b = refusal_counts(rows, runs(cand)), refusal_counts(rows, runs(base))
    row = {"variant": name, "base": "D" if base == "v0" else "L", "modes": "+".join(x.modes),
           "gain": round(x.gain, 6), "ci_lo": round(x.lo, 6), "ci_hi": round(x.hi, 6),
           "noise_diff": round(x.noise_diff, 6), "noise_refusal_gain": round(y.gain, 6),
           "noise_refusal_ci_lo": round(y.lo, 6), "noise_refusal_ci_hi": round(y.hi, 6),
           "latency_ratio": round(x.latency_ratio, 2)}
    for key, g in (("right_refusals", "refusal"), ("wrong_noise", "noise"), ("wrong_integration", "integration")):
        row[key], row[f"{key}_base"], row[f"{key}_n"] = c[g][0], b[g][0], c[g][1]
    row["rule"] = rule
    row["passed"] = "" if why is None else not why
    row["reasons"] = "" if why is None else "; ".join(why)
    return row


def dev_table(m6b_rows: Sequence[Row], m6c_rows: Sequence[Row], seed: int, n_boot: int = m6b.N_BOOT) -> list[Row]:
    """m6c_rows: m6c_v2_dev_scores.csv (có đủ L, F, R, R2)."""
    out = [_dev_row(m6b_rows, v, "v0", v.upper(), "M6b", m6b_verdict(m6b_rows, v), seed, n_boot)
           for v in M6B_VARIANTS]
    rules = {"w-rag": ("M6c bản 1", m6c.decide), "w-rag2": ("M6c bản 2", m6c.decide_v2)}
    for v, name in M6C_VARIANTS.items():
        rule, why = "tham khảo", None
        if v in rules:
            rule, decide = rules[v]
            why = [f"{c.text} {c.value * 100:+.1f} (cần {c.limit})" if "nhầm" not in c.text
                   else f"{c.text} {c.value * 100:.1f}% (cần {c.limit})"
                   for c in decide(m6c_rows, cand=v, n_boot=1)[1] if not c.passed]
        out.append(_dev_row(m6c_rows, v, m6c.BASE, name, rule, why, seed, n_boot))
    return out


# ---------------------------------------------------------------- (C) dev và test có cùng chiều không


def clear(c: Mapping[str, Any]) -> bool:
    """CI 95% không chứa 0."""
    return c["ci_lo"] > 0 or c["ci_hi"] < 0


def direction(test: float, dev: float) -> str:
    if abs(test) < EPS or abs(dev) < EPS:
        return "bằng 0"
    return "cùng" if test * dev > 0 else "ngược"


def direction_table(grades: Sequence[Row], dev: Sequence[Row], auto_on_test: Mapping[tuple[str, str], float],
                    seed: int, n_boot: int = N_BOOT) -> list[Row]:
    """auto_on_test: (run, phạm vi) → điểm tự động của run M6 (m6a_metric_agreement.csv), để tách khác biệt do
    thang chấm khỏi khác biệt do bộ câu."""
    out = []
    for main, pairs in ((True, MAIN_PAIRS), (False, EXTRA_PAIRS)):
        for a, b, label in pairs:
            for scope in ("all", *GROUPS):
                x, y = (paired(rs, a, b, scope, seed, n_boot) for rs in (grades, dev))
                if x is None or y is None:
                    continue
                auto = None
                if x["n"] == _n(grades, a, scope) == _n(grades, b, scope):  # cùng bộ câu mới trừ được
                    auto = round(auto_on_test[(a, scope)] - auto_on_test[(b, scope)], 6)
                out.append({"main": main, "a": a, "b": b, "label": label, "scope": scope,
                            "n_test": x["n"], "test": x["diff"], "test_ci_lo": x["ci_lo"], "test_ci_hi": x["ci_hi"],
                            "test_clear": clear(x), "test_auto": auto, "n_dev": y["n"], "dev": y["diff"],
                            "dev_ci_lo": y["ci_lo"], "dev_ci_hi": y["ci_hi"], "dev_clear": clear(y),
                            "direction": direction(x["diff"], y["diff"])})
    return out


def _n(rows: Sequence[Row], run: str, scope: str) -> int:
    return len({r["id"] for r in rows if r["run"] == run and scope in ("all", r["group"])})


# ---------------------------------------------------------------- (D) Critic–Editor trên dev


def critic_table(rows: Sequence[Row], runs: Sequence[str]) -> list[Row]:
    """Với câu chưa đạt điểm tối đa: bao nhiêu câu Critic đã chấp nhận; và bản cuối so với bản nháp Writer."""
    out = []
    for run in runs:
        for g in GROUPS:
            rs = [r for r in rows if r["run"] == run and r["group"] == g]
            bad = [r for r in rs if r["score"] < 1 - EPS]
            out.append({"run": run, "group": g, "n": len(rs), "not_full": len(bad),
                        "accepted": sum(r["stop_reason"] == "accepted" for r in bad),
                        "better": sum(r["score"] > r["draft_score"] + EPS for r in rs),
                        "worse": sum(r["score"] < r["draft_score"] - EPS for r in rs)})
    return out
