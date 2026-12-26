"""Bảng của M6a: (1) độ khớp chỉ số tự động ↔ điểm chatbot trên các run M6 đã chấm; (2) mốc trên một bộ eval bằng
chỉ số tự động. Không gọi LLM, chỉ đọc câu trả lời đã lưu. Định nghĩa chỉ số: src/eval/auto_metrics.py.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from eval.auto_metrics import (KEY_POINT_MIN, NOISE_MIN, THRESHOLDS, Judged, agreement, leave_one_question_out,
                               pearson, run_means, spearman)
from eval.eval_set import GROUP_LABELS, GROUPS, SUBTYPES
from eval.matrix import MODEL_LABELS, RUN_BY_NAME

GROUP_THRESHOLD = {"refusal": 0.5, "noise": NOISE_MIN, "integration": KEY_POINT_MIN}  # từ chối: giá trị 0/1
SCOPES = ("all", *GROUPS, *(s.name for s in SUBTYPES))


def num(x: float | None, digits: int = 2) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def pct(x: float | None, sign: bool = False) -> str:
    return "" if x is None else f"{x * 100:{'+' if sign else ''}.1f}"


def table(header: Sequence[str], rows: Sequence[Sequence[Any]], left: int = 1) -> list[str]:
    """Bảng Markdown; `left` cột đầu căn trái, còn lại căn phải."""
    return ["| " + " | ".join(header) + " |",
            "|" + "|".join(["---"] * left + ["---:"] * (len(header) - left)) + "|",
            *("| " + " | ".join(map(str, r)) + " |" for r in rows)]


def in_scope(scope: str):
    return lambda r: scope in ("all", r["group"], r["subtype"])


def ordered_runs(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    present = {r["run"] for r in rows}
    return [r for r in RUN_BY_NAME if r in present]


# ---------------------------------------------------------------- (1) độ khớp với chatbot


def ranking_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """(cấu hình, phạm vi) → điểm chatbot và điểm tự động (lượt 1)."""
    out = []
    for scope in SCOPES:
        gold, auto = run_means(rows, "gold_score", in_scope(scope)), run_means(rows, "score", in_scope(scope))
        out += [{"run": run, "scope": scope, "chatbot": round(gold[run], 6), "auto": round(auto[run], 6)}
                for run in RUN_BY_NAME if run in gold]
    return out


def rank_agreement(ranking: Sequence[Mapping[str, Any]], scope: str, skip: Sequence[str] = ()) -> dict[str, Any]:
    rs = [r for r in ranking if r["scope"] == scope and r["run"] not in skip]
    x, y = [r["auto"] for r in rs], [r["chatbot"] for r in rs]
    return {"n": len(rs), "spearman": spearman(x, y),
            "mean_diff": statistics.fmean(a - b for a, b in zip(x, y)) if rs else None,
            "max_abs_diff": max((abs(a - b) for a, b in zip(x, y)), default=None)}


def paired_directions(auto: Sequence[Mapping[str, Any]], gold: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Ghép các so sánh A − B của chỉ số tự động với của chatbot theo (A, B, phạm vi)."""
    g = {(c["a"], c["b"], c["scope"]): c for c in gold}
    out = []
    for c in auto:
        k = g.get((c["a"], c["b"], c["scope"]))
        if k is None:
            continue
        out.append({"a": c["a"], "b": c["b"], "scope": c["scope"], "auto": float(c["diff"]),
                    "auto_ci": (float(c["ci_lo"]), float(c["ci_hi"])), "gold": float(k["diff"]),
                    "gold_ci": (float(k["ci_lo"]), float(k["ci_hi"]))})
    return out


def clear(ci: tuple[float, float]) -> bool:
    """CI 95% không chứa 0."""
    return ci[0] > 0 or ci[1] < 0


def _direction_table(pairs: Sequence[Mapping[str, Any]], auto_label: str, gold_label: str) -> list[str]:
    def cell(d: float, ci: tuple[float, float]) -> str:
        return f"{d * 100:+.1f}{' *' if clear(ci) else ''}"

    body = [[f"`{p['a']}` − `{p['b']}`", GROUP_LABELS.get(p["scope"], "tất cả"), cell(p["gold"], p["gold_ci"]),
             cell(p["auto"], p["auto_ci"])] for p in pairs]
    return table(["So sánh", "Nhóm", gold_label, auto_label], body, left=2)


def render_agreement(*, js: Mapping[str, Sequence[Judged]], rows: Sequence[dict[str, Any]],
                     ranking: Sequence[Mapping[str, Any]], directions: Sequence[Mapping[str, Any]],
                     fingerprint: str) -> str:
    n_pairs = len({(r["id"], r["akey"]) for r in rows if r["akey"]})
    L = ["# M6a — Độ khớp của chỉ số tự động với điểm chatbot", "",
         "Sinh bởi `scripts/m6a_auto_score.py --eval test`: đọc lại câu trả lời đã lưu và điểm đã chấm của M6 "
         f"(`docs/results/m6_grades.csv`, bộ câu `{fingerprint[:16]}…`), **không chạy model**. Điểm M6 chỉ dùng để "
         "chọn ngưỡng và kiểm chỉ số, không dùng để chọn prompt hay cấu hình. Định nghĩa: `src/eval/auto_metrics.py`; "
         "cách dùng và hạn chế: `docs/design-decisions.md` mục 11.1.", "",
         f"Ngưỡng bigram coverage: chống nhiễu ≥ {NOISE_MIN:.2f}, ý chính ≥ {KEY_POINT_MIN:.2f}. "
         f"{n_pairs} cặp (câu, câu trả lời) khác nhau; tích hợp tính trên từng ý chính, bỏ câu từ chối.", "",
         "## 1. Độ khớp từng câu / từng ý", ""]
    body = []
    for g in GROUPS:
        for name, sel in [(GROUP_LABELS[g], js[g]),
                          *((f"– `{s.name}`", [j for j in js[g] if j.subtype == s.name]) for s in SUBTYPES
                            if s.group == g)]:
            if not sel:
                continue
            a = agreement(sel, GROUP_THRESHOLD[g])
            body.append([name, a["n"], num(a["gold_rate"]), num(a["accuracy"]), num(a["kappa"]),
                         num(a["precision"]), num(a["recall"])])
    L += table(["Nhóm / loại con", "n", "tỉ lệ đúng (chatbot)", "accuracy", "kappa", "precision", "recall"], body)
    seen, uniq = set(), []
    for r in rows:
        if r["group"] == "integration" and not r["refused"] and r["akey"] and (r["id"], r["akey"]) not in seen:
            seen.add((r["id"], r["akey"]))
            uniq.append(r)
    per_q = pearson([r["score"] for r in uniq], [r["gold_score"] for r in uniq])
    by_len = pearson([r["n_syllables"] for r in uniq], [r["score"] - r["gold_score"] for r in uniq])
    L += ["", "Đúng = chatbot chấm \"correct\" (chống nhiễu; \"partial\" tính là sai), \"refused\" (từ chối), ý nằm "
          "trong `covered` (tích hợp).", "",
          f"Tích hợp, điểm cả câu (n = {len(uniq)}): Pearson tự động ↔ chatbot {num(per_q)}; Pearson giữa độ dài câu "
          f"trả lời và sai lệch (tự động − chatbot) {num(by_len)} (dương = câu dài được chỉ số chấm rộng hơn).", "",
          "## 2. Chọn ngưỡng", "",
          "Ngưỡng có kappa cao nhất trên lưới 0,15–0,80. \"Bỏ một câu\": chọn ngưỡng trên các câu còn lại rồi chấm "
          "câu bị bỏ, để thấy mức lạc quan do chọn và kiểm trên cùng dữ liệu.", ""]
    L += table(["Ngưỡng", "chống nhiễu: kappa", "accuracy", "ý chính: kappa", "precision", "recall"],
               [[f"{t:.2f}", *(num(x) for x in (n["kappa"], n["accuracy"], k["kappa"], k["precision"], k["recall"]))]
                for t in THRESHOLDS for n, k in [(agreement(js["noise"], t), agreement(js["integration"], t))]])
    L += [""]
    for g in ("noise", "integration"):
        loo = leave_one_question_out(js[g])
        chosen = ", ".join(f"{t:.2f} ({n} lượt)" for t, n in loo["chosen"].items())
        L.append(f"- {GROUP_LABELS[g]}, bỏ một câu: kappa {num(loo['kappa'])}, accuracy {num(loo['accuracy'])}; "
                 f"ngưỡng được chọn: {chosen}.")
    L += ["", "## 3. Thứ hạng các cấu hình M6", "", "Điểm 0–100, lượt 1. Mỗi ô: chatbot / tự động.", ""]
    val = {(r["run"], r["scope"]): r for r in ranking}
    L += table(["Cấu hình", *(GROUP_LABELS[g] for g in GROUPS), "Tất cả"],
               [[f"`{run}`", *(f"{pct(val[(run, s)]['chatbot'])} / {pct(val[(run, s)]['auto'])}"
                              if (run, s) in val else "" for s in (*GROUPS, "all"))] for run in ordered_runs(rows)])
    L += ["", "Spearman giữa hai cách xếp hạng (\"bỏ closedbook\": cấu hình này thấp hẳn nên dễ làm hệ số đẹp lên):", ""]
    body = []
    for s in SCOPES:
        a, b = rank_agreement(ranking, s), rank_agreement(ranking, s, skip=("closedbook",))
        body.append([GROUP_LABELS.get(s, "tất cả" if s == "all" else f"– `{s}`"), a["n"], num(a["spearman"]),
                     num(b["spearman"]), pct(a["mean_diff"], sign=True), pct(a["max_abs_diff"])])
    L += table(["Phạm vi", "số cấu hình", "Spearman", "bỏ closedbook", "lệch trung bình", "lệch lớn nhất"], body)
    gold_clear = [p for p in directions if clear(p["gold_ci"])]
    auto_clear = [p for p in directions if clear(p["auto_ci"])]
    same = lambda ps: sum(p["auto"] * p["gold"] > 0 for p in ps)
    L += ["", "## 4. Hướng của các so sánh ghép cặp", "",
          "Chênh lệch điểm A − B; `*` = CI 95% bootstrap không chứa 0. "
          f"Chatbot thấy khác biệt rõ ở {len(gold_clear)} ô, chỉ số tự động cùng dấu ở {same(gold_clear)} và cũng rõ "
          f"ở {sum(clear(p['auto_ci']) and p['auto'] * p['gold'] > 0 for p in gold_clear)}. Chỉ số tự động thấy khác "
          f"biệt rõ ở {len(auto_clear)} ô, chatbot cùng dấu ở {same(auto_clear)}.", ""]
    L += _direction_table(directions, "tự động", "chatbot")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- (2) mốc trên một bộ eval


def answer_length(rows: Sequence[Mapping[str, Any]], run: str, group: str) -> float | None:
    """Độ dài trung vị (âm tiết) của câu trả lời không từ chối."""
    v = [r["n_syllables"] for r in rows if r["run"] == run and r["group"] == group and r["n_syllables"]]
    return statistics.median(v) if v else None


def render_baseline(*, eval_name: str, title: str, fingerprint: str, rows: Sequence[dict[str, Any]],
                    cells: Mapping[tuple[str, str], Any], runs: Sequence[Mapping[str, Any]],
                    dvf: Sequence[Mapping[str, Any]], sec: Sequence[Mapping[str, Any]],
                    comps: Sequence[Mapping[str, Any]], m6_ranking: Sequence[Mapping[str, Any]],
                    m6_comps: Sequence[Mapping[str, Any]], skipped: Sequence[str]) -> str:
    names = ordered_runs(rows)
    score = lambda run, scope: cells[(run, scope)].mean if (run, scope) in cells else None
    L = [f"# {title}", "",
         f"Sinh bởi `scripts/m6a_auto_score.py --eval {eval_name}` từ các run đã lưu; bộ câu `{fingerprint[:16]}…`. "
         "Điểm 0–100 bằng **chỉ số tự động** (`src/eval/auto_metrics.py`), không phải điểm chatbot: chỉ so các cấu "
         "hình với nhau trên cùng bộ câu. Độ khớp với chatbot: `m6a_metric_agreement.md`. Cấu hình: "
         "`src/eval/matrix.py`; phân tích: `docs/design-decisions.md` mục 11.1.", ""]
    if skipped:
        L += [f"**Chưa chạy đủ câu, không đưa vào bảng:** {', '.join(f'`{s}`' for s in skipped)}.", ""]
    L += ["## 1. Điểm theo nhóm × cấu hình", "",
          "Nhóm từ chối ở chế độ retrieved chỉ gồm câu đối kháng, nên không so được với chế độ given.", ""]
    L += table(["Cấu hình", "Model", "Ngữ cảnh", *(GROUP_LABELS[g] for g in GROUPS), "Tất cả"],
               [[f"`{r}`", MODEL_LABELS[RUN_BY_NAME[r].model], RUN_BY_NAME[r].mode,
                 *(pct(score(r, s)) for s in (*GROUPS, "all"))] for r in names], left=3)
    L += ["", "## 2. Theo loại con", ""]
    L += table(["Cấu hình", *(f"`{s.name}` (n={max(cells[(r, s.name)].n for r in names if (r, s.name) in cells)})"
                              for s in SUBTYPES if any((r, s.name) in cells for r in names))],
               [[f"`{r}`", *(pct(score(r, s.name)) for s in SUBTYPES if any((q, s.name) in cells for q in names))]
                for r in names])
    L += ["", "## 3. Số phụ", "",
          "Độ dài = trung vị số âm tiết của câu trả lời không từ chối (điểm tích hợp dễ tăng theo độ dài, xem mục "
          "11.1). Các cột còn lại là tỉ lệ %.", ""]
    s_by = {s["run"]: s for s in sec}
    L += table(["Cấu hình", "độ dài: chống nhiễu", "độ dài: tích hợp", "từ chối nhầm: chống nhiễu",
                "từ chối nhầm: tích hợp", "dùng bẫy (đối kháng)", "gold trong ngữ cảnh", "ý chính trong ngữ cảnh"],
               [[f"`{r}`", *(num(answer_length(rows, r, g), 0) for g in ("noise", "integration")),
                 *(pct(s_by[r][k]) for k in ("refused_noise", "refused_integration", "trap_used", "gold_in_context",
                                            "kp_in_context"))] for r in names])
    L += ["", "## 4. Bản nháp Writer → bản cuối", ""]
    L += table(["Cấu hình", "Nhóm", "n", "đổi", "tốt hơn", "kém hơn", "nháp", "cuối"],
               [[f"`{d['run']}`", GROUP_LABELS[d["group"]], d["n"], d["changed"], d["better"], d["worse"],
                 pct(d["draft"]), pct(d["final"])] for d in dvf if RUN_BY_NAME[d["run"]].overrides.get(
                     "pipeline.max_rounds") != 0], left=2)
    L += ["", "## 5. Thời gian và trạng thái", ""]
    L += table(["Cấu hình", "câu", "ok", "degraded", "error", "s/câu (TB)", "p90", "lời gọi LLM", "phút chạy"],
               [[f"`{r['run']}`", r["n"], r["ok"], r["degraded"], r["error"], r["latency_mean"], r["latency_p90"],
                 r["llm_calls"], r["wall_min"] if r["wall_min"] is not None else ""] for r in runs])
    if m6_ranking:
        m6 = {(r["run"], r["scope"]): r for r in m6_ranking}
        L += ["", "## 6. So với M6 trên test", "",
              "Mỗi ô: tự động trên bộ này / tự động trên test / chatbot trên test. Hai bộ khác câu hỏi nên chỉ so "
              "hướng, không so giá trị.", ""]
        L += table(["Cấu hình", *(GROUP_LABELS[g] for g in GROUPS), "Tất cả"],
                   [[f"`{r}`", *(" / ".join(pct(x) for x in (score(r, s), m6[(r, s)]["auto"], m6[(r, s)]["chatbot"]))
                                if score(r, s) is not None and (r, s) in m6 else "" for s in (*GROUPS, "all"))]
                    for r in names])
    pairs = paired_directions(comps, m6_comps)
    if pairs:
        L += ["", "Chênh lệch A − B; `*` = CI 95% bootstrap ghép cặp không chứa 0:", ""]
        L += _direction_table(pairs, "tự động, bộ này", "chatbot, test")
    return "\n".join(L) + "\n"
