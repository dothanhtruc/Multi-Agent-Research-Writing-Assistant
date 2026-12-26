"""M6b: chấm các phương án trên bộ dev bằng chỉ số tự động, áp tiêu chí đã khai báo, xuất bảng.

    python scripts/m6b_report.py      # → docs/results/m6b_dev_results.md, m6b_dev_{scores,runs,comparisons}.csv

Chỉ đọc outputs/runs/m6dev-v*; không gọi LLM, không đọc kết quả test. Tiêu chí: src/eval/m6b.py.
"""

from __future__ import annotations

import sys

from core.config import load_config
from eval import auto_metrics as am
from eval import m6b
from eval.auto_report import num, pct, table
from eval.eval_set import GROUP_LABELS, GROUPS, SUBTYPES, load_eval_set
from eval.grading import collect, discover_runs
from eval.layout import layout
from eval.matrix import M6B_RUNS, M6B_STEPS, RUN_BY_NAME
from eval.report import draft_vs_final, load_index, run_rows, secondary, write_csv

PROMPTS = ("v1", "v2", "v3", "v4")  # đơn giản → phức tạp
SCORE_FIELDS = ["run", "id", "group", "subtype", "status", "stop_reason", "refused", "score", "covered", "coverage",
                "draft_score", "n_syllables", "copied", "trap_used", "hidden_leak", "n_cited", "gold_in_context",
                "kp_in_context", "latency_s", "llm_calls", "prompt_tokens", "output_tokens", "akey", "dkey"]
MODES = {"retrieved": 84, "given": 100}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    lay = layout("dev", cfg)
    doc, item_list = load_eval_set(lay.eval_set)
    items = {it.id: it for it in item_list}
    old = [RUN_BY_NAME["rag1"], RUN_BY_NAME["rag1-given"]]
    _, refs = collect(discover_runs(lay, (*old, *M6B_RUNS)), items)
    count: dict[str, int] = {}
    for r in refs:
        count[r.run] = count.get(r.run, 0) + 1
    done = {k for k, n in count.items() if n == MODES[RUN_BY_NAME[k].mode]}
    if set(count) - done:
        print(f"bỏ qua run chưa đủ câu: {sorted(set(count) - done)}")
    refs = [r for r in refs if r.run in done]
    rows = am.auto_rows(refs, items)
    for ref, row in zip(refs, rows):
        final = ref.result.final
        row["copied"] = round(m6b.copied_context(final.text, [p.text for p in ref.result.passages]), 4) \
            if final and not final.refused else 0.0
    rag1 = [r for r in rows if r["run"] in ("rag1", "rag1-given")]
    rows = [r for r in rows if r["run"] not in ("rag1", "rag1-given")]
    present = [s.name for s in M6B_RUNS if s.name in {r["run"] for r in rows}]
    variants = list(dict.fromkeys(m6b.split_run(n)[0] for n in present))
    specs = {m6b.split_run(s.name)[0]: s for s in M6B_RUNS}

    prompts = [v for v in PROMPTS if v in variants and f"{v}-given" in present and v in present]
    chosen, log = m6b.choose_prompt(rows, prompts) if prompts else ("v0", [])
    log = ["Chọn prompt: " + log[0], *log[1:]] if log else []
    current = chosen
    for cand, base, rounds in M6B_STEPS:
        if cand not in variants:
            continue
        if base != current:
            raise SystemExit(f"{cand} được khai báo so với {base}, nhưng cấu hình đang giữ là {current}")
        ok, why = m6b.accept_step(rows, cand, base, rounds=rounds)
        log.append(why)
        current = cand if ok else base

    pairs = [(v, "v0") for v in variants if v != "v0"] + [(c, b) for c, b, _ in M6B_STEPS if c in variants and b != "v0"]
    comps = [m6b.compare(rows, a, b, seed=cfg.seed) for a, b in pairs]

    L = ["# M6b — So phương án prompt Writer và cấu hình trên bộ dev", "",
         f"Sinh bởi `scripts/m6b_report.py`; bộ câu dev `{doc['fingerprint'][:16]}…`, 1 lượt mỗi phương án, chỉ số tự động "
         "(`src/eval/auto_metrics.py`), điểm 0–100. Không dùng bộ test. Phân tích: `docs/design-decisions.md` mục 11.2.", "",
         "## 1. Phương án", ""]
    L += [f"- `{v}`: {specs[v].description}" for v in variants]
    L += ["", "## 2. Điểm theo nhóm", "",
          "Nhóm từ chối ở retrieved chỉ gồm câu đối kháng.", ""]
    scopes = ("all", *GROUPS, *(s.name for s in SUBTYPES if s.name != "integration_expert"))
    heads = ["Tất cả", *(GROUP_LABELS[g] for g in GROUPS), *(f"`{s}`" for s in scopes[4:])]
    body = []
    for mode in MODES:
        for n in present:
            if RUN_BY_NAME[n].mode == mode:
                g = m6b.group_scores(rows, n)
                body.append([f"`{n}`", *(pct(g.get(s)) for s in scopes)])
    L += table(["Run", *heads], body)
    L += ["", "## 3. So sánh ghép cặp và điều kiện loại", "",
          "Điểm = trung bình các chế độ chung. CI 95%: bootstrap trên câu hỏi. `*` = CI không chứa 0. Latency = s/câu so "
          "với `v0`. Nháp giống = số câu Writer viết y hệt bên kia.", ""]
    L += table(["So sánh", "Chế độ", "Điểm", "Chênh lệch", "CI 95%", "Chống nhiễu", "Latency", "Nháp giống"],
               [[f"`{x.cand}` − `{x.base}`", " + ".join(x.modes), pct(x.score_cand),
                 pct(x.gain, True) + (" *" if x.lo > 0 or x.hi < 0 else ""),
                 f"[{pct(x.lo, True)}; {pct(x.hi, True)}]", pct(x.noise_diff, True), f"{x.latency_ratio:.2f}×",
                 f"{x.same_drafts}/{x.n}"] for x in comps], left=2)
    L += ["", "## 4. Áp tiêu chí", "",
          f"Loại nếu chống nhiễu giảm quá {m6b.NOISE_DROP_MAX * 100:.0f} điểm hoặc latency quá {m6b.LATENCY_MAX:.0f}× `v0`; "
          f"hơn dưới {m6b.MIN_GAIN * 100:.0f} điểm thì giữ bản đơn giản hơn; vòng Critic–Editor cần "
          f"≥ {m6b.MIN_GAIN_ROUNDS * 100:.0f} điểm, không tính latency.", ""]
    L += [f"- {x}" for x in log] + ["", f"**Cấu hình được chọn: `{current}`**", ""]

    sec = {s["run"]: s for s in secondary(rows)}
    med = lambda n, g, k: m6b.statistics.median([r[k] for r in rows if r["run"] == n and r["group"] == g
                                                 and not r["refused"]] or [0])
    L += ["## 5. Số phụ", "",
          "Độ dài = trung vị số âm tiết (câu không từ chối). Chép = trung vị tỉ lệ bigram của toàn bộ ngữ cảnh có trong câu "
          "trả lời. Các cột còn lại là %.", ""]
    L += table(["Run", "dài: chống nhiễu", "dài: tích hợp", "chép: tích hợp", "từ chối nhầm: chống nhiễu",
                "từ chối nhầm: tích hợp", "dùng bẫy", "có trích dẫn", "ý chính trong ngữ cảnh"],
               [[f"`{n}`", f"{med(n, 'noise', 'n_syllables'):.0f}", f"{med(n, 'integration', 'n_syllables'):.0f}",
                 pct(med(n, "integration", "copied")), pct(sec[n]["refused_noise"]), pct(sec[n]["refused_integration"]),
                 pct(sec[n]["trap_used"]), pct(sec[n]["cited_any"]), pct(sec[n]["kp_in_context"])] for n in present])
    dvf = [d for d in draft_vs_final(rows) if RUN_BY_NAME[d["run"]].overrides.get("pipeline.max_rounds") != 0]
    if dvf:
        L += ["", "Bản nháp Writer → bản cuối (phương án có vòng Critic–Editor):", ""]
        L += table(["Run", "Nhóm", "n", "đổi", "tốt hơn", "kém hơn", "nháp", "cuối"],
                   [[f"`{d['run']}`", GROUP_LABELS[d["group"]], d["n"], d["changed"], d["better"], d["worse"],
                     pct(d["draft"]), pct(d["final"])] for d in dvf], left=2)
    runs = run_rows(rows, load_index(lay), lay.run_prefix)
    L += ["", "## 6. Chi phí và trạng thái", ""]
    L += table(["Run", "câu", "ok/degraded/error", "s/câu", "p90", "lời gọi LLM", "token vào", "token ra", "phút"],
               [[f"`{r['run']}`", r["n"], f"{r['ok']}/{r['degraded']}/{r['error']}", num(r["latency_mean"]),
                 num(r["latency_p90"]), r["llm_calls"], r["prompt_tokens"], r["output_tokens"], r["wall_min"] or ""]
                for r in runs])
    key = {(r["run"], r["id"]): r["akey"] for r in rag1}
    same = [key[(o, r["id"])] == r["akey"] for o, n in (("rag1", "v0"), ("rag1-given", "v0-given"))
            for r in rows if r["run"] == n and (o, r["id"]) in key]
    if same:
        L += ["", f"`v0` là `rag1`/`rag1-given` của M6a chạy lại: {sum(same)}/{len(same)} câu trả lời giống hệt từng chữ."]

    out = lay.report_dir
    write_csv(out / "m6b_dev_scores.csv", [{k: r[k] for k in SCORE_FIELDS} for r in rows])
    write_csv(out / "m6b_dev_runs.csv", runs)
    write_csv(out / "m6b_dev_comparisons.csv", [
        {"cand": x.cand, "base": x.base, "modes": "+".join(x.modes), "score_cand": round(x.score_cand, 4),
         "score_base": round(x.score_base, 4), "gain": round(x.gain, 4), "ci_lo": round(x.lo, 4),
         "ci_hi": round(x.hi, 4), "noise_diff": round(x.noise_diff, 4), "latency_ratio": round(x.latency_ratio, 3),
         "same_drafts": x.same_drafts, "n": x.n} for x in comps])
    (out / "m6b_dev_results.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
