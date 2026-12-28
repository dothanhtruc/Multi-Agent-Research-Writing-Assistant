"""M6c: so ba model (L trước, R sau fine-tune RAG, F fine-tune vi-alpaca) trên bộ dev, áp tiêu chí đã khai báo.

    python scripts/m6c_report.py      # → docs/results/m6c_dev_results.md, m6c_dev_{scores,runs,comparisons}.csv

Chỉ đọc outputs/runs/m6dev-w-*; không gọi LLM, không đọc kết quả test. Tiêu chí: src/eval/m6c.py.
"""

from __future__ import annotations

import statistics
import sys

from core.config import load_config
from eval import auto_metrics as am
from eval import m6b, m6c
from eval.auto_report import num, pct, table
from eval.eval_set import GROUP_LABELS, GROUPS, SUBTYPES, load_eval_set
from eval.grading import collect, discover_runs
from eval.layout import layout
from eval.matrix import M6C_RUNS, MODEL_LABELS, RUN_BY_NAME
from eval.report import load_index, run_rows, secondary, write_csv
from training.rag_sft.targets import source_passage_id

SCORE_FIELDS = ["run", "id", "group", "subtype", "status", "stop_reason", "refused", "score", "covered", "coverage",
                "n_syllables", "copied", "copy_all", "n_irrelevant", "copied_irrelevant", "trap_used", "hidden_leak", "n_cited", "cites_gold", "kp_cited", "gold_in_context",
                "kp_in_context", "latency_s", "prompt_tokens", "output_tokens", "akey"]
MODES = {"given": 100, "retrieved": 84}
PAIRS = ((m6c.CANDIDATE, m6c.BASE), ("w-ft", m6c.BASE), (m6c.CANDIDATE, "w-ft"))


def flips(rows: list[dict], cand: str, base: str) -> list[list]:
    """Số câu đổi điểm khi chuyển base → cand, theo chế độ và nhóm."""
    vs, out = m6b.by_variant(rows), []
    for mode in MODES:
        c, b = vs[cand][mode], vs[base][mode]
        for g in GROUPS:
            d = [c[i]["score"] - b[i]["score"] for i in c if c[i]["group"] == g]
            out.append([mode, GROUP_LABELS[g], len(d), sum(x > 1e-9 for x in d), sum(x < -1e-9 for x in d)])
    return out


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    lay = layout("dev", cfg)
    doc, item_list = load_eval_set(lay.eval_set)
    items = {it.id: it for it in item_list}
    _, refs = collect(discover_runs(lay, M6C_RUNS), items)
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
        texts = [p.text for p in ref.result.passages]
        row["copy_all"] = m6c.copy_all_score(items[ref.qid], texts) if row["group"] == "integration" else None
        gold = set(items[ref.qid].gold_ids)
        dup = m6c.copied_passages(final.text if final else "", texts)
        row["n_irrelevant"] = sum(source_passage_id(p) not in gold for p in ref.result.passages)
        row["copied_irrelevant"] = sum(d for d, p in zip(dup, ref.result.passages) if source_passage_id(p) not in gold)
        row["copied"] = round(m6b.copied_context(final.text, texts), 4) \
            if final and not final.refused else 0.0
    present = [r.name for m in MODES for r in M6C_RUNS if r.name in done and r.mode == m]
    models = {m6b.split_run(n)[0] for n in present}
    ok, criteria, _ = m6c.decide(rows, seed=cfg.seed)
    comps = [m6b.compare(rows, a, b, seed=cfg.seed, latency_base=b) for a, b in PAIRS if {a, b} <= models]
    label = lambda n: MODEL_LABELS[RUN_BY_NAME[n].model]

    L = ["# M6c — Model fine-tune trên dữ liệu dạng RAG, so trên bộ dev", "",
         f"Sinh bởi `scripts/m6c_report.py`; bộ câu dev `{doc['fingerprint'][:16]}…`, cấu hình M6b (chỉ Writer, prompt "
         "`writer` v4), 1 lượt, chỉ số tự động (`src/eval/auto_metrics.py`), điểm 0–100. Không dùng bộ test. Phân tích: "
         "`docs/design-decisions.md` mục 11.3.", "",
         "## 1. Áp tiêu chí khai báo trước", "",
         "R so với L, trung bình hai chế độ given và retrieved. Dùng R cho M6d chỉ khi đạt mọi dòng.", ""]
    L += table(["Tiêu chí", "Cần", "Đo được", "Kết quả"],
               [[c.text, c.limit, pct(c.value, "nhầm" not in c.text), "đạt" if c.passed else "**không đạt**"] for c in criteria])
    L += ["", f"**{'Đạt: dùng R cho M6d' if ok else 'Không đạt: chưa dùng R cho M6d'}**", "",
          "## 2. Điểm theo nhóm", "", "Nhóm từ chối ở retrieved chỉ gồm câu đối kháng.", ""]
    scopes = ("all", *GROUPS, *(s.name for s in SUBTYPES if s.name != "integration_expert"))
    body = []
    for n in present:
        g = m6b.group_scores(rows, n)
        body.append([label(n), RUN_BY_NAME[n].mode, *(pct(g.get(s)) for s in scopes)])
    L += table(["Model", "Ngữ cảnh", "Tất cả", *(GROUP_LABELS[g] for g in GROUPS), *(f"`{s}`" for s in scopes[4:])],
               body, left=2)
    L += ["", "## 3. So sánh ghép cặp", "",
          "Trung bình hai chế độ. CI 95%: bootstrap trên câu hỏi; `*` = CI không chứa 0.", ""]
    L += table(["So sánh", "Điểm", "Chênh lệch", "CI 95%", "Chống nhiễu", "Latency"],
               [[f"{label(x.cand)} − {label(x.base)}", pct(x.score_cand),
                 pct(x.gain, True) + (" *" if x.lo > 0 or x.hi < 0 else ""), f"[{pct(x.lo, True)}; {pct(x.hi, True)}]",
                 pct(x.noise_diff, True), f"{x.latency_ratio:.2f}×"] for x in comps])
    L += ["", "Số câu đổi điểm khi chuyển L → R:", ""]
    L += table(["Ngữ cảnh", "Nhóm", "n", "tốt hơn", "kém hơn"], flips(rows, m6c.CANDIDATE, m6c.BASE), left=2)

    sec = {s["run"]: s for s in secondary(rows)}
    med = lambda n, g, k: statistics.median([r[k] for r in rows if r["run"] == n and r["group"] == g
                                             and not r["refused"]] or [0])
    L += ["", "## 4. Từ chối, trích dẫn, độ dài", "",
          "Mọi cột là %, trừ độ dài (trung vị số âm tiết của câu không từ chối). Từ chối đúng = tỉ lệ từ chối ở nhóm từ chối. "
          "Trích đúng gold: nhóm chống nhiễu. Chép = trung vị tỉ lệ bigram của ngữ cảnh có trong câu trả lời.", ""]
    L += table(["Model", "Ngữ cảnh", "từ chối đúng", "từ chối nhầm: chống nhiễu", "từ chối nhầm: tích hợp", "dùng bẫy",
                "có trích dẫn", "trích đúng gold", "dài: chống nhiễu", "dài: tích hợp", "chép: tích hợp"],
               [[label(n), RUN_BY_NAME[n].mode, pct(sec[n]["refused_refusal"]), pct(sec[n]["refused_noise"]),
                 pct(sec[n]["refused_integration"]), pct(sec[n]["trap_used"]), pct(sec[n]["cited_any"]),
                 pct(sec[n]["cites_gold"]), f"{med(n, 'noise', 'n_syllables'):.0f}",
                 f"{med(n, 'integration', 'n_syllables'):.0f}", pct(med(n, "integration", "copied"))] for n in present], left=2)
    mean = lambda v: statistics.fmean(v) if (v := list(v)) else None
    body = []
    for n in present:
        rs = [r for r in rows if r["run"] == n]
        integ = [r for r in rs if r["group"] == "integration"]
        irr = sum(r["n_irrelevant"] for r in integ)
        body.append([label(n), RUN_BY_NAME[n].mode, pct(mean(r["score"] for r in integ)),
                     pct(mean(r["copy_all"] for r in integ)), pct(mean(r["copied"] >= 0.9 for r in integ)),
                     f"{sum(r['copied_irrelevant'] for r in integ)}/{irr}" if irr else "",
                     pct(mean(r["score"] for r in rs if r["group"] != "integration"))])
    L += ["", "## 5. Điểm tích hợp có đo được tổng hợp không", "",
          "Phân tích thêm **sau** khi có kết quả, không tham gia tiêu chí. Mốc chép hết = điểm khi ghép nguyên văn mọi tài "
          "liệu, không dùng LLM. Câu chép ≥ 90% = câu trả lời chứa ít nhất 90% bigram của ngữ cảnh. Đoạn thừa = đoạn không "
          "thuộc câu hỏi, tính là bị chép khi ≥ 90% bigram của nó có trong câu trả lời.", ""]
    L += table(["Model", "Ngữ cảnh", "điểm tích hợp", "mốc chép hết", "câu chép ≥ 90%", "đoạn thừa bị chép",
                "điểm hai nhóm còn lại"], body, left=2)
    runs = run_rows(rows, load_index(lay), lay.run_prefix)
    L += ["", "## 6. Chi phí và trạng thái", ""]
    L += table(["Run", "câu", "ok/degraded/error", "s/câu", "p90", "token vào", "token ra", "phút"],
               [[f"`{r['run']}`", r["n"], f"{r['ok']}/{r['degraded']}/{r['error']}", num(r["latency_mean"]),
                 num(r["latency_p90"]), r["prompt_tokens"], r["output_tokens"], r["wall_min"] or ""] for r in runs])

    out = lay.report_dir
    write_csv(out / "m6c_dev_scores.csv", [{k: r[k] for k in SCORE_FIELDS} for r in rows])
    write_csv(out / "m6c_dev_runs.csv", runs)
    write_csv(out / "m6c_dev_comparisons.csv", [
        {"cand": x.cand, "base": x.base, "score_cand": round(x.score_cand, 4), "score_base": round(x.score_base, 4),
         "gain": round(x.gain, 4), "ci_lo": round(x.lo, 4), "ci_hi": round(x.hi, 4), "noise_diff": round(x.noise_diff, 4),
         "latency_ratio": round(x.latency_ratio, 3), "n": x.n} for x in comps])
    (out / "m6c_dev_results.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
