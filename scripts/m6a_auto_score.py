"""M6a: chấm các run đã lưu bằng chỉ số tự động (src/eval/auto_metrics.py). Không gọi LLM, không chạy model.

    python scripts/m6a_auto_score.py --eval test   # độ khớp với điểm chatbot M6 → docs/results/m6a_metric_agreement.{md,csv}
    python scripts/m6a_auto_score.py --eval dev    # mốc trên dev → docs/results/m6a_dev_baseline.md, m6a_dev_*.csv
    python scripts/m6a_auto_score.py --eval val    # kiểm đường đi → outputs/m6/val/report/

--eval test chỉ đọc lại câu trả lời và điểm đã có của M6 để kiểm chỉ số; không ghi đè bảng m6_* nào.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from core.config import load_config
from eval import auto_metrics as am
from eval import auto_report as ar
from eval.eval_set import load_eval_set
from eval.grading import collect, discover_runs
from eval.layout import EVAL_NAMES, layout
from eval.matrix import RUN_BY_NAME
from eval.report import (aggregate, comparisons, draft_vs_final, load_index, result_rows, run_rows, secondary,
                         write_csv)

SCORE_FIELDS = ["run", "rep", "id", "group", "subtype", "status", "stop_reason", "refused", "score", "covered",
                "coverage", "draft_score", "n_syllables", "trap_used", "hidden_leak", "gold_in_context",
                "kp_in_context", "latency_s", "llm_calls", "akey"]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"→ {path}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", choices=EVAL_NAMES, required=True)
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    lay = layout(args.eval, cfg)
    doc, item_list = load_eval_set(lay.eval_set)
    items = {it.id: it for it in item_list}
    results = layout("test", cfg).report_dir

    _, refs = collect(discover_runs(lay), items)
    expected = {m: sum(m in it.modes for it in item_list) for m in ("given", "retrieved", "closedbook")}
    count: dict[tuple[str, int], int] = {}
    for r in refs:
        count[(r.run, r.rep)] = count.get((r.run, r.rep), 0) + 1
    partial = {k for k, n in count.items() if n < expected[RUN_BY_NAME[k[0]].mode]}
    refs = [r for r in refs if (r.run, r.rep) not in partial]
    skipped = [lay.run_name(*k) for k in sorted(partial)]
    if skipped:
        print(f"bỏ qua run chưa đủ câu: {', '.join(skipped)}")
    if not refs:
        print(f"chưa có run nào đủ câu ({lay.runs_root}/{lay.run_prefix}-*)")
        return 1
    rows = am.auto_rows(refs, items)
    comps = comparisons(rows, cfg.seed)
    lay.report_dir.mkdir(parents=True, exist_ok=True)

    if args.eval == "test":
        rows = am.attach_grades(rows, read_csv(results / "m6_grades.csv"))
        ranking = ar.ranking_rows(rows)
        write_csv(results / "m6a_metric_agreement.csv", ranking)
        write_text(results / "m6a_metric_agreement.md", ar.render_agreement(
            js=am.judged(rows, refs, items), rows=rows, ranking=ranking,
            directions=ar.paired_directions(comps, read_csv(results / "m6_comparisons.csv")),
            fingerprint=doc["fingerprint"]))
        return 0

    base = lay.report_dir / ("m6a_dev_" if args.eval == "dev" else "m6val_auto_")
    out = lambda name: base.with_name(base.name + name)
    cells, runs = aggregate(rows), run_rows(rows, load_index(lay), lay.run_prefix)
    write_csv(out("scores.csv"), [{k: r[k] for k in SCORE_FIELDS} for r in rows])
    write_csv(out("results.csv"), result_rows(cells))
    write_csv(out("runs.csv"), runs)
    if comps:
        write_csv(out("comparisons.csv"), comps)
    ranking = [{**r, "auto": float(r["auto"]), "chatbot": float(r["chatbot"])}
               for r in read_csv(results / "m6a_metric_agreement.csv")]
    write_text(out("baseline.md"), ar.render_baseline(
        eval_name=args.eval, title=f"M6a — Mốc trên bộ {args.eval} (chỉ số tự động)", fingerprint=doc["fingerprint"],
        rows=rows, cells=cells, runs=runs, dvf=draft_vs_final(rows), sec=secondary(rows), comps=comps,
        m6_ranking=ranking, m6_comps=read_csv(results / "m6_comparisons.csv"), skipped=skipped))
    print(f"{len(runs)} run, {len(rows)} dòng, error {sum(r['error'] for r in runs)}, "
          f"degraded {sum(r['degraded'] for r in runs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
