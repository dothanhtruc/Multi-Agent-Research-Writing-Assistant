"""Giai đoạn 2 của M6, phần tổng hợp: kết quả run + điểm đã nhập → bảng cho báo cáo. Không gọi LLM.

    python scripts/m6_report.py --eval test     # → docs/results/m6_grades.csv, m6_runs.csv, m6_results.csv, m6_comparisons.csv, m6_summary.md
    python scripts/m6_report.py --eval val      # → outputs/m6/val/report/

Chạy được cả khi chưa chấm xong (ô thiếu điểm ghi "chưa đủ điểm"). Định nghĩa từng số: src/eval/report.py.
"""

from __future__ import annotations

import argparse
import sys

from core.config import load_config
from eval.eval_set import load_eval_set
from eval.grading import collect, discover_runs, load_gradebook
from eval.layout import layout
from eval.report import (GRADE_FIELDS, aggregate, build_rows, comparisons, draft_vs_final, failure_table, load_index,
                         render_summary, result_rows, run_rows, secondary, sensitivity, write_csv)
from eval.review import FLAGGED_POST_HOC


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", choices=("test", "val"), required=True)
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    lay = layout(args.eval, cfg)
    doc, item_list = load_eval_set(lay.eval_set)
    items = {it.id: it for it in item_list}

    runs = discover_runs(lay)
    if not runs:
        print(f"chưa có run nào ({lay.runs_root}/{lay.run_prefix}-*)")
        return 1
    answers, refs = collect(runs, items)
    book = load_gradebook(lay)
    rows = build_rows(refs, items, book)
    cells = aggregate(rows)
    n_ungraded = sum(k not in book.primary for k in answers)

    lay.report_dir.mkdir(parents=True, exist_ok=True)
    p = lay.report_dir / lay.report_prefix
    runs_tbl = run_rows(rows, load_index(lay), lay.run_prefix)
    comps = comparisons(rows, cfg.seed)
    write_csv(p.with_name(p.name + "grades.csv"), rows, GRADE_FIELDS)
    write_csv(p.with_name(p.name + "runs.csv"), runs_tbl)
    write_csv(p.with_name(p.name + "results.csv"), result_rows(cells))
    write_csv(p.with_name(p.name + "comparisons.csv"), comps)
    summary = render_summary(lay=lay, doc=doc, rows=rows, cells=cells, comps=comps, dvf=draft_vs_final(rows),
                             fails=failure_table(rows), runs=runs_tbl, sec=secondary(rows), book=book,
                             n_answers=len(answers), n_ungraded=n_ungraded,
                             sens=sensitivity(rows, FLAGGED_POST_HOC, cfg.seed) if args.eval == "test" else None)
    out = p.with_name(p.name + "summary.md")
    out.write_text(summary, encoding="utf-8", newline="\n")
    print(f"{len(runs)} run, {len(rows)} dòng kết quả, {len(answers)} câu trả lời khác nhau, chưa có điểm {n_ungraded}")
    print(f"→ {out.parent}/{lay.report_prefix}{{grades,runs,results,comparisons}}.csv, {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
