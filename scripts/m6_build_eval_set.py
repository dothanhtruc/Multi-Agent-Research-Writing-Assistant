"""Dựng bộ eval M6 từ data/processed/vietnamese_rag (docs/design-decisions.md mục 10). Không gọi LLM.

    python scripts/m6_build_eval_set.py                # bộ test 100 câu
    python scripts/m6_build_eval_set.py --check        # dựng lại bộ test, so với file đã commit; không ghi gì
    python scripts/m6_build_eval_set.py --eval val     # bộ val nhỏ (3 câu mỗi loại con) để chạy thử đường đi
    python scripts/m6_build_eval_set.py --eval dev     # bộ dev 100 câu từ split val (M6a, mục 11.1); có --check

Bộ test ghi:
    docs/results/m6_eval_set.json       bộ câu + nhãn + fingerprint (commit; không có text passages)
    docs/results/m6_label_review.md     số câu, câu bị loại tay, bảng 100 câu, mẫu 15 câu đủ ngữ cảnh (commit;
                                        phần ghi chú viết tay sau marker được giữ nguyên khi dựng lại)
    outputs/m6/inputs/{given,retrieved,closedbook}.jsonl + meta.json   input cho scripts/run_pipeline.py --input
Bộ val ghi cùng các file đó vào outputs/m6/val/ và không áp danh sách loại tay (chưa ai kiểm nhãn val).
Bộ dev: cùng quy tắc, seed và số câu với bộ test, danh sách loại tay riêng (EXCLUDED_DEV); ghi
docs/results/m6a_dev_set.json, m6a_label_review.md và outputs/m6/dev/inputs/.
"""

from __future__ import annotations

import argparse
import json
import sys

from core.config import load_config
from data import load_vietnamese_rag
from data.store import read_meta
from eval.eval_set import SUBTYPES, eval_set_doc, fingerprint, load_eval_set, select_items, write_mode_inputs
from eval.label_review import read_notes, render_label_review
from eval.layout import EVAL_NAMES, layout
from eval.review import EXCLUDED, EXCLUDED_DEV

VAL_PER_SUBTYPE = 3


def build(eval_name: str, cfg):
    lay = layout(eval_name, cfg)
    records = load_vietnamese_rag(lay.split, cfg=cfg)
    if eval_name == "test":
        counts, excluded = None, EXCLUDED
    elif eval_name == "dev":
        counts, excluded = None, EXCLUDED_DEV
    else:
        counts, excluded = {st.name: VAL_PER_SUBTYPE for st in SUBTYPES}, {}
    items, stats = select_items(records, cfg, counts=counts, excluded=excluded)
    revision = read_meta("vietnamese_rag", cfg).get("revision")
    doc = eval_set_doc(items, stats, split=lay.split, seed=cfg.seed, cfg=cfg, excluded=excluded, revision=revision)
    return lay, {r.id: r for r in records}, items, doc


def check(eval_name: str, cfg) -> int:
    lay, _, items, doc = build(eval_name, cfg)
    if not lay.eval_set.exists():
        print(f"chưa có {lay.eval_set}: chạy script không có --check trước", file=sys.stderr)
        return 1
    saved_doc, saved_items = load_eval_set(lay.eval_set)
    ok = saved_doc["fingerprint"] == doc["fingerprint"]
    print(f"fingerprint dựng lại {doc['fingerprint'][:16]}… / đã lưu {saved_doc['fingerprint'][:16]}… → "
          f"{'KHỚP' if ok else 'KHÁC'}")
    if not ok:
        old, new = {it.id: it for it in saved_items}, {it.id: it for it in items}
        print(f"  chỉ có trong file đã lưu: {sorted(set(old) - set(new))}")
        print(f"  chỉ có khi dựng lại:      {sorted(set(new) - set(old))}")
        print(f"  cùng id, khác nội dung:  {sorted(i for i in set(old) & set(new) if old[i] != new[i])}")
    meta = lay.inputs_dir / "meta.json"
    if meta.exists():
        fp = json.loads(meta.read_text(encoding="utf-8")).get("eval_fingerprint")
        print(f"inputs ({meta.parent}): {'khớp' if fp == doc['fingerprint'] else 'KHÁC — chạy lại script để ghi lại'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", choices=EVAL_NAMES, default="test")
    ap.add_argument("--check", action="store_true", help="chỉ dựng lại bộ câu và so fingerprint với file đã lưu")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.check:
        return check(args.eval, cfg)

    lay, records, items, doc = build(args.eval, cfg)
    assert doc["fingerprint"] == fingerprint(items)
    lay.eval_set.parent.mkdir(parents=True, exist_ok=True)
    lay.eval_set.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    review = lay.report_dir / f"{lay.report_prefix}label_review.md"
    review.parent.mkdir(parents=True, exist_ok=True)
    review.write_text(render_label_review(doc, items, records, notes=read_notes(review), eval_name=args.eval), encoding="utf-8",
                      newline="\n")
    counts = write_mode_inputs(items, records, lay.split, lay.inputs_dir, doc["fingerprint"])

    print(f"bộ {args.eval}: {len(items)} câu, fingerprint {doc['fingerprint'][:16]}…")
    for name, s in doc["subtypes"].items():
        print(f"  {name:22s} chọn {s['n']:3d} | ứng viên {s['candidates']:4d}, đoạn gốc khác nhau "
              f"{s['distinct_groups']:4d}, loại tay {s['excluded_seen']:2d}, trùng đoạn {s['skipped_used']:2d}")
    print(f"  input: " + ", ".join(f"{m} {n}" for m, n in counts.items()) + f" → {lay.inputs_dir}")
    print(f"  ghi {lay.eval_set}\n  ghi {review}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
