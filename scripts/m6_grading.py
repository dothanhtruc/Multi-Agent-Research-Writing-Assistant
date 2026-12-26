"""Giai đoạn 2 của M6, phần chấm: xuất gói chấm cho chatbot ngoài, nhập điểm trả về, xem trạng thái.
Không gọi LLM nào. Chi tiết và thang chấm: src/eval/grading.py, docs/results/m6_grading_rubric.md.

    python scripts/m6_grading.py export --eval test            # → outputs/m6/grading/packets/pNNN.md
    python scripts/m6_grading.py import --eval test outputs/m6/grading/returned/p001.jsonl --grader "<tên chatbot>"
    python scripts/m6_grading.py status --eval test
    python scripts/m6_grading.py rubric                        # ghi docs/results/m6_grading_rubric.md

Cách chấm: mở một gói pNNN.md, dán TOÀN BỘ nội dung vào chatbot (mỗi gói một cuộc trò chuyện mới), lưu khối
```jsonl chatbot trả về thành file (vd. outputs/m6/grading/returned/pNNN.jsonl), rồi chạy import. File lỗi định dạng
thì không ghi gì và in danh sách lỗi: sửa file hoặc nhờ chatbot trả lại.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from core.config import PROJECT_ROOT, load_config
from eval.eval_set import GROUP_LABELS, GROUPS, load_eval_set
from eval.grading import (HEADER, OUTPUT_FORMAT, PACKET_MAX_CHARS, PACKET_MAX_ITEMS, REPEAT_FRAC, RUBRICS,
                          VERDICT_SCORES, collect, discover_runs, export_packets, import_returned, load_gradebook,
                          packet_status)
from eval.layout import layout

RUBRIC_DOC = PROJECT_ROOT / "docs" / "results" / "m6_grading_rubric.md"


def cmd_export(lay, items, doc, cfg) -> int:
    res = export_packets(lay, items, doc["fingerprint"], cfg.seed)
    print(f"{res.n_answers} câu trả lời khác nhau | {res.n_rule} điền bằng quy tắc (câu từ chối nguyên văn) | "
          f"{res.n_already} đã xuất trước đó | {res.n_new_items} mới + {res.n_repeats} mục lặp lại")
    if not res.new_packets:
        print("không có gói mới")
        return 0
    print(f"{len(res.new_packets)} gói mới trong {lay.grading_dir / 'packets'}: {', '.join(res.new_packets)}")
    return 0


def cmd_import(lay, items, args) -> int:
    text = Path(args.file).read_text(encoding="utf-8")
    try:
        packet, grades = import_returned(lay, items, text, args.grader, replace=args.replace)
    except ValueError as e:
        print(f"LỖI: {e}")
        return 1
    verdicts = {}
    for g in grades:
        verdicts[g.verdict] = verdicts.get(g.verdict, 0) + 1
    print(f"đã nhập gói {packet}: {len(grades)} mục, chấm bởi {args.grader} | {verdicts}")
    return 0


def cmd_status(lay, items) -> int:
    rows = packet_status(lay)
    answers, refs = collect(discover_runs(lay), items)
    book = load_gradebook(lay)
    graded = sum(k in book.primary for k in answers)
    print(f"{len(rows)} gói, {sum(r['graded'] for r in rows)} đã nhập điểm")
    for r in rows:
        print(f"  {r['packet']} {GROUP_LABELS[r['group']]:<26} {r['n']:3d} mục  "
              f"{'đã chấm (' + r['grader'] + ')' if r['graded'] else 'CHƯA CHẤM'}")
    print(f"câu trả lời có điểm: {graded}/{len(answers)} | kết quả run: {len(refs)} dòng | người chấm: {book.graders}")
    missing = [k for k in answers if k not in book.primary]
    if missing:
        print(f"còn {len(missing)} câu trả lời chưa có điểm (chưa xuất gói hoặc gói chưa chấm)")
    return 0


def _vn_int(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def rubric_markdown() -> str:
    lines = [
        "# M6 — Thang chấm cho chatbot ngoài",
        "",
        "Sinh bởi `scripts/m6_grading.py rubric` từ `src/eval/grading.py` (đúng nội dung được dán vào mỗi gói chấm). "
        "Code không chấm bằng LLM: gói chấm được dán tay vào một chatbot mạnh hơn, điểm trả về được nhập và kiểm "
        "bằng `scripts/m6_grading.py import`.",
        "",
        "## Cách đóng gói",
        "",
        "- Chấm câu trả lời cuối của mọi run, và bản nháp Writer khi khác bản cuối (để đo tác dụng của Critic–Editor).",
        "- Câu trả lời giống nhau (cùng câu hỏi, cùng text sau khi bỏ [k], dấu câu, hoa/thường) chỉ chấm một lần.",
        "- Câu từ chối cố định nguyên văn được điền điểm bằng quy tắc (grader = `rule`), không gửi chatbot: nhóm từ "
        "chối → `refused` (1 điểm), nhóm chống nhiễu/tích hợp → `refused` (0 điểm). Run lỗi không có câu trả lời → "
        "`no_answer` (0 điểm).",
        f"- Gói ẩn danh: id `iNNNN`, xáo theo seed, không ghi tên run/model; mỗi gói một nhóm, tối đa "
        f"{PACKET_MAX_ITEMS} mục và {_vn_int(PACKET_MAX_CHARS)} ký tự. Người chấm không thấy tài liệu, chỉ thấy câu hỏi, "
        "thông tin chuẩn và câu trả lời (đã bỏ số trích dẫn).",
        f"- Khoảng {REPEAT_FRAC:.0%} mục mỗi nhóm được đưa lại lần hai (id khác, gói kế tiếp) để đo độ ổn định của "
        "người chấm; báo cáo dùng lần chấm đầu.",
        "",
        "## Điểm",
        "",
        "| Nhóm | verdict → điểm |",
        "|---|---|",
    ]
    for g in GROUPS:
        cells = ", ".join(f"`{v}` = {s}" if s is not None else f"`{v}` = số ý nêu được / số ý chính"
                          for v, s in VERDICT_SCORES[g].items())
        lines.append(f"| {GROUP_LABELS[g]} | {cells} |")
    lines += ["", "## Lời dặn chung (đầu mỗi gói)", "", "```text", HEADER, "```", ""]
    for g in GROUPS:
        lines += [f"## Thang chấm: {GROUP_LABELS[g]}", "", "```text", RUBRICS[g], "```", "",
                  "Định dạng một dòng trả về:", "", "```json", OUTPUT_FORMAT[g], "```", ""]
    return "\n".join(lines)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("export", "import", "status"):
        p = sub.add_parser(name)
        p.add_argument("--eval", choices=("test", "val"), required=True)
        p.add_argument("--config")
        if name == "import":
            p.add_argument("file", help="file JSONL chatbot trả về (một gói)")
            p.add_argument("--grader", required=True, help="tên chatbot/model đã chấm, vd. 'ChatGPT GPT-5'")
            p.add_argument("--replace", action="store_true", help="ghi đè điểm đã nhập của gói này")
    sub.add_parser("rubric")
    args = ap.parse_args()

    if args.cmd == "rubric":
        RUBRIC_DOC.write_text(rubric_markdown(), encoding="utf-8", newline="\n")
        print(f"ghi {RUBRIC_DOC}")
        return 0
    cfg = load_config(args.config)
    lay = layout(args.eval, cfg)
    doc, item_list = load_eval_set(lay.eval_set)
    items = {it.id: it for it in item_list}
    if args.cmd == "export":
        return cmd_export(lay, items, doc, cfg)
    if args.cmd == "import":
        return cmd_import(lay, items, args)
    return cmd_status(lay, items)


if __name__ == "__main__":
    sys.exit(main())
