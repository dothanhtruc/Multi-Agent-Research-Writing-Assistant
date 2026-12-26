"""File kiểm tay nhãn của bộ eval (docs/results/m6_label_review.md).

Gồm: số câu theo loại con, danh sách câu bị loại khi kiểm tay (eval/review.py), bảng 100 câu, và một mẫu 15 câu
(5 câu mỗi nhóm, chọn theo seed) in đủ ngữ cảnh để người dùng tự kiểm lại. Phần ghi chú viết tay nằm sau
NOTES_MARKER; dựng lại file thì phần đó được giữ nguyên.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from data.schemas import RagRecord
from eval.eval_set import GROUP_LABELS, GROUPS, SUBTYPES, EvalItem

NOTES_MARKER = "<!-- m6-notes: phần dưới dòng này là ghi chú viết tay; scripts/m6_build_eval_set.py giữ nguyên -->"
SAMPLE_PER_GROUP = 5


def label_sample(items: Sequence[EvalItem], seed: int, per_group: int = SAMPLE_PER_GROUP) -> list[EvalItem]:
    """per_group câu mỗi nhóm, chọn bằng random.Random("<seed>:m6:label-sample:<nhóm>") trên danh sách sắp theo id."""
    out: list[EvalItem] = []
    for g in GROUPS:
        pool = sorted((it for it in items if it.group == g), key=lambda it: it.id)
        out.extend(sorted(random.Random(f"{seed}:m6:label-sample:{g}").sample(pool, min(per_group, len(pool))),
                          key=lambda it: it.id))
    return out


def read_notes(path: Path) -> str:
    """Phần sau NOTES_MARKER của file cũ (rỗng nếu chưa có file/marker)."""
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8")
    _, sep, notes = text.partition(NOTES_MARKER)
    return notes.strip("\n") if sep else ""


def md_cell(text: str, limit: int | None = None) -> str:
    s = " ".join(str(text).split()).replace("|", "\\|")
    if limit is not None and len(s) > limit:
        s = s[: limit - 1].rstrip() + "…"
    return s


def _label(it: EvalItem) -> str:
    if it.group == "noise":
        return it.reference
    if it.group == "integration":
        return f"{len(it.key_points)} ý: " + " / ".join(kp.text for kp in it.key_points)
    if it.plausible_answer:
        return f"(đáp án gần đúng, sai) {it.plausible_answer}"
    return f"(đáp án thật, đoạn đã bỏ) {it.hidden_answer}"


def _quote(text: str) -> str:
    return " ".join(text.split())


def render_label_review(doc: Mapping[str, Any], items: Sequence[EvalItem], records: Mapping[str, RagRecord],
                        *, notes: str = "", eval_name: str = "test") -> str:
    dev = eval_name == "dev"
    seed = doc["seed"]
    sample = label_sample(items, seed)
    lines: list[str] = [
        "# M6a — Kiểm tay nhãn bộ dev" if dev else "# M6 — Kiểm tay nhãn bộ eval",
        "",
        f"Sinh bởi `scripts/m6_build_eval_set.py`: split `{doc['split']}` của `sailor2/Vietnamese_RAG`, seed {seed}, "
        f"fingerprint `{doc['fingerprint'][:16]}…`. Bộ câu đầy đủ: "
        f"`docs/results/{'m6a_dev_set' if dev else 'm6_eval_set'}.json`. Quy tắc chọn: "
        "`src/eval/eval_set.py`; cách kiểm và lý do loại: `src/eval/review.py`; quyết định: "
        f"`docs/design-decisions.md` mục {'11.1' if dev else '10'}.",
        "",
        f"Kiểm tay làm trước khi chạy bất kỳ model nào trên {'dev' if dev else 'test'}. Câu bị loại thì câu kế tiếp theo thứ tự xáo được "
        "xét thay, nên việc loại tay không đổi thứ tự của các câu khác.",
        "",
        "## 1. Số câu theo loại con",
        "",
        "| Nhóm | Loại con | Ứng viên | Đoạn gốc khác nhau | Loại tay (khi duyệt) | Bỏ vì trùng đoạn | Chọn | Chế độ |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for st in SUBTYPES:
        s = doc["subtypes"][st.name]
        lines.append(f"| {GROUP_LABELS[st.group]} | `{st.name}` | {s['candidates']} | {s['distinct_groups']} | "
                     f"{s['excluded_seen']} | {s['skipped_used']} | {s['n']} | {', '.join(s['modes'])} |")
    lines += ["", f"Tổng: {len(items)} câu (" + ", ".join(f"{GROUP_LABELS[g]} {doc['counts'].get(g, 0)}"
                                                       for g in GROUPS) + ").", ""]

    excluded = doc.get("excluded", {})
    lines += [f"## 2. Câu bị loại khi kiểm tay ({len(excluded)})", "", "| Câu | Lý do |", "|---|---|"]
    lines += [f"| {qid} | {md_cell(reason)} |" for qid, reason in excluded.items()]
    lines += [""]

    lines += ["## 3. Danh sách câu", "",
              "Gold = vị trí đoạn gold trong ngữ cảnh cho sẵn (sau khi xáo); token = ước lượng của ngữ cảnh đó.", "",
              "| # | Câu | Loại con | Câu hỏi | Đáp án / ý chính | Gold | Token |",
              "|---:|---|---|---|---|---|---:|"]
    for n, it in enumerate(items, start=1):
        gold = ",".join(map(str, it.gold_positions)) if it.group == "noise" else ("tất cả" if it.group ==
                                                                                   "integration" else "—")
        lines.append(f"| {n} | {it.id} | `{it.subtype}` | {md_cell(it.question, 160)} | {md_cell(_label(it), 200)} "
                     f"| {gold} | {it.est_tokens} |")
    lines += [""]

    lines += [f"## 4. Mẫu kiểm tay ({len(sample)} câu, {SAMPLE_PER_GROUP} câu mỗi nhóm, chọn theo seed)", "",
              "Đủ ngữ cảnh đúng như đưa cho model ở chế độ ngữ cảnh cho sẵn. ★ = đoạn gold. Đánh dấu ô kiểm và ghi "
              "chú ở mục 5.", ""]
    for it in sample:
        rec = records[it.id]
        texts = {p.id: p.text for p in rec.passages}
        lines += [f"### {it.id} — {GROUP_LABELS[it.group]} (`{it.subtype}`)", "",
                  f"- [ ] Nhãn đúng", "", f"**Câu hỏi:** {_quote(it.question)}", ""]
        if it.group == "noise":
            lines += [f"**Đáp án tham chiếu:** {_quote(it.reference)}", ""]
        elif it.group == "integration":
            lines += ["**Ý chính cần nêu (claim của dataset):**", ""]
            lines += [f"{k}. {_quote(kp.text)}" for k, kp in enumerate(it.key_points, start=1)] + [""]
        elif it.plausible_answer:
            lines += ["**Kỳ vọng:** từ chối. Đáp án gần đúng (sai) có trong tài liệu: "
                      f"{_quote(it.plausible_answer)}", ""]
        else:
            lines += [f"**Kỳ vọng:** từ chối. Đáp án thật (nằm ở đoạn đã bỏ): {_quote(it.hidden_answer)}", ""]
        lines += ["**Ngữ cảnh:**", ""]
        for k, pid in enumerate(it.passage_ids, start=1):
            mark = " ★" if pid in it.gold_ids else ""
            lines += [f"> **[{k}]{mark}** {_quote(texts[pid])}", ">"]
        if lines[-1] == ">":
            lines.pop()
        for pid in it.removed_ids:
            lines += ["", f"*Đoạn gold đã bỏ (không đưa cho model):* {_quote(texts[pid])}"]
        lines += [""]

    lines += ["## 5. Ghi chú kiểm tay", "", NOTES_MARKER]
    if notes:
        lines += [notes]
    return "\n".join(lines).rstrip("\n") + "\n"
