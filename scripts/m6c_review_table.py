"""M6c: bảng để người dùng kiểm lại việc đọc tay câu viQuAD is_impossible → docs/results/m6c_adversarial_review.md.

    python scripts/m6c_review_table.py
"""

from __future__ import annotations

import sys

from agents.common import split_sentences, syllables
from core.config import PROJECT_ROOT
from data import load_vietnamese_rag
from data.schemas import RagRecord
from eval.eval_set import contains_answer
from training.rag_sft import build
from training.rag_sft.review import _BY_REASON, EXCLUDED

RESULTS = PROJECT_ROOT / "docs" / "results"
OUT = RESULTS / "m6c_adversarial_review.md"
EVAL_SETS = (RESULTS / "m6_eval_set.json", RESULTS / "m6a_dev_set.json")


def cell(text: str, limit: int) -> str:
    text = " ".join(text.split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def source_sentence(rec: RagRecord, trap: str) -> str:
    sentences = split_sentences(" ".join(rec.passages[0].text.split()))
    question = set(syllables(rec.question))
    pool = [s for s in sentences if trap and contains_answer(trap, s)] or sentences
    return max(pool, key=lambda s: len(question & set(syllables(s))))


def table(records: list[RagRecord]) -> list[str]:
    lines = ["| Id | Câu hỏi | Đáp án bẫy | Câu trong tài liệu |", "|---|---|---|---|"]
    for r in records:
        trap = (r.metadata.get("plausible_answers") or [""])[0]
        lines.append(f"| {r.id.removeprefix('viQuAD-')} | {cell(r.question, 200)} | {cell(trap, 80)} | "
                     f"{cell(source_sentence(r, trap), 260)} |")
    return lines


def main() -> int:
    banned = build.eval_passage_ids(EVAL_SETS)
    recs = sorted((r for r in load_vietnamese_rag("train", ["viQuAD"])
                   if not r.answerable and r.passages[0].id not in banned), key=lambda r: r.id)
    kept = [r for r in recs if r.id not in EXCLUDED]
    out = ["# M6c — đọc tay câu viQuAD `is_impossible` của train", "",
           f"{len(recs)} câu không đụng đoạn nào của bộ dev/test: giữ {len(kept)}, loại {len(recs) - len(kept)}. "
           "Người đọc là Claude (câu hỏi + đáp án bẫy + câu nguồn, không đọc hết đoạn văn); người dùng chưa xác nhận. "
           "Muốn đổi quyết định thì sửa `src/training/rag_sft/review.py` rồi dựng lại dữ liệu.", "",
           f"## Giữ làm mẫu từ chối ({len(kept)})", "", *table(kept)]
    for reason, ids in _BY_REASON.items():
        chosen = {f"viQuAD-{n}" for n in ids.split()}
        part = [r for r in recs if r.id in chosen]
        out += ["", f"## Loại ({len(part)}) — {reason}", "", *table(part)]
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print(f"→ {OUT.relative_to(PROJECT_ROOT)}: giữ {len(kept)}, loại {len(recs) - len(kept)}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
