"""EvalRAGData (AITeamVN/EvalRAGData): 120 mẫu, dùng làm mẫu thiết kế eval cho M6.

Cột `prompt` gộp hướng dẫn + ngữ cảnh + câu hỏi theo khuôn:
    <hướng dẫn>
    ### Ngữ cảnh :
    - Ngữ cảnh 1: ...      (40/120 dòng là một khối không đánh số)
    ### Câu hỏi :
    <câu hỏi>
    ### Trả lời :
Tách thành question + passages. Không chia split (cả bộ là test), không gán nhãn nhóm
năng lực vì dataset không có cột này.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from core.config import Config, load_config
from data.hub import REVISIONS, load_hf_split
from data.schemas import EvalRagSample, clean_text
from data.store import load_split
from data.vietnamese_rag import make_passages

REPO_ID = "AITeamVN/EvalRAGData"
NAME = "eval_rag_data"
SPLIT = "test"

_PROMPT = re.compile(
    r"^(?P<instruction>.*?)###\s*Ngữ cảnh\s*:[ \t]*\n(?P<context>.*?)"
    r"\n\s*###\s*Câu hỏi\s*:[ \t]*\n(?P<question>.*?)\s*###\s*Trả lời\s*:\s*$",
    re.DOTALL,
)
_NUMBERED_CTX = re.compile(r"(?:^|\n)-[ \t]*Ngữ cảnh \d+\s*:[ \t]*")


def parse_eval_prompt(prompt: str) -> tuple[str, list[str], str, bool]:
    """prompt → (hướng dẫn, danh sách ngữ cảnh, câu hỏi, ngữ cảnh có đánh số không)."""
    m = _PROMPT.match(clean_text(prompt))
    if m is None:
        raise ValueError("prompt không theo khuôn ### Ngữ cảnh / ### Câu hỏi / ### Trả lời")
    context = m["context"].strip()
    numbered = bool(_NUMBERED_CTX.match(context))
    contexts = _NUMBERED_CTX.split(context)[1:] if numbered else [context]
    return m["instruction"].strip(), [c.strip() for c in contexts], m["question"].strip(), numbered


def normalize_eval_rag(rows: Iterable[dict[str, Any]]) -> list[EvalRagSample]:
    samples = []
    for i, row in enumerate(rows):
        instruction, contexts, question, numbered = parse_eval_prompt(row["prompt"])
        samples.append(
            EvalRagSample(
                id=f"evalrag-{i:03d}",
                row_index=i,
                question=question,
                passages=make_passages(contexts),
                answer=clean_text(row["answer"]),
                metadata={
                    "instruction": instruction,
                    "system": clean_text(row.get("system")),
                    "checked": row.get("checked"),
                    "numbered_contexts": numbered,
                },
            )
        )
    return samples


def build_eval_rag_data(cfg: Config | None = None) -> tuple[dict[str, list[EvalRagSample]], dict[str, Any]]:
    cfg = cfg or load_config()
    ds = load_hf_split(REPO_ID, None, SPLIT, cfg)
    samples = normalize_eval_rag(ds)
    meta = {
        "repo_id": REPO_ID,
        "revision": REVISIONS[REPO_ID],
        "license": "Apache-2.0",
        "split_rule": "không chia; cả bộ là test (mẫu thiết kế eval cho M6)",
        "counts": {SPLIT: len(samples)},
    }
    return {SPLIT: samples}, meta


def load_eval_rag_data(cfg: Config | None = None) -> list[EvalRagSample]:
    """Đọc EvalRAGData đã xử lý từ data/processed/eval_rag_data/test.jsonl."""
    return load_split(NAME, SPLIT, EvalRagSample, cfg)
