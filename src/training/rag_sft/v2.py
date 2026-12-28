"""M6c bản 2 — thành phần dữ liệu đã duyệt 2026-12-28 (docs mục 11.4). Dùng lại quy tắc của build.py, khác bản 1 ở:

- expert: đáp án do model gốc tự sinh, đã lọc (self_answers.py); mọi mẫu đều có 1–2 claim của câu khác;
- từ chối: ít hơn, và "thiếu tài liệu" lấy cả từ BKAI, Legal, không chỉ viQuAD;
- viQuAD trả lời được: chỉ câu nguồn đứng riêng được và khớp rõ với câu hỏi, không dùng cụm đáp án ngắn.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from agents.common import REFUSAL_TEXT, syllables
from agents.writer import Writer
from core.config import Config
from core.llm import FakeLLM
from core.schemas import Passage
from data.schemas import RagRecord
from data.vietnamese_rag import group_key
from training.rag_sft import build
from training.rag_sft.review import EXCLUDED
from training.rag_sft.targets import viquad_answer

DATASET = "m6c_rag_sft_v2"
MIN_QUESTION_OVERLAP = 0.45  # viQuAD: tỉ lệ âm tiết của câu hỏi có trong câu nguồn (bản 1: 0,4); 0,5 thì thiếu 27 câu

# (số mẫu train, số mẫu holdout)
QUOTAS: dict[tuple[str, str], tuple[int, int]] = {
    ("expert", "given"): (166, 16),   # đề xuất duyệt là 380; chỉ 182/684 câu có đáp án tự sinh qua được bộ lọc
    ("bkai", "given"): (200, 12),
    ("bkai", "retrieved"): (330, 18),
    ("legal", "given"): (150, 9),
    ("legal", "retrieved"): (270, 18),
    ("viquad", "given"): (180, 12),
    ("viquad", "retrieved"): (270, 16),
    ("missing", "given"): (60, 4),
    ("missing", "retrieved"): (40, 3),
    ("missing_bkai", "given"): (70, 4),
    ("missing_bkai", "retrieved"): (70, 4),
    ("missing_legal", "given"): (45, 3),
    ("missing_legal", "retrieved"): (45, 3),
    ("adversarial", "given"): (85, 5),
    ("adversarial", "retrieved"): (80, 5),
}


def clean_records(records: Sequence[RagRecord], banned: frozenset[str]) -> list[RagRecord]:
    return sorted((c for r in records if (c := build.drop_passages(r, banned)) is not None), key=lambda r: r.id)


def expert_contexts(clean: Sequence[RagRecord], cfg: Config, seed: int) -> list[tuple[RagRecord, list[Passage]]]:
    """Ngữ cảnh đã xáo của mọi câu expert, theo thứ tự sinh đáp án (xáo bằng seed)."""
    ctxs = build.add_foreign_claims(list(build.given_contexts("expert", clean, cfg)), seed, share=1.0)
    out = [(rec, build._shuffled(ctx, seed, f"expert:given:{rec.id}")) for rec, ctx in ctxs]
    random.Random(f"{seed}:m6c2:expert").shuffle(out)
    return out


def render(writer: Writer, rec: RagRecord, ctx: Sequence[Passage]) -> tuple[Any, list[Passage]]:
    return writer.fit_and_render(writer.tpl, ctx, {}, question=rec.question.strip(), refusal=REFUSAL_TEXT)


def clear_viquad(rec: RagRecord) -> bool:
    """Mục tiêu là cả câu nguồn (không phải cụm đáp án) và câu đó trùng câu hỏi đủ nhiều."""
    text = viquad_answer(rec)
    if text is None or len(syllables(text)) <= len(syllables(rec.answer)) + 2:
        return False
    q = set(syllables(rec.question))
    return len(q & set(syllables(text))) / max(1, len(q)) >= MIN_QUESTION_OVERLAP


def build_pools(records: Sequence[RagRecord], hits: Mapping[str, Sequence[Passage]], answers: Mapping[str, str],
                banned: frozenset[str], cfg: Config, seed: int) -> dict[tuple[str, str], list[build.Sample]]:
    """Như build.build_pools; `answers` = {id câu expert: đáp án đã gắn [k]}."""
    clean = clean_records(records, banned)
    writer = Writer(FakeLLM(), cfg=cfg)
    pools: dict[tuple[str, str], list[build.Sample]] = {}
    for kind, mode in QUOTAS:
        if kind == "expert":
            samples = []
            for rec, ctx in expert_contexts(clean, cfg, seed):
                if rec.id in answers:
                    prompt, _ = render(writer, rec, ctx)
                    samples.append(build.Sample(
                        id=f"{rec.id}-expert-given", kind=kind, mode=mode, query_id=rec.id, question=rec.question,
                        system=prompt.system, instruction=prompt.user, output=answers[rec.id], passages=ctx,
                        group=group_key(rec)))
        else:
            ctxs = list(build.given_contexts(kind, clean, cfg) if mode == "given"
                        else build.retrieved_contexts(kind, clean, hits, banned, cfg))
            if kind == "adversarial":
                ctxs = [c for c in ctxs if c[0].id not in EXCLUDED]
            if kind == "viquad":
                ctxs = [c for c in ctxs if clear_viquad(c[0])]
            samples = [s for rec, ctx in ctxs if (s := build.make_sample(writer, kind, mode, rec, ctx, seed)) is not None]
        random.Random(f"{seed}:m6c2:pool:{kind}:{mode}").shuffle(samples)
        pools[kind, mode] = samples
    return pools
