"""M6c: có dùng model fine-tune trên dữ liệu dạng RAG (R) không, theo chỉ số tự động trên dev (docs mục 11.3).

Tiêu chí khai báo TRƯỚC khi train (người dùng duyệt 2026-12-26). So với L (model gốc qua cùng quy trình GGUF), cùng
prompt và cấu hình M6b, trung bình hai chế độ given và retrieved. Chỉ dùng R cho M6d nếu đạt cả ba:
1. điểm "tất cả" hơn L ít nhất MIN_GAIN;
2. nhóm chống nhiễu giảm không quá NOISE_DROP_MAX;
3. từ chối nhầm không quá WRONG_REFUSAL_MAX ở TỪNG nhóm trả lời được (chống nhiễu, tích hợp). Cách hiểu "từng nhóm"
   chốt trước khi chạy R trên dev.

Bản dữ liệu 2 (R2, mục 11.4) có tiêu chí riêng, duyệt 2026-12-28 trước khi dựng dữ liệu: `decide_v2`. Khác bản 1: điểm
chính bỏ nhóm tích hợp (chỉ số thưởng cho việc chép), và tích hợp có tiêu chí riêng, trong đó câu chép là 0 điểm.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from agents.common import bigram_coverage
from eval.auto_metrics import score_answer
from eval.eval_set import EvalItem
from eval.m6b import EPS, Comparison, by_variant, compare, mode_mean

BASE = "w-base"
CANDIDATE = "w-rag"
CANDIDATE_V2 = "w-rag2"
MIN_GAIN = 0.03
NOISE_DROP_MAX = 0.03
WRONG_REFUSAL_MAX = 0.05
INTEGRATION_DROP_MAX = 0.03   # bản 2
COPIED_MAX = 0.80             # bản 2: câu tích hợp chép từ mức này trở lên được 0 điểm
ANSWERABLE = ("noise", "integration")
MODES = ("given", "retrieved")

Rows = Sequence[Mapping[str, Any]]


@dataclass(frozen=True)
class Criterion:
    text: str
    value: float
    limit: str
    passed: bool


def wrong_refusals(rows: Rows, run: str) -> dict[str, float]:
    """Tỉ lệ từ chối ở từng nhóm trả lời được, trung bình hai chế độ."""
    per_mode = by_variant(rows)[run]
    return {g: mode_mean(per_mode, "refused", MODES, g) for g in ANSWERABLE}


def copy_all_score(item: EvalItem, passages: Sequence[str]) -> float:
    """Điểm của "câu trả lời" ghép nguyên văn mọi tài liệu, không dùng LLM. Thêm SAU khi có kết quả dev, để biết phần
    điểm tích hợp nào có thể đạt chỉ nhờ chép; không tham gia tiêu chí."""
    return score_answer(item, "\n".join(passages), refused=False).score


def copied_passages(answer: str, passages: Sequence[str], threshold: float = 0.9) -> list[bool]:
    """Từng tài liệu có bị chép gần như nguyên vẹn vào câu trả lời không."""
    return [bigram_coverage(p, answer) >= threshold for p in passages]


def decide(rows: Rows, cand: str = CANDIDATE, base: str = BASE, *, seed: int = 42, n_boot: int = 5_000,
           ) -> tuple[bool, list[Criterion], Comparison]:
    x = compare(rows, cand, base, seed=seed, n_boot=n_boot, latency_base=base)
    if x.modes != MODES:
        raise ValueError(f"cần đủ hai chế độ, có {x.modes}")
    out = [Criterion("điểm tất cả so với L", x.gain, f"≥ +{MIN_GAIN * 100:.0f}", x.gain >= MIN_GAIN - EPS),
           Criterion("chống nhiễu so với L", x.noise_diff, f"≥ −{NOISE_DROP_MAX * 100:.0f}",
                     x.noise_diff >= -NOISE_DROP_MAX - EPS)]
    names = {"noise": "chống nhiễu", "integration": "tích hợp"}
    out += [Criterion(f"từ chối nhầm, nhóm {names[g]}", v, f"≤ {WRONG_REFUSAL_MAX * 100:.0f}%", v <= WRONG_REFUSAL_MAX + EPS)
            for g, v in wrong_refusals(rows, cand).items()]
    return all(c.passed for c in out), out, x


def integration_score(rows: Rows, run: str) -> float:
    """Điểm tích hợp với câu chép ≥ COPIED_MAX ngữ cảnh tính 0; trung bình hai chế độ. Dòng cần cột `copied`."""
    per_mode = by_variant([{**r, "score": 0.0 if r["copied"] >= COPIED_MAX - EPS else r["score"]}
                           for r in rows if r["group"] == "integration"])[run]
    return mode_mean(per_mode, "score", MODES)


def decide_v2(rows: Rows, cand: str = CANDIDATE_V2, base: str = BASE, *, seed: int = 42, n_boot: int = 5_000,
              ) -> tuple[bool, list[Criterion], Comparison]:
    """Tiêu chí bản 2; Comparison trả về tính trên hai nhóm chống nhiễu và từ chối."""
    x = compare([r for r in rows if r["group"] != "integration"], cand, base, seed=seed, n_boot=n_boot, latency_base=base)
    if x.modes != MODES:
        raise ValueError(f"cần đủ hai chế độ, có {x.modes}")
    integ = integration_score(rows, cand) - integration_score(rows, base)
    out = [Criterion("điểm chống nhiễu + từ chối so với L", x.gain, f"≥ +{MIN_GAIN * 100:.0f}", x.gain >= MIN_GAIN - EPS),
           Criterion("chống nhiễu so với L", x.noise_diff, f"≥ −{NOISE_DROP_MAX * 100:.0f}",
                     x.noise_diff >= -NOISE_DROP_MAX - EPS)]
    names = {"noise": "chống nhiễu", "integration": "tích hợp"}
    out += [Criterion(f"từ chối nhầm, nhóm {names[g]}", v, f"≤ {WRONG_REFUSAL_MAX * 100:.0f}%", v <= WRONG_REFUSAL_MAX + EPS)
            for g, v in wrong_refusals(rows, cand).items()]
    out.append(Criterion(f"tích hợp so với L (chép ≥ {COPIED_MAX * 100:.0f}% = 0 điểm)", integ,
                         f"≥ −{INTEGRATION_DROP_MAX * 100:.0f}", integ >= -INTEGRATION_DROP_MAX - EPS))
    return all(c.passed for c in out), out, x
