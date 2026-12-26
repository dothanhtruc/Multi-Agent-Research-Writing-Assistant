"""M6b: so và chọn phương án prompt/cấu hình trên bộ dev bằng chỉ số tự động (docs/design-decisions.md mục 11.2).

Tiêu chí khai báo TRƯỚC khi chạy (người dùng duyệt 2026-12-26), nằm trong hằng số dưới đây:
1. Điểm chính = trung bình điểm "tất cả" của các chế độ đã chạy (given + retrieved; V5, V6 chỉ retrieved).
2. Loại nếu nhóm chống nhiễu (trung bình các chế độ) giảm quá NOISE_DROP_MAX, hoặc s/câu quá LATENCY_MAX lần V0.
3. Hơn phương án đơn giản hơn dưới MIN_GAIN thì giữ phương án đơn giản hơn.
4. Vòng Critic–Editor chỉ giữ nếu hơn ít nhất MIN_GAIN_ROUNDS; không áp giới hạn latency.
Không gọi LLM, chỉ đọc câu trả lời đã lưu.
"""

from __future__ import annotations

import random
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from agents.common import syllables
from eval.eval_set import GROUPS

NOISE_DROP_MAX = 0.03
LATENCY_MAX = 2.0
MIN_GAIN = 0.02
MIN_GAIN_ROUNDS = 0.03
N_BOOT = 5_000
EPS = 1e-9

Rows = Sequence[Mapping[str, Any]]


def split_run(run: str) -> tuple[str, str]:
    """"v1-given" → ("v1", "given"); "v1" → ("v1", "retrieved")."""
    return (run.removesuffix("-given"), "given") if run.endswith("-given") else (run, "retrieved")


def by_variant(rows: Rows) -> dict[str, dict[str, dict[str, Mapping[str, Any]]]]:
    """phương án → chế độ → id câu → dòng."""
    out: dict[str, dict[str, dict[str, Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        v, mode = split_run(r["run"])
        out[v][mode][r["id"]] = r
    return {v: dict(m) for v, m in out.items()}


def mode_mean(per_mode: Mapping[str, Mapping[str, Mapping[str, Any]]], key: str, modes: Sequence[str],
              group: str | None = None) -> float:
    """Trung bình của các trung bình từng chế độ (hai chế độ nặng như nhau dù số câu khác nhau)."""
    return statistics.fmean(
        statistics.fmean(r[key] for r in per_mode[m].values() if group is None or r["group"] == group) for m in modes)


@dataclass(frozen=True)
class Comparison:
    """Phương án cand so với base, trên các chế độ cả hai cùng có."""

    cand: str
    base: str
    modes: tuple[str, ...]
    score_cand: float
    score_base: float
    lo: float
    hi: float
    noise_diff: float
    latency_ratio: float
    same_drafts: int
    n: int

    @property
    def gain(self) -> float:
        return self.score_cand - self.score_base


def compare(rows: Rows, cand: str, base: str, *, seed: int = 42, n_boot: int = N_BOOT,
            latency_base: str = "v0") -> Comparison:
    """CI 95%: bootstrap trên câu hỏi; một câu có ở cả hai chế độ được lấy cùng nhau (hai chế độ không độc lập)."""
    vs = by_variant(rows)
    c, b, lat = vs[cand], vs[base], vs[latency_base]
    modes = tuple(m for m in ("given", "retrieved") if m in c and m in b)
    if not modes:
        raise ValueError(f"{cand} và {base} không có chế độ chung")
    for m in modes:
        if set(c[m]) != set(b[m]):
            raise ValueError(f"{cand} và {base} khác bộ câu ở chế độ {m}")
    diffs = {m: {i: c[m][i]["score"] - b[m][i]["score"] for i in c[m]} for m in modes}
    ids = sorted({i for m in modes for i in diffs[m]})
    rng, boots = random.Random(seed), []
    for _ in range(n_boot):
        pick = rng.choices(ids, k=len(ids))
        parts = [[d[i] for i in pick if i in d] for d in diffs.values()]
        boots.append(statistics.fmean(sum(p) / len(p) for p in parts if p))
    boots.sort()
    return Comparison(
        cand, base, modes, mode_mean(c, "score", modes), mode_mean(b, "score", modes),
        boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1],
        mode_mean(c, "score", modes, "noise") - mode_mean(b, "score", modes, "noise"),
        mode_mean(c, "latency_s", modes) / mode_mean(lat, "latency_s", modes),
        sum(c[m][i]["dkey"] == b[m][i]["dkey"] for m in modes for i in c[m]), sum(len(c[m]) for m in modes))


def rejected(x: Comparison, *, check_latency: bool = True) -> list[str]:
    """Lý do bị loại theo điều kiện 2 (rỗng = qua). x phải so với mốc V0 hoặc cấu hình đang giữ."""
    out = []
    if x.noise_diff < -NOISE_DROP_MAX - EPS:
        out.append(f"chống nhiễu {x.noise_diff * 100:+.1f}")
    if check_latency and x.latency_ratio > LATENCY_MAX + EPS:
        out.append(f"latency {x.latency_ratio:.2f}×")
    return out


def choose_prompt(rows: Rows, candidates: Sequence[str], base: str = "v0") -> tuple[str, list[str]]:
    """candidates theo thứ tự đơn giản → phức tạp. Trả (phương án được chọn, diễn giải từng bước)."""
    score = {base: None}
    log, ok = [], [base]
    for c in candidates:
        x = compare(rows, c, base, n_boot=1)
        why = rejected(x)
        score[c], score[base] = x.score_cand, x.score_base
        log.append(f"{c}: {x.score_cand * 100:.1f} ({x.gain * 100:+.1f} so với {base})"
                   + (f" → loại: {', '.join(why)}" if why else ""))
        if not why:
            ok.append(c)
    best = max(ok, key=lambda v: score[v])
    # phương án đơn giản nhất kém phương án tốt nhất dưới MIN_GAIN
    chosen = next(v for v in ok if score[best] - score[v] < MIN_GAIN - EPS or v == best)
    log.append(f"cao nhất trong các phương án không bị loại: {best}; được chọn: {chosen}")
    return chosen, log


def accept_step(rows: Rows, cand: str, base: str, *, rounds: bool = False) -> tuple[bool, str]:
    """Bước cấu hình (V5–V7): cand có thay được base không. rounds=True: tiêu chí 4 cho vòng Critic–Editor."""
    x = compare(rows, cand, base, n_boot=1)
    need = MIN_GAIN_ROUNDS if rounds else MIN_GAIN
    why = rejected(x, check_latency=not rounds)
    if x.gain < need - EPS:
        why.append(f"chỉ {x.gain * 100:+.1f} (cần ≥ {need * 100:.0f})")
    return not why, f"{cand} so với {base}: {x.gain * 100:+.1f}" + (f" → giữ {base}: {', '.join(why)}" if why
                                                                    else f" → nhận {cand}")


# ---------------------------------------------------------------- số phụ


def copied_context(answer: str, passages: Sequence[str]) -> float:
    """Tỉ lệ bigram của toàn bộ ngữ cảnh có trong câu trả lời: gần 1 = chép gần hết tài liệu."""
    a = syllables(answer)
    have = set(zip(a, a[1:]))
    ctx = set()
    for p in passages:
        s = syllables(p)
        ctx |= set(zip(s, s[1:]))
    return len(ctx & have) / len(ctx) if ctx else 0.0


def group_scores(rows: Rows, run: str) -> dict[str, float]:
    rs = [r for r in rows if r["run"] == run]
    out = {"all": statistics.fmean(r["score"] for r in rs)}
    for g in (*GROUPS, *dict.fromkeys(r["subtype"] for r in rs)):
        v = [r["score"] for r in rs if g in (r["group"], r["subtype"])]
        if v:
            out[g] = statistics.fmean(v)
    return out
