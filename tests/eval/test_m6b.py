"""Tiêu chí chọn phương án M6b (src/eval/m6b.py) trên dữ liệu giả."""

import pytest

from core.config import DEFAULT_CONFIG_PATH, load_config
from eval import m6b
from eval import matrix as mx
from pipeline.result import config_fingerprint


def rows(run, scores, latency=5.0, group="noise"):
    """scores: id → điểm (nhóm lấy từ tiền tố n/r/i của id)."""
    g = {"n": "noise", "r": "refusal", "i": "integration"}
    return [{"run": run, "id": i, "group": g[i[0]], "subtype": g[i[0]] + "_x", "score": s, "latency_s": latency,
             "dkey": f"{i}-{s}"} for i, s in scores.items()]


def variant(name, n, r, i, latency=5.0, modes=("", "-given")):
    """Mỗi nhóm 10 câu; n, r, i = số câu đạt 1 điểm."""
    s = {f"{g}{k}": float(k < m) for g, m in (("n", n), ("r", r), ("i", i)) for k in range(10)}
    return [x for m in modes for x in rows(name + m, s, latency)]


def test_split_run():
    assert m6b.split_run("v1-given") == ("v1", "given")
    assert m6b.split_run("v5-topk8") == ("v5-topk8", "retrieved")


def test_compare_modes_weigh_equally_and_ci():
    r = rows("v0", {"n0": 0.0, "n1": 0.0}) + rows("v0-given", {"n0": 0.0}) \
        + rows("v1", {"n0": 1.0, "n1": 0.0}) + rows("v1-given", {"n0": 1.0})
    x = m6b.compare(r, "v1", "v0", n_boot=200)
    assert x.gain == pytest.approx((1.0 + 0.5) / 2)
    assert x.modes == ("given", "retrieved") and x.n == 3 and x.same_drafts == 1
    assert 0 <= x.lo <= x.gain <= x.hi <= 1


def test_compare_uses_common_modes_only_and_checks_questions():
    r = variant("v0", 5, 5, 5) + variant("v5", 5, 5, 8, modes=("",))
    assert m6b.compare(r, "v5", "v0", n_boot=10).modes == ("retrieved",)
    with pytest.raises(ValueError, match="khác bộ câu"):
        m6b.compare(r + rows("v5", {"n99": 1.0}), "v5", "v0", n_boot=10)


def test_noise_and_latency_constraints():
    base = variant("v0", 8, 5, 5)
    x = m6b.compare(base + variant("v1", 7, 9, 9), "v1", "v0", n_boot=10)
    assert m6b.rejected(x) == ["chống nhiễu -10.0"]
    x = m6b.compare(base + variant("v1", 8, 9, 9, latency=10.1), "v1", "v0", n_boot=10)
    assert m6b.rejected(x) and not m6b.rejected(x, check_latency=False)
    x = m6b.compare(base + variant("v1", 8, 9, 9, latency=10.0), "v1", "v0", n_boot=10)
    assert m6b.rejected(x) == []


def test_choose_prompt_prefers_simple_when_close_and_skips_rejected():
    base = variant("v0", 8, 2, 2)
    # v2 cao nhất nhưng làm hỏng chống nhiễu → chọn v1
    r = base + variant("v1", 8, 5, 5) + variant("v2", 5, 10, 10)
    assert m6b.choose_prompt(r, ["v1", "v2"])[0] == "v1"
    # v2 chỉ hơn v1 đúng 0,5/30 ≈ 1,7 điểm → giữ v1
    close = [dict(x, score=0.5) if x["run"].startswith("v2") and x["id"] == "i5" else x
             for x in base + variant("v1", 8, 5, 5) + variant("v2", 8, 5, 5)]
    assert m6b.choose_prompt(close, ["v1", "v2"])[0] == "v1"
    # hơn 1/30 = 3,3 điểm → chọn v2
    assert m6b.choose_prompt(base + variant("v1", 8, 5, 5) + variant("v2", 8, 5, 6), ["v1", "v2"])[0] == "v2"
    # không phương án nào hơn mốc đủ nhiều → giữ v0
    assert m6b.choose_prompt(base + variant("v1", 8, 2, 2), ["v1"])[0] == "v0"


def test_accept_step_rounds_need_more_gain_but_ignore_latency():
    r = variant("v0", 8, 5, 5) + variant("v7", 8, 6, 5, latency=30)
    assert m6b.accept_step(r, "v7", "v0", rounds=True)[0]       # +3,3 ≥ 3, latency 6× được bỏ qua
    assert not m6b.accept_step(r, "v7", "v0")[0]                # bước thường: vượt latency
    ok, why = m6b.accept_step(variant("v0", 8, 5, 5) + variant("v7", 8, 5, 5), "v7", "v0", rounds=True)
    assert not ok and "giữ v0" in why


def test_copied_context():
    assert m6b.copied_context("a b c d", ["a b", "c d"]) == 1.0
    assert m6b.copied_context("x y", ["a b", "c d"]) == 0.0
    assert m6b.copied_context("a b", []) == 0.0


def test_selected_config_is_v0():
    """configs/m6b.yaml = cấu hình được chọn (v0), và chỉ khác mặc định ở hai trường pipeline."""
    selected = load_config(DEFAULT_CONFIG_PATH.parent / "m6b.yaml")
    assert selected == load_config(overrides=mx.parse_set(mx.RUN_BY_NAME["v0"].set_args()))
    assert config_fingerprint(selected) == "39c6bd6f020f"  # config_sha1 của các run m6dev-v0*, m6-rag1*
    assert selected.agents.writer.template == "writer"
