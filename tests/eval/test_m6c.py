"""Tiêu chí M6c (src/eval/m6c.py) trên dữ liệu giả, và ma trận run M6c."""

import pytest

from core.config import DEFAULT_CONFIG_PATH, load_config
from eval import m6c
from eval import matrix as mx


def rows(run, noise, refusal, integration, refused=()):
    """Mỗi nhóm 20 câu; ba số đầu = số câu đạt 1 điểm; refused: id bị từ chối nhầm."""
    out = []
    for mode in ("", "-given"):
        for g, m in (("noise", noise), ("refusal", refusal), ("integration", integration)):
            out += [{"run": run + mode, "id": f"{g}{k}", "group": g, "subtype": g, "score": float(k < m), "latency_s": 5.0,
                     "dkey": f"{run}{g}{k}", "refused": f"{g}{k}" in refused} for k in range(20)]
    return out


BASE = rows("w-base", 15, 5, 10)


def verdict(cand):
    ok, crit, _ = m6c.decide(BASE + cand, n_boot=10)
    return ok, [c.passed for c in crit]


def test_all_criteria_pass():
    assert verdict(rows("w-rag", 15, 12, 10, refused={"noise0"})) == (True, [True] * 4)  # 1/20 = 5% vẫn đạt


def test_each_criterion_can_fail_alone():
    assert verdict(rows("w-rag", 15, 6, 10)) == (False, [False, True, True, True])        # chỉ +1,7
    assert verdict(rows("w-rag", 14, 15, 10)) == (False, [True, False, True, True])       # chống nhiễu −5
    assert verdict(rows("w-rag", 15, 15, 10, refused={"noise0", "noise1"})) == (False, [True, True, False, True])
    assert verdict(rows("w-rag", 15, 15, 10, refused={"integration0", "integration1"})) == (False, [True, True, True, False])


def test_refusing_unanswerable_questions_is_not_wrong():
    assert verdict(rows("w-rag", 15, 20, 10, refused={f"refusal{k}" for k in range(20)}))[0]


def test_needs_both_modes():
    with pytest.raises(ValueError):
        m6c.decide([r for r in BASE + rows("w-rag", 15, 15, 10) if r["run"].endswith("-given")], n_boot=10)


def test_matrix_only_changes_the_model():
    assert len(mx.M6C_RUNS) == 8 and all(r.dev_only and r.reps == 1 for r in mx.M6C_RUNS)
    assert not {r.name for r in mx.M6C_RUNS} & {r.name for r in (*mx.RUNS, *mx.M6B_RUNS)}
    assert {r.model for r in mx.M6C_RUNS} == {mx.MODEL_L, mx.MODEL_R, mx.MODEL_R2, mx.MODEL_F}
    chosen = load_config(DEFAULT_CONFIG_PATH.parent / "m6b.yaml").model_dump()
    for r in mx.M6C_RUNS:
        cfg = load_config(overrides=mx.parse_set(r.set_args())).model_dump()
        assert cfg["llm"].pop("model") == r.model
        assert cfg == {**chosen, "llm": {k: v for k, v in chosen["llm"].items() if k != "model"}}


def test_copying_every_passage_gets_full_integration_score():
    from eval.eval_set import EvalItem, KeyPoint, load_eval_set
    from core.config import PROJECT_ROOT

    item = next(i for i in load_eval_set(PROJECT_ROOT / "docs/results/m6a_dev_set.json")[1] if i.group == "integration")
    assert isinstance(item, EvalItem) and all(isinstance(k, KeyPoint) for k in item.key_points)
    texts = [k.text for k in item.key_points]
    assert m6c.copy_all_score(item, texts) == 1.0            # chỉ số thưởng cho việc chép: hạn chế ghi ở mục 11.3
    assert m6c.copy_all_score(item, texts[:1]) < 1.0


def test_copied_passages():
    a, b = "mặt trời mọc ở đằng đông", "sông Hồng chảy qua thủ đô Hà Nội"
    assert m6c.copied_passages(f"{a} [1].", [a, b]) == [True, False]


# ---------------------------------------------------------------- tiêu chí bản 2


def verdict_v2(cand, copied=()):
    mark = lambda rs: [{**r, "copied": 0.8 if (r["run"].startswith("w-rag2") and r["id"] in copied) else 0.1} for r in rs]
    ok, crit, _ = m6c.decide_v2(mark(BASE + cand), n_boot=10)
    return ok, [c.passed for c in crit]


def test_v2_criteria():
    ok = [True] * 5
    fail = lambda k: (False, [i != k for i in range(5)])
    assert verdict_v2(rows("w-rag2", 15, 7, 10)) == (True, ok)                               # 2/40 = +5
    assert verdict_v2(rows("w-rag2", 15, 6, 20)) == fail(0)                                  # +2,5; tích hợp không bù
    assert verdict_v2(rows("w-rag2", 14, 12, 10)) == fail(1)
    assert verdict_v2(rows("w-rag2", 15, 12, 10, refused={"noise0", "noise1"})) == fail(2)
    assert verdict_v2(rows("w-rag2", 15, 12, 10, refused={"integration0", "integration1"})) == fail(3)
    assert verdict_v2(rows("w-rag2", 15, 12, 9)) == fail(4)


def test_v2_copied_answers_score_zero():
    everything = {f"integration{k}" for k in range(20)}
    assert verdict_v2(rows("w-rag2", 15, 12, 20), copied=everything) == (False, [True] * 4 + [False])
