"""Chỉ số tự động của M6a: chấm từng nhóm, thống kê độ khớp, ghép điểm chatbot, bảng xuất ra."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from eval_testkit import INTEGRATION, ITEMS, NOISE, REFUSAL, make_layout, result, write_run  # noqa: E402

from agents.common import REFUSAL_TEXT  # noqa: E402
from core.config import PROJECT_ROOT, load_config  # noqa: E402
from eval import auto_metrics as am  # noqa: E402
from eval import auto_report as ar  # noqa: E402
from eval import grading as gr  # noqa: E402
from eval import report as rp  # noqa: E402
from eval.eval_set import load_eval_set  # noqa: E402
from eval.layout import layout  # noqa: E402

GOOD = "Huế là kinh đô từ năm 1802 đến năm 1945 [2]."
BAD = "Huế là kinh đô thời nhà Lý [1]."
KP12 = "Omeprazole không nên dùng cùng clopidogrel vì omeprazole ức chế CYP2C19 [1][2]."


# ---------------------------------------------------------------- chấm một câu


def test_refusal_scores_only_fixed_refusal():
    assert am.score_answer(REFUSAL, REFUSAL_TEXT).score == 1
    assert am.score_answer(REFUSAL, "Năm 1802 [1].").score == 0


def test_noise_needs_reference_and_no_refusal():
    assert am.score_answer(NOISE, GOOD).score == 1
    assert am.score_answer(NOISE, BAD).score == 0
    assert am.score_answer(NOISE, REFUSAL_TEXT).score == 0
    # câu từ chối kèm theo đáp án vẫn là từ chối
    assert am.score_answer(NOISE, f"{REFUSAL_TEXT} {GOOD}").score == 0


def test_integration_is_share_of_key_points():
    a = am.score_answer(INTEGRATION, KP12)
    assert a.covered == (1, 2) and a.score == pytest.approx(2 / 3)
    refused = am.score_answer(INTEGRATION, f"{REFUSAL_TEXT} {KP12}")
    assert refused.covered == () and refused.score == 0


def test_threshold_is_inclusive():
    text = "Huế là kinh đô từ năm 1900."  # chỉ trùng bigram "từ năm"
    cov = am.score_answer(NOISE, text).coverage
    assert 0 < cov < am.NOISE_MIN
    assert am.score_answer(NOISE, text, noise_min=cov).score == 1
    assert am.score_answer(NOISE, text, noise_min=cov + 1e-6).score == 0


def test_no_answer_scores_zero():
    for item in ITEMS.values():
        assert am.score_answer(item, None).score == 0


def test_citations_do_not_change_score():
    assert am.score_answer(NOISE, "Từ năm [1] 1802 đến [2] năm 1945").coverage == \
        am.score_answer(NOISE, "Từ năm 1802 đến năm 1945").coverage


# ---------------------------------------------------------------- thống kê


def test_kappa():
    assert am.cohen_kappa([(1, 1), (0, 0)]) == 1
    assert am.cohen_kappa([(1, 1), (1, 0), (0, 1), (0, 0)]) == 0
    assert am.cohen_kappa([(1, 1), (1, 1)]) is None and am.cohen_kappa([]) is None


def test_spearman_uses_average_ranks_for_ties():
    assert am.average_ranks([3, 1, 1]) == [2, 0.5, 0.5]
    assert am.spearman([1, 2, 3], [10, 20, 90]) == pytest.approx(1)
    assert am.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1)
    assert am.spearman([1, 1], [1, 2]) is None


def _judged(pairs):
    return [am.Judged(f"q{i}", "s", v, g) for i, (v, g) in enumerate(pairs)]


def test_threshold_choice_and_leave_one_out():
    js = _judged([(0.1, False), (0.2, False), (0.6, True), (0.7, True), (0.9, True)])
    assert am.best_threshold(js) == 0.25  # các ngưỡng tách hoàn hảo bằng nhau → lấy ngưỡng thấp nhất
    a = am.agreement(js, 0.65)
    assert a["precision"] == 1 and a["recall"] == pytest.approx(2 / 3)
    loo = am.leave_one_question_out(js)
    assert sum(loo["chosen"].values()) == 5 and loo["accuracy"] == pytest.approx(0.8)  # bỏ câu 0.2 → ngưỡng 0.15


# ---------------------------------------------------------------- trên run


@pytest.fixture
def lay(tmp_path):
    lay = make_layout(tmp_path)
    write_run(lay, "full-given", 1, [
        result(NOISE.id, GOOD, draft=BAD, passages=["d1", "g1"], cited=["g1"]),
        result(REFUSAL.id, REFUSAL_TEXT, passages=["a1"]),
        result(INTEGRATION.id, KP12, passages=["k1", "k2", "k3"], cited=["k1"]),
    ])
    write_run(lay, "rag1-given", 1, [
        result(NOISE.id, GOOD, passages=["d1", "g1"]),
        result(REFUSAL.id, "Năm 1802 [1].", passages=["a1"]),
        result(INTEGRATION.id, None),
    ])
    return lay


def _rows(lay):
    _, refs = gr.collect(gr.discover_runs(lay), ITEMS)
    return refs, am.auto_rows(refs, ITEMS)


def _grades(rows, **change):
    return [{"run": r["run"], "rep": str(r["rep"]), "id": r["id"], "akey": r["akey"], "score": str(r["score"]),
             "covered": r["covered"], **change} for r in rows]


def test_auto_rows_feed_the_m6_report_functions(lay):
    _, rows = _rows(lay)
    cells = rp.aggregate(rows)
    assert cells[("full-given", "all")].mean == pytest.approx((1 + 1 + 2 / 3) / 3)
    assert cells[("rag1-given", "all")].mean == pytest.approx(1 / 3)
    r = {(x["run"], x["id"]): x for x in rows}
    assert r[("full-given", NOISE.id)]["draft_score"] == 0  # bản nháp được chấm riêng
    assert r[("rag1-given", REFUSAL.id)]["trap_used"] is True
    assert r[("rag1-given", INTEGRATION.id)]["verdict"] == "no_answer"
    assert r[("full-given", REFUSAL.id)]["n_syllables"] == 0


def test_attach_grades_checks_answer_and_presence(lay):
    _, rows = _rows(lay)
    assert am.attach_grades(rows, _grades(rows))[0]["gold_score"] == rows[0]["score"]
    with pytest.raises(ValueError, match="khác bản đã chấm"):
        am.attach_grades(rows, _grades(rows, akey="khác"))
    with pytest.raises(ValueError, match="thiếu"):
        am.attach_grades(rows, _grades(rows)[1:])
    with pytest.raises(ValueError, match="chưa có điểm"):
        am.attach_grades(rows, _grades(rows, score=""))


def test_judged_counts_each_answer_once_and_skips_refused_integration(lay):
    write_run(lay, "gate-given", 1, [result(INTEGRATION.id, REFUSAL_TEXT, passages=["k1"])])
    refs, rows = _rows(lay)
    js = am.judged(am.attach_grades(rows, _grades(rows)), refs, ITEMS)
    assert len(js["noise"]) == 1             # hai run ra cùng câu trả lời
    assert len(js["refusal"]) == 2
    assert [j.gold for j in js["integration"]] == [True, True, False]


def test_baseline_report_lists_runs_and_skipped(lay):
    _, rows = _rows(lay)
    md = ar.render_baseline(eval_name="dev", title="T", fingerprint="f" * 64, rows=rows, cells=rp.aggregate(rows),
                            runs=rp.run_rows(rows, {}, "m6"), dvf=rp.draft_vs_final(rows), sec=rp.secondary(rows),
                            comps=[], m6_ranking=[], m6_comps=[], skipped=["m6dev-ft-r1"])
    assert "| `full-given` | D (gốc, Ollama) | given | 100.0 | 100.0 | 66.7 | 88.9 |" in md
    assert "`m6dev-ft-r1`" in md and "So với M6" not in md


def test_paired_directions_match_by_pair_and_scope():
    c = {"a": "x", "b": "y", "scope": "all", "diff": 0.1, "ci_lo": 0.05, "ci_hi": 0.2}
    g = {**c, "diff": "-0.1", "ci_lo": "-0.3", "ci_hi": "0.1"}
    out = ar.paired_directions([c, {**c, "scope": "noise"}], [g])
    assert len(out) == 1 and out[0]["gold"] == -0.1
    assert ar.clear(out[0]["auto_ci"]) and not ar.clear(out[0]["gold_ci"])


# ---------------------------------------------------------------- trên kết quả M6 thật (cần outputs/runs/m6-*)


@pytest.mark.data
def test_thresholds_and_committed_agreement_reproduce():
    """Hai ngưỡng đúng là ngưỡng tốt nhất trên điểm M6, và bảng đã commit dựng lại được."""
    cfg = load_config()
    lay = layout("test", cfg)
    if len(gr.discover_runs(lay)) < 19:
        pytest.skip("chưa có outputs/runs/m6-* (không commit)")
    _, items = load_eval_set(lay.eval_set)
    items = {i.id: i for i in items}
    _, refs = gr.collect(gr.discover_runs(lay), items)
    with open(lay.report_dir / "m6_grades.csv", encoding="utf-8", newline="") as f:
        rows = am.attach_grades(am.auto_rows(refs, items), list(csv.DictReader(f)))
    js = am.judged(rows, refs, items)
    assert am.best_threshold(js["noise"]) == am.NOISE_MIN
    assert am.best_threshold(js["integration"]) == am.KEY_POINT_MIN
    with open(lay.report_dir / "m6a_metric_agreement.csv", encoding="utf-8", newline="") as f:
        saved = [{**r, "chatbot": float(r["chatbot"]), "auto": float(r["auto"])} for r in csv.DictReader(f)]
    assert ar.ranking_rows(rows) == saved


def test_script_skips_partial_runs(tmp_path, monkeypatch, capsys):
    path = PROJECT_ROOT / "scripts" / "m6a_auto_score.py"
    spec = importlib.util.spec_from_file_location("m6a_auto_score", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    lay = make_layout(tmp_path, name="dev")
    write_run(lay, "full-given", 1, [result(NOISE.id, GOOD, passages=["g1"])])
    monkeypatch.setattr(script, "layout", lambda name, cfg: lay)
    monkeypatch.setattr(script, "load_eval_set", lambda path: ({"fingerprint": "f" * 64}, list(ITEMS.values())))
    assert script.main(["--eval", "dev"]) == 1  # chỉ có một run dở → không ra bảng
    assert "m6-full-given-r1" in capsys.readouterr().out
    write_run(lay, "rag1-given", 1, [result(NOISE.id, GOOD, passages=["g1"]), result(REFUSAL.id, REFUSAL_TEXT),
                                     result(INTEGRATION.id, KP12, passages=["k1"])])
    assert script.main(["--eval", "dev"]) == 0
    md = (lay.report_dir / "m6a_dev_baseline.md").read_text(encoding="utf-8")
    assert "Chưa chạy đủ câu" in md and "| `rag1-given` |" in md
