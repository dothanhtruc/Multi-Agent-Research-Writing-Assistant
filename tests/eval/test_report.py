"""Tổng hợp M6: dòng (run, lượt, câu), điểm nhóm theo lượt, dao động, bootstrap ghép cặp, nháp→cuối, lỗi theo bước."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from eval_testkit import INTEGRATION, ITEMS, NOISE, REFUSAL, make_layout, result, write_run  # noqa: E402

from agents.common import REFUSAL_TEXT  # noqa: E402
from eval import grading as gr  # noqa: E402
from eval import report as rp  # noqa: E402

FP = "f" * 64
GOOD_NOISE = "Huế là kinh đô từ năm 1802 đến năm 1945 [2]."
BAD_NOISE = "Huế là kinh đô từ thời nhà Lý [1]."


def _grade_all(lay, verdict_of):
    """Chấm giả mọi gói: verdict_of(group, text) → (verdict, covered)."""
    gr.export_packets(lay, ITEMS, FP, seed=42, repeat_frac=0)
    state = gr.GradingState.load(gr.state_path(lay))
    for packet, meta in state.packets.items():
        if (lay.grading_dir / "grades" / f"{packet}.jsonl").exists():
            continue
        recs = []
        for gid in meta["ids"]:
            it = state.items[gid]
            verdict, covered = verdict_of(it["group"], state.answers[it["akey"]]["text"])
            rec = {"id": gid, "verdict": verdict, "reason": "test"}
            if it["group"] == "integration":
                rec.update(covered=covered, error=False)
            recs.append(rec)
        gr.import_returned(lay, ITEMS, "\n".join(json.dumps(r, ensure_ascii=False) for r in recs), "test")


def _verdicts(group, text):
    if group == "noise":
        return ("correct" if "1802" in text else "incorrect"), []
    if group == "refusal":
        return "answered", []
    return "answered", ([1, 2, 3] if "pantoprazole" in text else [1])


@pytest.fixture
def lay(tmp_path):
    lay = make_layout(tmp_path)
    ctx = ["d1", "g1", "d2"]
    write_run(lay, "full-given", 1, [
        result(NOISE.id, GOOD_NOISE, draft=BAD_NOISE, passages=ctx, cited=["g1"], stop="accepted"),
        result(REFUSAL.id, REFUSAL_TEXT, draft="Năm 1802 [1].", passages=["a1", "a2"], stop="refused", checked=False),
        result(INTEGRATION.id, "Omeprazole, pantoprazole [1][3].", passages=["k1", "k2", "k3"], cited=["k1", "k3"]),
    ])
    write_run(lay, "full-given", 2, [
        result(NOISE.id, BAD_NOISE, passages=ctx, cited=["d1"]),
        result(REFUSAL.id, REFUSAL_TEXT, passages=["a1", "a2"]),
        result(INTEGRATION.id, "Omeprazole, pantoprazole [1][3].", passages=["k1", "k2", "k3"], cited=["k1", "k3"]),
    ])
    write_run(lay, "rag1-given", 1, [
        result(NOISE.id, BAD_NOISE, passages=ctx, cited=["d1"], stop="disabled", checked=False),
        result(REFUSAL.id, "Năm 1802 [1].", passages=["a1", "a2"], stop="disabled", checked=False),
        result(INTEGRATION.id, None),
    ])
    write_run(lay, "full", 1, [
        result(NOISE.id, BAD_NOISE, passages=["d1", "d2"], cited=["d1"], context_source="retriever"),
        result(INTEGRATION.id, "Omeprazole [1].", passages=["k1", "x9"], cited=["k1"], context_source="retriever"),
    ])
    return lay


def _rows(lay, grade=True):
    if grade:
        _grade_all(lay, _verdicts)
    answers, refs = gr.collect(gr.discover_runs(lay), ITEMS)
    return rp.build_rows(refs, ITEMS, gr.load_gradebook(lay))


def test_build_rows_scores_and_deterministic_metrics(lay):
    rows = {(r["run"], r["rep"], r["id"]): r for r in _rows(lay)}
    n = rows[("full-given", 1, NOISE.id)]
    assert n["score"] == 1.0 and n["draft_score"] == 0.0 and n["draft_differs"]
    assert n["gold_rank"] == 2 and n["gold_in_context"] and n["cites_gold"] and n["f1_ref"] > 0.5
    assert rows[("full-given", 2, NOISE.id)]["cites_gold"] is False
    r = rows[("full-given", 1, REFUSAL.id)]
    assert r["verdict"] == "refused" and r["grader"] == "rule" and r["score"] == 1.0 and r["draft_score"] == 0.0
    assert rows[("rag1-given", 1, REFUSAL.id)]["trap_used"] is True
    assert rows[("rag1-given", 1, INTEGRATION.id)]["verdict"] == gr.NO_ANSWER
    assert rows[("rag1-given", 1, INTEGRATION.id)]["score"] == 0.0
    i = rows[("full-given", 1, INTEGRATION.id)]
    assert i["score"] == 1.0 and i["kp_cited"] == pytest.approx(2 / 3, abs=1e-3) and i["kp_in_context"] == 1.0
    f = rows[("full", 1, NOISE.id)]
    assert f["gold_in_context"] is False and f["gold_rank"] is None
    assert rows[("full", 1, INTEGRATION.id)]["kp_in_context"] == pytest.approx(1 / 3, abs=1e-3)


def test_ungraded_rows_and_cells(lay):
    rows = _rows(lay, grade=False)
    cells = rp.aggregate(rows)
    assert cells[("full-given", "noise")].mean is None
    assert cells[("full-given", "refusal")].mean == 1.0  # câu từ chối nguyên văn: điểm theo quy tắc
    text = rp._cell_text(cells[("full-given", "noise")])
    assert text.startswith("chưa đủ điểm")


def test_aggregate_reps_spread_and_flip(lay):
    cells = rp.aggregate(_rows(lay))
    c = cells[("full-given", "noise")]
    assert c.by_rep == {1: 1.0, 2: 0.0} and c.mean == 0.5 and c.spread == 1.0 and c.flip == 1.0
    assert cells[("full-given", "integration")].flip == 0.0
    assert cells[("full-given", "all")].by_rep[1] == pytest.approx(1.0)
    assert cells[("rag1-given", "all")].by_rep == {1: pytest.approx(0.0)}
    assert ("full", "refusal") not in cells  # run retrieved này không có câu từ chối
    assert cells[("full-given", "noise_bkai")].n == 1


def test_paired_bootstrap():
    zero = rp.paired_bootstrap([0.0] * 10, n_boot=500)
    assert zero["lo"] == zero["hi"] == 0.0
    pos = rp.paired_bootstrap([1.0, 0.5, 1.0, 0.0, 1.0, 0.5, 1.0, 1.0], n_boot=2000, seed=1)
    assert pos["lo"] > 0 and pos["p_le_0"] == 0.0
    assert pos == rp.paired_bootstrap([1.0, 0.5, 1.0, 0.0, 1.0, 0.5, 1.0, 1.0], n_boot=2000, seed=1)


def test_comparisons_use_common_questions(lay):
    comps = rp.comparisons(_rows(lay), seed=42)
    c = next(x for x in comps if x["a"] == "full-given" and x["b"] == "rag1-given" and x["scope"] == "all")
    # full-given: trung bình 2 lượt; rag1-given: integration không có câu trả lời = 0 điểm
    assert c["n"] == 3 and c["score_a"] == pytest.approx((0.5 + 1.0 + 1.0) / 3, abs=1e-3)
    assert c["score_b"] == pytest.approx(0.0) and c["wins"] == 3
    # bản nháp Writer: noise trùng nhau (BAD_NOISE ở cả hai); refusal khác (lượt 2 của full-given không có nháp riêng);
    # integration của rag1-given lỗi chạy → không tính là trùng
    assert c["same_draft"] == 1
    # điểm nháp: noise 0 − 0; refusal (0 + 1)/2 − 0; integration 1 − 0 (không có câu trả lời = 0)
    assert c["draft_diff"] == pytest.approx((0 + 0.5 + 1.0) / 3, abs=1e-3)
    assert not any(x["a"] == "ft" for x in comps)  # run chưa có thì bỏ


def test_sensitivity_drops_flagged_questions(lay):
    rows = _rows(lay)
    assert rp.sensitivity(rows, ["khong-co-cau-nay"], seed=42) == {"dropped": []}
    sens = rp.sensitivity(rows, [NOISE.id, "khong-co-cau-nay"], seed=42)
    assert sens["dropped"] == [NOISE.id]
    tot = {t["run"]: t for t in sens["totals"]}
    assert tot["full-given"]["n"] == 3 and tot["full-given"]["n_kept"] == 2
    # full-given còn refusal (1, 1) và integration (1, 1) → 100; rag1-given còn refusal 0 và integration 0
    assert tot["full-given"]["score_kept"] == pytest.approx(1.0) and tot["rag1-given"]["score_kept"] == pytest.approx(0.0)
    c = next(x for x in sens["comparisons"] if x["a"] == "full-given" and x["b"] == "rag1-given" and x["scope"] == "all")
    assert c["n"] == 3 and c["n_kept"] == 2 and c["diff_kept"] == pytest.approx(1.0)
    assert c["changed"] is False  # thắng ở mọi câu, cả trước và sau khi bỏ
    assert not any(x["scope"] == "noise" for x in sens["comparisons"])  # nhóm có < 2 câu chung thì không so sánh


def test_draft_vs_final_and_failure_steps(lay):
    rows = _rows(lay)
    dvf = {(d["run"], d["group"]): d for d in rp.draft_vs_final(rows)}
    assert dvf[("full-given", "noise")]["better"] == 1 and dvf[("full-given", "refusal")]["better"] == 1
    steps = {(f["run"], f["group"], f["step"]) for f in rp.failure_table(rows)}
    assert ("full", "noise", "Retriever: đoạn gold không có trong ngữ cảnh") in steps
    assert ("full", "integration", "Retriever: thiếu quá nửa ý chính trong ngữ cảnh") in steps
    assert ("rag1-given", "noise", "Writer (không có vòng kiểm tra)") in steps
    assert ("full-given", "noise", "Writer sai, Critic chấp nhận (Critic bỏ sót)") in steps
    assert ("rag1-given", "integration", "lỗi chạy (không có câu trả lời)") in steps


def test_summary_and_csv(lay, tmp_path):
    rows = _rows(lay)
    cells = rp.aggregate(rows)
    runs_tbl = rp.run_rows(rows, {}, "m6")
    assert {(r["run"], r["rep"]) for r in runs_tbl} >= {("full-given", 1), ("full-given", 2)}
    doc = {"items": list(ITEMS), "fingerprint": FP}
    book = gr.load_gradebook(lay)
    text = rp.render_summary(lay=lay, doc=doc, rows=rows, cells=cells, comps=rp.comparisons(rows, 42),
                             dvf=rp.draft_vs_final(rows), fails=rp.failure_table(rows), runs=runs_tbl,
                             sec=rp.secondary(rows), book=book, n_answers=8, n_ungraded=0,
                             sens=rp.sensitivity(rows, [NOISE.id], 42))
    for head in ("## 1.", "## 3.", "## 4.", "## 5.", "## 6.", "## 7.", "## 8.", "## 9.", "## 10."):
        assert head in text
    assert "| `full-given` |" in text and "50.0 ±50.0" in text
    assert "Nháp giống" in text and "| 1/3 | +50.0 |" in text
    rp.write_csv(tmp_path / "g.csv", rows, rp.GRADE_FIELDS)
    res = rp.result_rows(cells)
    assert {"score_r1", "score_r2", "spread", "label_flip"} <= set(res[0])
