"""M6d: bảng tổng kết chỉ đọc kết quả đã lưu, khớp với các bảng đã công bố, và v2 đúng là rag1 của M6."""

import csv
import json

import pytest

from core.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from eval import m6d
from eval.report import comparisons
from eval.review import FLAGGED_POST_HOC

RESULTS = PROJECT_ROOT / "docs" / "results"
RUNS = PROJECT_ROOT / "outputs" / "runs"


def read(name):
    with open(RESULTS / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def row(run, i, score, draft=None, group="noise", refused=False, rep=1, stop="accepted"):
    return {"run": run, "id": i, "rep": rep, "group": group, "subtype": group + "_x", "score": score,
            "draft_score": score if draft is None else draft, "akey": f"{i}{score}", "dkey": f"{i}{draft}",
            "refused": refused, "stop_reason": stop}


# ---------------------------------------------------------------- hàm


def test_config_diff():
    a = {"p": {"x": 1, "y": 2}, "q": 3}
    assert m6d.config_diff(a, a) == {}
    assert m6d.config_diff(a, {"p": {"x": 1, "y": 5, "z": 6}, "q": 3}) == {"p.y": (2, 5), "p.z": (None, 6)}


def test_direction():
    assert [m6d.direction(*x) for x in ((1, 2), (-1, -2), (1, -2), (0, 2), (1, 0))] == \
        ["cùng", "cùng", "ngược", "bằng 0", "bằng 0"]


def test_paired_same_as_m6_comparisons_and_accepts_subtype():
    rows = [row(r, f"q{k}", s, d) for r, vals in (("a", [(1, 0), (0, 0), (.5, 1)]), ("b", [(0, 0), (0, 1), (1, 1)]))
            for k, (s, d) in enumerate(vals)]
    ref = comparisons(rows, 42, (("a", "b", ""),))[0]
    got = m6d.paired(rows, "a", "b", "noise_x", 42)
    assert {k: pytest.approx(v, abs=1e-4) for k, v in got.items()} == {k: ref[k] for k in got}
    assert m6d.paired(rows, "a", "b", "refusal", 42) is None


def test_refusal_counts_first_rep_only():
    rows = [row("a", "q1", 0, refused=True), row("a", "q1", 0, refused=True, rep=2), row("a", "q2", 1),
            row("a", "q3", 1, group="refusal", refused=True), row("b", "q1", 0, refused=True)]
    assert m6d.refusal_counts(rows, ["a"]) == {"refusal": (1, 1), "noise": (1, 2), "integration": (0, 0)}


def test_critic_table():
    rows = [row("a", "q1", 0.0), row("a", "q2", 0.0, 1.0, stop="refused"), row("a", "q3", 1.0, 0.0)]
    t = next(r for r in m6d.critic_table(rows, ["a"]) if r["group"] == "noise")
    assert (t["n"], t["not_full"], t["accepted"], t["better"], t["worse"]) == (3, 2, 1, 1, 1)


# ---------------------------------------------------------------- v2 = rag1


@pytest.mark.parametrize("run", ["rag1-r1", "rag1-r2", "rag1-given-r1", "rag1-given-r2"])
def test_test_runs_used_selected_config(run):
    path = RUNS / f"m6-{run}"
    if not (path / "manifest.json").exists():
        pytest.skip("không có outputs/runs (gitignore)")
    man = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    want = load_config(DEFAULT_CONFIG_PATH.parent / "m6b.yaml").model_dump(mode="json", exclude={"paths"})
    diff = m6d.config_diff(man["config"], want)
    assert diff.pop("agents.writer.template") == (None, "writer")  # trường thêm ở M6b, mặc định = prompt cũ
    if "given" in run:
        assert diff == {"pipeline.use_planner": (True, False)}
        steps = {s["step"] for line in open(path / "results.jsonl", encoding="utf-8") for s in json.loads(line)["steps"]}
        assert steps == {"context", "writer"}  # Planner không chạy nên khác biệt trên không có tác dụng
    else:
        assert diff == {} and man["config_sha1"] == "39c6bd6f020f"


# ---------------------------------------------------------------- bảng đã sinh khớp với bảng đã công bố


def test_v1_v2_is_m6_comparison_with_sign_flipped():
    ref = {(r["a"], r["scope"]): r for r in read("m6_comparisons.csv") if r["b"] in ("rag1", "rag1-given")}
    got = [r for r in read("m6d_test_v1_v2.csv") if ("full" + m6d.MODES[r["mode"]], r["scope"]) in ref]
    assert len(got) == len(ref) == 8
    for r in got:
        x = ref[("full" + m6d.MODES[r["mode"]], r["scope"])]
        for k, v in (("diff", -float(x["diff"])), ("ci_lo", -float(x["ci_hi"])), ("ci_hi", -float(x["ci_lo"])),
                     ("draft_diff", -float(x["draft_diff"])), ("wins", float(x["losses"])), ("losses", float(x["wins"])),
                     ("v1", float(x["score_a"])), ("v2", float(x["score_b"])), ("n", float(x["n"]))):
            assert float(r[k]) == pytest.approx(v, abs=1.1e-4), (r["mode"], r["scope"], k)


def test_dev_vs_test_matches_published_comparisons():
    for col, name in (("test", "m6_comparisons.csv"), ("dev", "m6a_dev_comparisons.csv")):
        ref = {}
        for r in read(name):
            ref[(r["a"], r["b"], r["scope"])] = float(r["diff"])
            ref[(r["b"], r["a"], r["scope"])] = -float(r["diff"])
        rows = [r for r in read("m6d_dev_vs_test.csv") if (r["a"], r["b"], r["scope"]) in ref]
        assert len(rows) == 16 + 3  # mọi cặp chính + có/không tài liệu; L − D không có trong bảng cũ
        for r in rows:
            assert float(r[col]) == pytest.approx(ref[(r["a"], r["b"], r["scope"])], abs=1.1e-4)


def test_dev_directions_match_published_comparisons():
    got = {r["variant"]: r for r in read("m6d_dev_directions.csv")}
    ref = {r["cand"].upper(): r for r in read("m6b_dev_comparisons.csv")}
    ref |= {m6d.M6C_VARIANTS[r["cand"]]: r for n in ("m6c_dev_comparisons.csv", "m6c_v2_dev_comparisons.csv")
            for r in read(n) if r["base"] == "w-base"}
    assert set(got) == set(ref) == {*(f"V{i}" for i in range(1, 8)), "F", "R", "R2"}
    for name, r in got.items():
        assert r["base"] == ("D" if name.startswith("V") else "L")
        for k in ("gain", "ci_lo", "ci_hi", "noise_diff"):
            assert float(r[k]) == pytest.approx(float(ref[name][k]), abs=1.1e-4), (name, k)
    assert [n for n, r in got.items() if r["passed"] == "True"] == []
    assert got["F"]["passed"] == ""  # tham khảo, không áp tiêu chí


def test_tables_rebuild_from_committed_csv():
    """Dựng lại từ CSV đã commit; CI đã kiểm ở trên nên ở đây chỉ lấy 1 mẫu bootstrap cho nhanh."""
    grades, dev = m6d.read_rows(RESULTS / "m6_grades.csv"), m6d.read_rows(RESULTS / "m6a_dev_scores.csv")
    auto = {(r["run"], r["scope"]): float(r["auto"]) for r in read("m6a_metric_agreement.csv")}
    b = m6d.dev_table(m6d.read_rows(RESULTS / "m6b_dev_scores.csv"), m6d.read_rows(RESULTS / "m6c_v2_dev_scores.csv"),
                      42, n_boot=40)
    for name, rows in (("m6d_test_v1_v2.csv", m6d.v1_v2_table(grades, FLAGGED_POST_HOC, 42, n_boot=40)),
                       ("m6d_dev_vs_test.csv", m6d.direction_table(grades, dev, auto, 42, n_boot=40)),
                       ("m6d_dev_directions.csv", b)):
        # cột phụ thuộc bootstrap
        skip = lambda k: "ci_" in k or k.endswith("_clear")
        want = [{k: v for k, v in r.items() if not skip(k)} for r in read(name)]
        assert [{k: "" if v is None else str(v) for k, v in r.items() if not skip(k)} for r in rows] == want, name


def test_v2_answers_identical_between_reps():
    grades = m6d.read_rows(RESULTS / "m6_grades.csv")
    assert m6d.identical_reps(grades, "rag1") == (84, 84)
    assert m6d.identical_reps(grades, "rag1-given") == (100, 100)
