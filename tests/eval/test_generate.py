"""Sinh câu trả lời M6: ma trận cấu hình, kế hoạch chạy, trạng thái run, lệnh con, closed-book (LLM giả).

test_run_all_end_to_end chạy thật scripts/run_pipeline.py và scripts/m6_closedbook.py bằng subprocess với backend
"fake" (không cần Ollama/GPU), ghi vào thư mục tạm.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from eval_testkit import INTEGRATION, ITEMS, NOISE, REFUSAL, make_layout, result, write_run  # noqa: E402

from core.config import DEFAULT_CONFIG_PATH, load_config  # noqa: E402
from core.llm import FakeLLM, LLMError  # noqa: E402
from core.schemas import Passage, Query  # noqa: E402
from eval import generate as gen  # noqa: E402
from eval import matrix as mx  # noqa: E402
from eval.closedbook import CLOSEDBOOK_REFUSAL, ClosedBookRunner, is_closedbook_refusal  # noqa: E402
from eval.layout import layout  # noqa: E402
from pipeline.batch import PipelineInput, load_manifest, read_results, run_batch, write_inputs  # noqa: E402

# ---------------------------------------------------------------- matrix


def test_matrix_is_consistent():
    names = [r.name for r in mx.RUNS]
    assert len(names) == len(set(names))
    assert {r.mode for r in mx.RUNS} <= {"given", "retrieved", "closedbook"}
    assert {r.model for r in mx.RUNS} == {mx.MODEL_D, mx.MODEL_L, mx.MODEL_F}
    assert all(a in mx.RUN_BY_NAME and b in mx.RUN_BY_NAME for a, b, _ in mx.COMPARISONS)
    assert [r.name for r in mx.RUNS if r.reps == 2] == [r.name for r in mx.RUNS if r.priority == 1]
    assert load_config().llm.model == mx.MODEL_D  # model chính = config mặc định


def test_set_args_roundtrip_through_config():
    spec = mx.RUN_BY_NAME["rag1"]
    args = spec.set_args()
    assert args == ["llm.model=qwen2.5:3b-instruct-q4_K_M", "pipeline.use_planner=false", "pipeline.max_rounds=0"]
    cfg = load_config(overrides=mx.parse_set(args))
    assert cfg.pipeline.use_planner is False and cfg.pipeline.max_rounds == 0
    gate = load_config(overrides=mx.parse_set(mx.RUN_BY_NAME["gate-given"].set_args()))
    assert gate.pipeline.answerability_check is True
    with pytest.raises(ValueError):
        mx.parse_set(["khong_co_dau_bang"])


def test_m6b_matrix_is_separate_from_m6():
    m6 = {r.name for r in mx.RUNS}
    m6b = [r.name for r in mx.M6B_RUNS]
    assert len(m6b) == len(set(m6b)) and not m6 & set(m6b)
    assert all(r.dev_only and r.reps == 1 and r.model == mx.MODEL_D for r in mx.M6B_RUNS)
    assert not any(r.dev_only for r in mx.RUNS)
    assert mx.select_runs() == list(mx.RUNS)  # không gọi tên thì không bao giờ chạy phương án M6b
    assert mx.select_runs([1, 2, 3]) == list(mx.RUNS)
    assert [r.name for r in mx.select_runs(None, ["v1", "rag1"])] == ["rag1", "v1"]
    # v0 đúng là rag1/rag1-given chạy lại
    assert [mx.RUN_BY_NAME[n].set_args() for n in ("v0",)] == [mx.RUN_BY_NAME["rag1"].set_args()]
    cfg = load_config(overrides=mx.parse_set(mx.RUN_BY_NAME["v3-given"].set_args()))
    assert cfg.agents.writer.template == "writer_v7" and cfg.agents.writer.max_tokens == 768


def test_dev_only_runs_are_refused_on_test(monkeypatch, capsys):
    from eval import generate as gen

    monkeypatch.setattr(gen, "check_inputs", lambda lay: {"given": [], "retrieved": [], "closedbook": []})
    monkeypatch.setattr(gen, "Ollama", lambda *a: pytest.fail("không được gọi Ollama"))
    assert gen.main(["--eval", "test", "--runs", "v1"]) == 2
    assert "không chạy trên bộ test" in capsys.readouterr().out
    assert gen.main(["--eval", "dev", "--runs", "v1", "--dry-run"]) == 0


def test_select_runs():
    assert [r.name for r in mx.select_runs([3])] == ["closedbook"]
    assert [r.name for r in mx.select_runs(None, ["ft", "full"])] == ["full", "ft"]
    with pytest.raises(ValueError, match="khongco"):
        mx.select_runs(None, ["khongco"])


# ---------------------------------------------------------------- kế hoạch, trạng thái, lệnh


def test_plan_runs_rep_major_order(tmp_path):
    lay = make_layout(tmp_path)
    plan = gen.plan_runs(lay, mx.select_runs([1, 3]))
    names = [p.name for p in plan]
    assert names[:7] == ["m6-full-r1", "m6-rag1-r1", "m6-full-given-r1", "m6-rag1-given-r1", "m6-base-given-r1",
                         "m6-ft-given-r1", "m6-closedbook-r1"]
    assert names[7:] == [n.replace("-r1", "-r2") for n in names[:6]]
    assert plan[-1].input_file == lay.input_file("given")
    assert [p.name for p in gen.plan_runs(lay, mx.select_runs(None, ["full"]), reps=3)] == \
        ["m6-full-r1", "m6-full-r2", "m6-full-r3"]


def test_run_status(tmp_path):
    lay = make_layout(tmp_path)
    ids = list(ITEMS)
    assert gen.run_status(lay.run_dir("full", 1), ids).label == "chưa chạy"
    write_run(lay, "full", 1, [result(NOISE.id, "a"), result(REFUSAL.id, None)])
    st = gen.run_status(lay.run_dir("full", 1), ids)
    assert (st.done, st.errors, st.missing, st.complete) == (1, 1, 1, False)
    write_run(lay, "full", 1, [result(REFUSAL.id, "b"), result(INTEGRATION.id, "c")])  # retry ghi thêm dòng
    assert gen.run_status(lay.run_dir("full", 1), ids).complete


def test_build_command(tmp_path):
    lay = make_layout(tmp_path)
    full, cb = gen.plan_runs(lay, mx.select_runs(None, ["rag1", "closedbook"]), reps=1)
    cmd = gen.build_command(full, python="py", config="c.yaml", retry_errors=True)
    assert cmd[:2] == ["py", str(gen.RUN_PIPELINE)] and cmd[-1] == "--retry-errors"
    assert ["--name", "m6-rag1-r1"] == cmd[cmd.index("--name"):cmd.index("--name") + 2]
    assert "pipeline.use_planner=false" in cmd and ["--config", "c.yaml"] == cmd[6:8]
    assert gen.build_command(cb, python="py")[1] == str(gen.RUN_CLOSEDBOOK)


def test_check_inputs_detects_stale_inputs(tmp_path):
    cfg = load_config(overrides={"paths": {"outputs": str(tmp_path / "out")}})
    lay = layout("val", cfg)
    lay.root.mkdir(parents=True)
    _write_eval_set(lay)
    with pytest.raises(SystemExit, match="m6_build_eval_set"):
        gen.check_inputs(lay)
    _write_inputs(lay)
    assert gen.check_inputs(lay)["closedbook"] == [NOISE.id, INTEGRATION.id]
    _write_inputs(lay, "b" * 64)
    with pytest.raises(SystemExit, match="không khớp"):
        gen.check_inputs(lay)


def test_exclusive_lock(tmp_path):
    with gen.exclusive_lock(tmp_path / "x.lock"):
        with pytest.raises(RuntimeError, match="tiến trình"):
            with gen.exclusive_lock(tmp_path / "x.lock"):
                pass
    with gen.exclusive_lock(tmp_path / "x.lock"):  # nhả khoá rồi thì lấy lại được
        pass


# ---------------------------------------------------------------- closed-book


def test_closedbook_runner_answers_and_detects_refusal(tmp_path):
    cfg = load_config()
    llm = FakeLLM(responses=["Huế là kinh đô từ 1802 đến 1945.", CLOSEDBOOK_REFUSAL + " Xin lỗi."])
    runner = ClosedBookRunner(cfg, llm=llm)
    q = Query(id="q1", text="Huế là kinh đô khi nào?")
    res = runner.run(q)
    assert res.status == "ok" and res.stop_reason == "disabled" and not res.final.refused and res.llm_calls == 1
    prompt, params = llm.calls[0]
    assert "Huế là kinh đô khi nào?" in prompt and CLOSEDBOOK_REFUSAL in params["system"]
    assert params["temperature"] == cfg.agents.writer.temperature and params["seed"] == cfg.seed
    assert runner.run(q).final.refused
    assert is_closedbook_refusal("tôi không biết câu trả lời cho câu hỏi này")
    with pytest.raises(ValueError):
        runner.run(q, [Passage(id="p", text="x", source="t")])


def test_closedbook_runner_retries_then_errors():
    cfg = load_config(overrides={"pipeline": {"retry_backoff_s": 0, "llm_retries": 1}})
    calls = {"n": 0}

    def flaky(prompt, params):
        calls["n"] += 1
        if calls["n"] == 1:
            raise LLMError("tạm lỗi")
        return "Trả lời."

    res = ClosedBookRunner(cfg, llm=FakeLLM(fn=flaky)).run(Query(id="q", text="?"))
    assert res.status == "ok" and res.llm_calls == 2 and "llm_retry" in res.warnings
    dead = ClosedBookRunner(cfg, llm=FakeLLM(fn=lambda p, k: (_ for _ in ()).throw(LLMError("tắt"))))
    res = dead.run(Query(id="q", text="?"))
    assert res.status == "error" and res.final is None and res.stop_reason == "error" and res.llm_calls == 2


def test_closedbook_runner_works_with_run_batch(tmp_path):
    cfg = load_config()
    runner = ClosedBookRunner(cfg, llm=FakeLLM(responses=["Trả lời."]))
    other = load_config(overrides={"agents": {"writer": {"max_tokens": 100}}})
    assert ClosedBookRunner(other, llm=FakeLLM()).config_sha1 != runner.config_sha1
    items = [PipelineInput(query=Query(id=f"q{i}", text="?")) for i in range(3)]
    summary = run_batch(runner, items, tmp_path / "run", source={"kind": "test"})
    assert summary.counts == {"ok": 3}
    assert load_manifest(tmp_path / "run")["config_sha1"] == runner.config_sha1
    assert len(read_results(tmp_path / "run" / "results.jsonl")) == 3


# ---------------------------------------------------------------- chạy thật bằng subprocess, backend giả


def _write_eval_set(lay):
    from eval.eval_set import fingerprint

    items = list(ITEMS.values())
    doc = {"fingerprint": fingerprint(items), "items": [it.model_dump(mode="json") for it in items]}
    lay.eval_set.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")


def _write_inputs(lay, fp=None):
    """fp=None → fingerprint đúng của bộ câu; chuỗi khác → input cũ (không khớp)."""
    lay.inputs_dir.mkdir(parents=True, exist_ok=True)
    from eval.eval_set import load_eval_set

    real_fp = load_eval_set(lay.eval_set)[0]["fingerprint"]
    q = {it.id: Query(id=it.id, text=it.question) for it in ITEMS.values()}
    given = [PipelineInput(query=q[i], passages=[Passage(id=f"{i}-p{k}", text=f"Tài liệu {k} của {i}.", source="t")
                                                 for k in range(2)]) for i in ITEMS]
    write_inputs(lay.input_file("given"), given)
    write_inputs(lay.input_file("retrieved"), [PipelineInput(query=q[i]) for i in ITEMS])
    write_inputs(lay.input_file("closedbook"), [PipelineInput(query=q[i]) for i in (NOISE.id, INTEGRATION.id)])
    meta = {"eval_fingerprint": fp or real_fp}
    (lay.inputs_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


class _NoOllama:
    def keep_only(self, model):
        return []


def test_run_all_end_to_end(tmp_path):
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["llm"]["backend"] = "fake"
    raw["paths"]["outputs"] = str(tmp_path / "out")
    raw["paths"]["logs"] = str(tmp_path / "out" / "logs")
    cfg_path = tmp_path / "fake.yaml"
    cfg_path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    cfg = load_config(cfg_path)
    lay = layout("val", cfg)
    lay.root.mkdir(parents=True)
    _write_eval_set(lay)
    _write_inputs(lay)
    ids = gen.check_inputs(lay)
    runs = gen.plan_runs(lay, mx.select_runs(None, ["rag1-given", "closedbook"]), reps=1)
    log = gen.Tee(lay.root / "generate.log")
    try:
        code = gen._run_all(runs, ids, argparse.Namespace(config=str(cfg_path)), _NoOllama(), log,
                            lay.root / "runs_index.json")
    finally:
        log.close()
    assert code == 0
    for run in runs:
        st = gen.run_status(run.run_dir, ids[run.spec.mode])
        assert st.complete, (run.name, st)
        manifest = load_manifest(run.run_dir)
        assert manifest["model"] == "fake"
    index = json.loads((lay.root / "runs_index.json").read_text(encoding="utf-8"))
    assert index["runs"]["m6val-rag1-given-r1"]["complete"] and index["runs"]["m6val-closedbook-r1"]["n_inputs"] == 2
    # chạy lại: run xong rồi thì bỏ qua, không gọi lệnh con
    log = gen.Tee(lay.root / "generate.log")
    try:
        assert gen._run_all(runs, ids, argparse.Namespace(config=str(cfg_path)), _NoOllama(), log,
                            lay.root / "runs_index.json") == 0
    finally:
        log.close()
    assert (lay.root / "generate.log").read_text(encoding="utf-8").count("đã xong") == 2
