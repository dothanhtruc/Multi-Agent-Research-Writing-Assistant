"""scripts/run_pipeline.py: parse tham số, --set, chặn split test, chạy batch + chạy tiếp qua CLI với LLM giả."""

from __future__ import annotations

import importlib.util
import json

import pytest
from pipeline_testkit import P1, P2, chunk

from core.config import PROJECT_ROOT, load_config
from core.schemas import Query
from pipeline import PipelineInput, read_results, write_inputs

_spec = importlib.util.spec_from_file_location("run_pipeline", PROJECT_ROOT / "scripts" / "run_pipeline.py")
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)


def test_parse_overrides():
    assert cli.parse_overrides(["pipeline.max_rounds=0", "pipeline.use_planner=false", "retriever.method=hybrid",
                                "agents.writer.temperature=0.5"]) == {
        "pipeline": {"max_rounds": 0, "use_planner": False},
        "retriever": {"method": "hybrid"},
        "agents": {"writer": {"temperature": 0.5}},
    }
    with pytest.raises(ValueError):
        cli.parse_overrides(["pipeline.max_rounds"])


@pytest.mark.parametrize("argv", [
    [],                                               # không có input
    ["--question", "a", "--split", "val"],            # hai nguồn
    ["--split", "test", "--id", "viQuAD-00001"],      # test để dành cho M6
    ["--input", "x.jsonl", "--id", "a"],              # --id cần --split
])
def test_parse_args_rejects(argv):
    with pytest.raises(SystemExit):
        cli.parse_args(argv)


def test_cli_batch_with_fake_llm_and_resume(tmp_path, capsys):
    inp = tmp_path / "in.jsonl"
    write_inputs(inp, [
        PipelineInput(query=Query(id="g1", text="Đồng hồ cát dùng trên biển từ khi nào?"),
                      passages=[chunk("a", P1), chunk("b", P2)]),
        PipelineInput(query=Query(id="g2", text="Dụng cụ đo thời gian cổ nhất là gì?"),
                      passages=[chunk("b", P2)]),
    ])
    out = tmp_path / "run"
    argv = ["--input", str(inp), "--out", str(out), "--set", "llm.backend=fake",
            "--set", f"paths.logs={(tmp_path / 'logs').as_posix()}"]
    assert cli.main(argv) == 0
    res = read_results(out / "results.jsonl")
    assert list(res) == ["g1", "g2"] and all(r.final is not None for r in res.values())
    assert all(r.context.source == "given" for r in res.values())
    assert list((tmp_path / "logs").glob("m4-*.jsonl"))  # log của lần chạy nằm trong paths.logs
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model"] == "fake" and manifest["sessions"][0]["source"]["kind"] == "input"

    capsys.readouterr()
    assert cli.main(argv) == 0  # chạy lại đúng lệnh → bỏ qua câu đã xong
    assert "0 câu đã chạy, 2 câu bỏ qua" in capsys.readouterr().out
    assert len((out / "results.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_cli_single_question_given_needs_no_index(tmp_path, capsys):
    inp = tmp_path / "one.jsonl"
    write_inputs(inp, [PipelineInput(query=Query(id="g1", text="Hỏi?"), passages=[chunk("a", P1)])])
    rc = cli.main(["--input", str(inp), "--name", "x", "--set", "llm.backend=fake",
                   "--set", f"paths.outputs={tmp_path.as_posix()}",
                   "--set", f"paths.logs={(tmp_path / 'logs').as_posix()}"])
    assert rc == 0 and (tmp_path / "runs" / "x" / "results.jsonl").exists()


def test_print_trace_matches_critic_rounds(capsys, retriever):
    """Critique.round là vòng của bản nháp được chấm (0 cho bản Writer); trace phải in đúng critique của từng vòng."""
    from pipeline_testkit import ScriptedLLM, critic_json, plan_json

    from pipeline import Pipeline

    two = "Đồng hồ cát được dùng trên biển từ thế kỷ 14 [1]. Nó do người Ai Cập phát minh [2]."
    llm = ScriptedLLM({"planner": [plan_json(("s1", "Đồng hồ cát", []))], "writer": [two],
                       "critic": [critic_json(("supported", P1), "unsupported_claim"), critic_json(("supported", P1))],
                       "editor": ["Đồng hồ cát được dùng trên biển từ thế kỷ 14 [1]."]})
    res = Pipeline(llm, retriever, None, load_config()).run(Query(id="q", text="Đồng hồ cát?"))
    cli.print_trace(res)
    out = capsys.readouterr().out
    assert "critic  r1" in out and "unsupported_claim/high [cần sửa]" in out.split("critic  r1")[1].splitlines()[0]
    assert "không lỗi" in out.split("critic  r2")[1].splitlines()[0]


def test_print_trace_shows_answerability_gate(capsys, retriever):
    from pipeline_testkit import ScriptedLLM, plan_json, refusal_json

    from pipeline import Pipeline

    llm = ScriptedLLM({"planner": [plan_json(("s1", "Đồng hồ cát", []))],
                       "writer": ["Đồng hồ cát do người Ai Cập phát minh [2]."], "critic_refusal": [refusal_json(False)]})
    cfg = load_config(overrides={"pipeline": {"answerability_check": True}})
    res = Pipeline(llm, retriever, None, cfg).run(Query(id="q", text="Đồng hồ cát?"))
    cli.print_trace(res)
    out = capsys.readouterr().out
    assert "answerability" in out and "KHÔNG có câu trả lời → từ chối" in out
    assert "stop unanswerable" in out and "FINAL (từ chối)" in out


def test_default_out_dir_depends_on_config(tmp_path):
    from pipeline.result import config_fingerprint

    a = config_fingerprint(load_config())
    b = config_fingerprint(load_config(overrides={"pipeline": {"max_rounds": 0}}))
    assert a != b  # đổi config → thư mục mặc định khác, không trộn kết quả


@pytest.mark.data
def test_m3_given_inputs_match_examples():
    from data.store import dataset_dir

    cfg = load_config()
    if not (dataset_dir("vietnamese_rag", cfg) / "train.jsonl").is_file():
        pytest.skip("chưa có data/processed/vietnamese_rag")
    doc = json.loads(cli.M3_EXAMPLES.read_text(encoding="utf-8"))
    items = cli.m3_inputs("given", cfg)
    assert [it.query.id for it in items] == [ex["record_id"] for ex in doc["examples"]]
    for it, ex in zip(items, doc["examples"]):
        assert [p.id for p in it.passages] == ex["passage_ids"]  # đúng thứ tự đã xáo ở M3
        assert it.query.metadata["example"] == ex["id"] and "answer" not in it.query.metadata
    assert all(it.passages is None for it in cli.m3_inputs("retrieved", cfg))
