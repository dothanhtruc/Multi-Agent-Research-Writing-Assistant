"""Chạy batch: ghi từng câu, câu lỗi không chặn câu sau, chạy tiếp sau khi bị ngắt, ngắt mạch, manifest."""

from __future__ import annotations

import csv
import json

import pytest
from pipeline_testkit import P1, P2, FakeClock, ScriptedLLM, chunk

from core.config import load_config
from core.llm import LLMError
from core.schemas import Query
from pipeline import (
    ConfigMismatch,
    Pipeline,
    PipelineInput,
    read_inputs,
    read_results,
    run_batch,
    write_inputs,
)
from pipeline.batch import CSV_FIELDS, MANIFEST_FILE, RESULTS_FILE, load_manifest, repair_tail

ANSWER = "Đồng hồ cát được dùng trên biển từ thế kỷ 14 [1]."
DOWN = LLMError("Không kết nối được Ollama")


def _cfg(**pipeline):
    # tắt Planner và vòng sửa cho gọn: mỗi câu đúng một lần gọi Writer
    return load_config(overrides={"pipeline": {"use_planner": False, "max_rounds": 0, **pipeline}})


def _pipe(writer_outputs, retriever, cfg=None, logger=None):
    clock = FakeClock()
    llm = ScriptedLLM({"writer": list(writer_outputs)})
    return Pipeline(llm, retriever, logger, cfg or _cfg(), clock=clock, sleep=clock.sleep), llm


def _inputs(*ids):
    return [PipelineInput(query=Query(id=i, text=f"Câu hỏi {i} về đồng hồ cát?")) for i in ids]


def _lines(out):
    return (out / RESULTS_FILE).read_text(encoding="utf-8").splitlines()


def test_writes_results_csv_and_manifest(tmp_path, retriever):
    pipe, llm = _pipe([ANSWER], retriever)
    seen = []
    summary = run_batch(pipe, _inputs("a", "b"), tmp_path, source={"kind": "test"},
                        on_result=lambda r, i, n: seen.append((r.query.id, i, n)))
    assert summary.n_run == 2 and summary.counts == {"ok": 2} and not summary.stopped_early
    assert seen == [("a", 1, 2), ("b", 2, 2)]
    res = read_results(tmp_path / RESULTS_FILE)
    assert list(res) == ["a", "b"] and res["a"].final.text == ANSWER
    rows = list(csv.DictReader(open(tmp_path / "results.csv", encoding="utf-8")))
    assert [r["id"] for r in rows] == ["a", "b"] and list(rows[0]) == CSV_FIELDS
    assert rows[0]["chunk_ids"] == "pa#0 pb#0 pc#0" and rows[0]["source_passage_ids"] == "pa pb pc"
    assert rows[0]["cited_chunk_ids"] == "pa#0" and rows[0]["refused"] == "False"
    m = load_manifest(tmp_path)
    assert m["config_sha1"] == pipe.config_sha1 and m["model"] == "scripted" and m["seed"] == 42
    assert m["sessions"][0]["source"] == {"kind": "test"} and m["sessions"][0]["n_run"] == 2
    assert "paths" not in m["config"]


def test_failed_question_does_not_stop_batch(tmp_path, retriever):
    pipe, _ = _pipe([ANSWER, DOWN, DOWN, ANSWER], retriever)  # câu b: Writer lỗi cả 2 lần thử
    summary = run_batch(pipe, _inputs("a", "b", "c"), tmp_path)
    res = read_results(tmp_path / RESULTS_FILE)
    assert [r.status for r in res.values()] == ["ok", "error", "ok"]
    assert summary.counts == {"ok": 2, "error": 1}


def test_resume_skips_done_questions(tmp_path, retriever):
    pipe, llm = _pipe([ANSWER], retriever)
    run_batch(pipe, _inputs("a", "b"), tmp_path)
    pipe2, llm2 = _pipe([ANSWER], retriever)
    summary = run_batch(pipe2, _inputs("a", "b", "c"), tmp_path)
    assert summary.n_skipped == 2 and summary.n_run == 1 and llm2.n("writer") == 1
    assert len(_lines(tmp_path)) == 3 and list(read_results(tmp_path / RESULTS_FILE)) == ["a", "b", "c"]
    assert len(load_manifest(tmp_path)["sessions"]) == 2


def test_keyboard_interrupt_mid_question_then_resume(tmp_path, retriever):
    pipe, _ = _pipe([ANSWER, KeyboardInterrupt()], retriever)  # Ctrl+C lúc đang chạy câu b
    with pytest.raises(KeyboardInterrupt):
        run_batch(pipe, _inputs("a", "b", "c"), tmp_path)
    assert list(read_results(tmp_path / RESULTS_FILE)) == ["a"]  # câu đang chạy không được ghi
    m = load_manifest(tmp_path)
    assert m["sessions"][0]["interrupted"] is True and m["sessions"][0]["n_run"] == 1
    assert (tmp_path / "results.csv").exists()

    pipe2, llm2 = _pipe([ANSWER], retriever)
    summary = run_batch(pipe2, _inputs("a", "b", "c"), tmp_path)
    assert summary.n_run == 2 and llm2.n("writer") == 2
    assert list(read_results(tmp_path / RESULTS_FILE)) == ["a", "b", "c"] and len(_lines(tmp_path)) == 3


def test_retry_errors_only_when_asked(tmp_path, retriever):
    pipe, _ = _pipe([ANSWER, DOWN, DOWN, ANSWER], retriever)
    run_batch(pipe, _inputs("a", "b", "c"), tmp_path)
    pipe2, llm2 = _pipe([ANSWER], retriever)
    assert run_batch(pipe2, _inputs("a", "b", "c"), tmp_path).n_run == 0  # câu lỗi không tự chạy lại
    summary = run_batch(pipe2, _inputs("a", "b", "c"), tmp_path, retry_errors=True)
    assert summary.n_run == 1 and llm2.n("writer") == 1
    res = read_results(tmp_path / RESULTS_FILE)
    assert res["b"].status == "ok" and len(_lines(tmp_path)) == 4  # dòng cuối của mỗi id thắng


def test_partial_last_line_is_repaired(tmp_path, retriever):
    pipe, _ = _pipe([ANSWER], retriever)
    run_batch(pipe, _inputs("a"), tmp_path)
    with open(tmp_path / RESULTS_FILE, "a", encoding="utf-8") as f:
        f.write('{"run_id": "x", "query": {"id": "b", "te')  # bị kill giữa lúc ghi
    assert list(read_results(tmp_path / RESULTS_FILE)) == ["a"]  # đọc vẫn được
    pipe2, _ = _pipe([ANSWER], retriever)
    run_batch(pipe2, _inputs("a", "b"), tmp_path)
    assert len(_lines(tmp_path)) == 2 and list(read_results(tmp_path / RESULTS_FILE)) == ["a", "b"]
    assert load_manifest(tmp_path)["sessions"][1]["repaired_bytes"] > 0


def test_repair_tail_cases(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_bytes(b'{"a": 1}\n{"b": 2}\n')
    assert repair_tail(p) == 0
    p.write_bytes(b'{"a": 1}\n{"b": ')
    assert repair_tail(p) == 6 and p.read_bytes() == b'{"a": 1}\n'
    p.write_bytes(b'{"a": 1}\n{"b": \n')  # dòng cuối đủ xuống dòng nhưng hỏng
    assert repair_tail(p) == 7 and p.read_bytes() == b'{"a": 1}\n'
    p.write_bytes(b'{"a"')
    assert repair_tail(p) == 4 and p.read_bytes() == b""
    assert repair_tail(tmp_path / "khong-co.jsonl") == 0


def test_config_mismatch_refused_unless_forced(tmp_path, retriever):
    pipe, _ = _pipe([ANSWER], retriever)
    run_batch(pipe, _inputs("a"), tmp_path)
    other, _ = _pipe([ANSWER], retriever, cfg=_cfg(max_rounds=1))
    with pytest.raises(ConfigMismatch):
        run_batch(other, _inputs("a", "b"), tmp_path)
    summary = run_batch(other, _inputs("a", "b"), tmp_path, force=True)
    assert summary.n_run == 1
    sessions = load_manifest(tmp_path)["sessions"]
    assert sessions[0]["config_sha1"] != sessions[1]["config_sha1"]


def test_circuit_breaker_stops_after_consecutive_errors(tmp_path, retriever):
    pipe, llm = _pipe([DOWN], retriever)  # Ollama tắt: mọi câu đều lỗi
    summary = run_batch(pipe, _inputs("a", "b", "c", "d"), tmp_path, max_consecutive_errors=2)
    assert summary.stopped_early and summary.n_run == 2 and summary.counts == {"error": 2}
    assert list(read_results(tmp_path / RESULTS_FILE)) == ["a", "b"]  # c, d chưa có dòng nào


def test_given_context_inputs_need_no_retriever(tmp_path):
    item = PipelineInput(query=Query(id="g", text="Đồng hồ cát?"), passages=[chunk("x", P2), chunk("y", P1)])
    pipe, llm = _pipe(["Từ thế kỷ 14 [2]."], None)
    run_batch(pipe, [item] + _inputs("r"), tmp_path)
    res = read_results(tmp_path / RESULTS_FILE)
    assert res["g"].status == "ok" and res["g"].final.passage_ids == ["y#0"]
    assert res["r"].status == "error" and "retriever" in res["r"].error  # câu cần truy xuất mà không có retriever


def test_invalid_inputs_rejected_before_running(tmp_path, retriever):
    pipe, llm = _pipe([ANSWER], retriever)
    with pytest.raises(ValueError, match="trùng"):
        run_batch(pipe, _inputs("a", "a"), tmp_path)
    bad = PipelineInput(query=Query(id="g", text="?"), passages=[])
    with pytest.raises(ValueError, match="g: passages cho sẵn rỗng"):
        run_batch(pipe, _inputs("a") + [bad], tmp_path)
    assert llm.n("writer") == 0 and not (tmp_path / RESULTS_FILE).exists()


def test_read_write_inputs_both_forms(tmp_path):
    path = tmp_path / "in.jsonl"
    given = PipelineInput(query=Query(id="g", text="Hỏi?"), passages=[chunk("x", P1)])
    write_inputs(path, [Query(id="q", text="Hỏi gì?", metadata={"split": "val"}), given])
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert lines[0] == {"id": "q", "text": "Hỏi gì?", "metadata": {"split": "val"}} and "query" in lines[1]
    items = read_inputs(path)
    assert items[0].passages is None and items[0].query.metadata == {"split": "val"}
    assert items[1].passages[0].id == "x#0"
    path.write_text('{"id": "q"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=":1:"):
        read_inputs(path)
