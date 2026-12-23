"""Ghi tiến trình train M5: loss CSV từ log_history, trạng thái run, cộng dồn phiên, callback."""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import pytest

from training import runlog

HISTORY = [
    {"loss": 2.1, "grad_norm": 1.5, "learning_rate": 1e-5, "epoch": 0.01, "step": 1, "num_input_tokens_seen": 4000},
    {"loss": 1.9, "grad_norm": 1.1, "learning_rate": 1e-4, "epoch": 0.1, "step": 10, "num_input_tokens_seen": 40000},
    {"eval_loss": 1.8, "eval_runtime": 30.0, "epoch": 0.1, "step": 10},
    {"train_runtime": 100.0, "train_loss": 1.95, "epoch": 0.1, "step": 10},
]


def test_log_rows_kinds_and_baseline():
    rows = runlog.log_rows(HISTORY, baseline={"eval_loss": 2.0, "eval_runtime": 29.0})
    assert [r["kind"] for r in rows] == ["eval_baseline", "train", "train", "eval"]
    assert rows[0]["step"] == 0 and rows[0]["eval_loss"] == 2.0
    assert rows[-1]["eval_loss"] == 1.8


def test_write_loss_csv(tmp_path):
    path = tmp_path / runlog.LOSS_CSV
    runlog.write_loss_csv(path, runlog.log_rows(HISTORY))
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == list(runlog.CSV_FIELDS)
    assert [r["kind"] for r in rows] == ["train", "train", "eval"]
    assert not (tmp_path / (runlog.LOSS_CSV + ".tmp")).exists()


def test_state_identity_guard(tmp_path):
    path = tmp_path / runlog.STATE_FILE
    ident = {"config_hash": "aaa", "code_sha256": "c1"}
    state = runlog.load_or_init_state(path, ident)
    assert state["sessions"] == [] and state["baseline_eval"] is None
    runlog.save_state(path, state)
    assert runlog.load_or_init_state(path, ident)["identity"] == ident
    with pytest.raises(runlog.IdentityMismatch, match="code_sha256"):
        runlog.load_or_init_state(path, {"config_hash": "aaa", "code_sha256": "c2"})


def test_sessions_summary():
    state = {"sessions": []}
    s1 = runlog.start_session(state, resume_from=None, step=0, tokens_seen=0, gpu="Tesla T4")
    runlog.update_session(s1, step=125, tokens_seen=500_000, wall_seconds=900, eval_seconds=100,
                          peak_allocated_gb=10.2, peak_reserved_gb=11.5)
    s2 = runlog.start_session(state, resume_from="checkpoint-125", step=125, tokens_seen=500_000, gpu="Tesla T4")
    runlog.update_session(s2, step=250, tokens_seen=1_000_000, wall_seconds=700, eval_seconds=100,
                          peak_allocated_gb=9.0, peak_reserved_gb=12.0, finished=True)
    summary = runlog.summarize_sessions(state)
    assert summary["n_sessions"] == 2
    assert summary["wall_seconds"] == 1600 and summary["eval_seconds"] == 200
    assert summary["tokens_seen"] == 1_000_000
    assert summary["tokens_per_second"] == round(1_000_000 / 1400, 1)
    assert summary["peak_vram_reserved_gb"] == 12.0
    assert state["sessions"][1]["finished"] is True


def test_update_session_keeps_max_peak():
    s = runlog.start_session({"sessions": []}, resume_from=None, step=0, tokens_seen=0, gpu=None)
    runlog.update_session(s, step=1, tokens_seen=1, wall_seconds=1, eval_seconds=0, peak_allocated_gb=5.0, peak_reserved_gb=6.0)
    runlog.update_session(s, step=2, tokens_seen=2, wall_seconds=2, eval_seconds=0, peak_allocated_gb=4.0, peak_reserved_gb=None)
    assert s["peak_vram_allocated_gb"] == 5.0 and s["peak_vram_reserved_gb"] == 6.0


def test_eval_seconds_since():
    assert runlog.eval_seconds_since(HISTORY, step_start=0) == 30.0
    assert runlog.eval_seconds_since(HISTORY, step_start=10) == 0.0


def test_callback_writes_files(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("torch")
    state = runlog.load_or_init_state(tmp_path / runlog.STATE_FILE, {"config_hash": "x"})
    state["baseline_eval"] = {"eval_loss": 2.0}
    session = runlog.start_session(state, resume_from=None, step=0, tokens_seen=0, gpu=None)
    cb = runlog.make_callback(tmp_path, state, session)
    ts = SimpleNamespace(log_history=HISTORY, global_step=10, num_input_tokens_seen=40000)
    cb.on_log(None, ts, None)
    cb.on_train_end(None, ts, None)
    saved = json.loads((tmp_path / runlog.STATE_FILE).read_text(encoding="utf-8"))
    assert saved["sessions"][0]["step_end"] == 10 and saved["sessions"][0]["finished"] is True
    assert saved["sessions"][0]["eval_seconds"] == 30.0
    text = (tmp_path / runlog.LOSS_CSV).read_text(encoding="utf-8")
    assert text.splitlines()[1].startswith("0,0.0,eval_baseline")
