"""M5 — ghi tiến trình train lên Drive: loss CSV và trạng thái các phiên (chạy tiếp sau khi Colab bị ngắt).

Trong thư mục run (`MyDrive/multiagent_m5/runs/<run>/`):

- `run_state.json`: `identity` (hash cấu hình, hash code, hash tập con...) + eval loss của base trước khi train
  + danh sách phiên (bắt đầu, checkpoint chạy tiếp, step, thời gian, token, VRAM đỉnh). Chạy tiếp chỉ khi
  `identity` trùng, để một run không trộn hai cấu hình hoặc hai phiên bản code.
- `m5_loss.csv`: dựng lại từ `TrainerState.log_history` mỗi lần log/eval/save. Khi chạy tiếp, log_history được
  nạp từ checkpoint nên CSV luôn khớp quỹ đạo thực sự được dùng (log sau checkpoint cuối của phiên bị ngắt bị bỏ).

Hàm thuần chỉ dùng thư viện chuẩn; `make_callback` import transformers/torch khi gọi (chỉ trên Colab).
"""

from __future__ import annotations

import csv
import json
import os
import time
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOSS_CSV = "m5_loss.csv"
STATE_FILE = "run_state.json"
CSV_FIELDS = ("step", "epoch", "kind", "loss", "eval_loss", "learning_rate", "grad_norm", "num_input_tokens_seen", "eval_runtime")


class IdentityMismatch(RuntimeError):
    """Thư mục run đã có trạng thái của một cấu hình/code khác."""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- loss CSV


def log_rows(log_history: Iterable[Mapping[str, Any]], baseline: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """log_history của Trainer → dòng CSV. `kind`: eval_baseline (step 0, trước khi train) / train / eval."""
    rows: list[dict[str, Any]] = []
    if baseline:
        rows.append({"step": 0, "epoch": 0.0, "kind": "eval_baseline",
                     "eval_loss": baseline.get("eval_loss"), "eval_runtime": baseline.get("eval_runtime")})
    for entry in log_history:
        if "eval_loss" in entry:
            kind = "eval"
        elif "loss" in entry:
            kind = "train"
        else:  # dòng tổng kết cuối (train_runtime, train_loss...) nằm trong m5_train_config.json
            continue
        row = {k: entry[k] for k in CSV_FIELDS if k in entry}
        row["kind"] = kind
        rows.append(row)
    return rows


def _atomic_write(path: Path, write) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        write(f)
    os.replace(tmp, path)


def write_loss_csv(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    def write(f):
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    _atomic_write(Path(path), write)


# ---------------------------------------------------------------- trạng thái run


def load_or_init_state(path: str | Path, identity: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {"identity": dict(identity), "created": now_iso(), "baseline_eval": None, "sessions": []}
    state = json.loads(path.read_text(encoding="utf-8"))
    if state["identity"] != dict(identity):
        diff = sorted(k for k in set(state["identity"]) | set(identity) if state["identity"].get(k) != identity.get(k))
        raise IdentityMismatch(
            f"{path.parent.name}: khác lần chạy trước ở {diff}, không train tiếp. "
            "Xem src/training/README.md (Xử lý sự cố) trước khi xoá gì."
        )
    return state


def save_state(path: str | Path, state: Mapping[str, Any]) -> None:
    _atomic_write(Path(path), lambda f: json.dump(state, f, ensure_ascii=False, indent=2))


def start_session(state: dict[str, Any], *, resume_from: str | None, step: int, tokens_seen: int, gpu: str | None) -> dict[str, Any]:
    session = {
        "started": now_iso(),
        "gpu": gpu,
        "resume_from": resume_from,
        "step_start": step,
        "step_end": step,
        "tokens_seen_start": tokens_seen,
        "tokens_seen_end": tokens_seen,
        "wall_seconds": 0.0,
        "eval_seconds": 0.0,
        "peak_vram_allocated_gb": None,
        "peak_vram_reserved_gb": None,
        "finished": False,
    }
    state["sessions"].append(session)
    return session


def update_session(session: dict[str, Any], *, step: int, tokens_seen: int, wall_seconds: float,
                   eval_seconds: float, peak_allocated_gb: float | None, peak_reserved_gb: float | None,
                   finished: bool = False) -> None:
    session.update(step_end=step, tokens_seen_end=tokens_seen, wall_seconds=round(wall_seconds, 1),
                   eval_seconds=round(eval_seconds, 1), finished=finished, updated=now_iso())
    for key, value in (("peak_vram_allocated_gb", peak_allocated_gb), ("peak_vram_reserved_gb", peak_reserved_gb)):
        if value is not None:
            session[key] = round(max(value, session.get(key) or 0.0), 2)


def eval_seconds_since(log_history: Iterable[Mapping[str, Any]], step_start: int) -> float:
    """Tổng eval_runtime của các lần eval sau step_start (thời gian eval xen trong train)."""
    return sum(e.get("eval_runtime", 0.0) for e in log_history if "eval_loss" in e and e.get("step", 0) > step_start)


def summarize_sessions(state: Mapping[str, Any]) -> dict[str, Any]:
    """Cộng dồn các phiên: thời gian, token, tốc độ (token không tính padding / giây train không kể eval), VRAM đỉnh.

    Phần của một phiên bị ngắt sau checkpoint cuối vẫn được tính vào thời gian (đã tiêu tốn) dù step bị chạy lại.
    """
    sessions = state["sessions"]
    wall = sum(s["wall_seconds"] for s in sessions)
    evals = sum(s["eval_seconds"] for s in sessions)
    tokens = sum(s["tokens_seen_end"] - s["tokens_seen_start"] for s in sessions)
    train_only = wall - evals
    peaks = [s["peak_vram_reserved_gb"] for s in sessions if s["peak_vram_reserved_gb"] is not None]
    peaks_alloc = [s["peak_vram_allocated_gb"] for s in sessions if s["peak_vram_allocated_gb"] is not None]
    return {
        "n_sessions": len(sessions),
        "wall_seconds": round(wall, 1),
        "eval_seconds": round(evals, 1),
        "tokens_seen": tokens,
        "tokens_per_second": round(tokens / train_only, 1) if train_only > 0 else None,
        "peak_vram_reserved_gb": max(peaks) if peaks else None,
        "peak_vram_allocated_gb": max(peaks_alloc) if peaks_alloc else None,
    }


# ---------------------------------------------------------------- callback (Colab)


def make_callback(run_dir: str | Path, state: dict[str, Any], session: dict[str, Any]):
    """TrainerCallback ghi m5_loss.csv và run_state.json lên Drive sau mỗi lần log/eval/save và khi kết thúc."""
    import torch
    from transformers import TrainerCallback

    run_dir = Path(run_dir)
    started = time.time()

    class ProgressRecorder(TrainerCallback):
        def _flush(self, ts, finished: bool = False) -> None:
            write_loss_csv(run_dir / LOSS_CSV, log_rows(ts.log_history, state.get("baseline_eval")))
            cuda = torch.cuda.is_available()
            update_session(
                session,
                step=ts.global_step,
                tokens_seen=int(ts.num_input_tokens_seen or 0),
                wall_seconds=time.time() - started,
                eval_seconds=eval_seconds_since(ts.log_history, session["step_start"]),
                peak_allocated_gb=torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
                peak_reserved_gb=torch.cuda.max_memory_reserved() / 2**30 if cuda else None,
                finished=finished,
            )
            save_state(run_dir / STATE_FILE, state)

        def on_log(self, args, ts, control, **kwargs):
            self._flush(ts)

        def on_save(self, args, ts, control, **kwargs):
            self._flush(ts)

        def on_train_end(self, args, ts, control, **kwargs):
            self._flush(ts, finished=True)

    return ProgressRecorder()
