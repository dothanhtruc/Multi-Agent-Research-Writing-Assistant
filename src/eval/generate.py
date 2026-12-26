"""Giai đoạn 1 của M6: sinh câu trả lời cho mọi cấu hình của ma trận (eval/matrix.py). Không chấm điểm.

Mỗi (cấu hình, lượt) là một thư mục outputs/runs/<prefix>-<cấu hình>-r<lượt>/ do scripts/run_pipeline.py (hoặc
scripts/m6_closedbook.py) ghi, nên toàn bộ đảm bảo của run_batch giữ nguyên: fsync từng câu, chạy lại là chạy
tiếp, manifest có config + git commit, ngắt mạch khi lỗi liên tiếp. Script này chỉ lo:
- thứ tự: lượt 1 của mọi cấu hình rồi mới tới lượt 2 (dừng giữa chừng vẫn có đủ một lượt để so sánh);
- trước mỗi run, gỡ khỏi VRAM mọi model khác model của run (GPU 4 GB chỉ chứa một model);
- run nào còn câu lỗi thì chạy lại một lần với --retry-errors;
- khoá: mỗi lúc chỉ một tiến trình sinh câu trả lời (một tác vụ GPU);
- ghi log (generate.log) và bảng trạng thái (runs_index.json) trong outputs/m6[/val]/.

    python scripts/m6_generate.py --eval val --dry-run
    python scripts/m6_generate.py --eval test --priority 1
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

import requests

from core.config import PROJECT_ROOT, Config, load_config
from eval.eval_set import load_eval_set
from eval.layout import EVAL_NAMES, EvalLayout, layout
from eval.matrix import RunSpec, models_needed, select_runs
from pipeline.batch import load_manifest, read_inputs, read_results

RUN_PIPELINE = PROJECT_ROOT / "scripts" / "run_pipeline.py"
RUN_CLOSEDBOOK = PROJECT_ROOT / "scripts" / "m6_closedbook.py"


@dataclass(frozen=True)
class PlannedRun:
    spec: RunSpec
    rep: int
    name: str
    run_dir: Path
    input_file: Path


def plan_runs(lay: EvalLayout, specs: list[RunSpec], reps: int | None = None) -> list[PlannedRun]:
    """Lượt 1 của mọi cấu hình, rồi lượt 2... reps ghi đè số lượt của từng cấu hình."""
    if not specs:
        return []
    n_reps = {s.name: (reps if reps is not None else s.reps) for s in specs}
    out = []
    for rep in range(1, max(n_reps.values()) + 1):
        for s in specs:
            if rep <= n_reps[s.name]:
                out.append(PlannedRun(s, rep, lay.run_name(s.name, rep), lay.run_dir(s.name, rep),
                                      lay.input_file(s.mode)))
    return out


@dataclass
class RunStatus:
    n_inputs: int
    done: int        # ok + degraded
    errors: int
    missing: int     # chưa có dòng nào
    counts: dict[str, int]

    @property
    def complete(self) -> bool:
        return self.errors == 0 and self.missing == 0

    @property
    def label(self) -> str:
        if self.complete:
            return "xong"
        if self.done == 0 and self.errors == 0:
            return "chưa chạy"
        return f"dở ({self.done}/{self.n_inputs}, lỗi {self.errors})"


def run_status(run_dir: Path, input_ids: list[str]) -> RunStatus:
    results = read_results(run_dir / "results.jsonl")
    statuses = [results[i].status if i in results else None for i in input_ids]
    counts = Counter(s for s in statuses if s is not None)
    return RunStatus(n_inputs=len(input_ids), done=counts["ok"] + counts["degraded"], errors=counts["error"],
                     missing=statuses.count(None), counts=dict(counts))


def build_command(run: PlannedRun, *, python: str = sys.executable, config: str | None = None,
                  retry_errors: bool = False) -> list[str]:
    script = RUN_CLOSEDBOOK if run.spec.mode == "closedbook" else RUN_PIPELINE
    cmd = [python, str(script), "--input", str(run.input_file), "--name", run.name]
    if config:
        cmd += ["--config", config]
    for item in run.spec.set_args():
        cmd += ["--set", item]
    if retry_errors:
        cmd.append("--retry-errors")
    return cmd


# ---------------------------------------------------------------- Ollama


class Ollama:
    """Các lệnh quản lý model của Ollama (không qua wrapper M0, vì đây không phải lời gọi sinh)."""

    def __init__(self, base_url: str, timeout: float = 60):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def available(self) -> set[str]:
        tags = requests.get(f"{self.base_url}/api/tags", timeout=self.timeout).json().get("models", [])
        return {m.get("name") or m.get("model") for m in tags}

    def loaded(self) -> list[str]:
        ps = requests.get(f"{self.base_url}/api/ps", timeout=self.timeout).json().get("models", [])
        return [m.get("name") or m.get("model") for m in ps]

    def unload(self, model: str) -> None:
        requests.post(f"{self.base_url}/api/generate", json={"model": model, "keep_alive": 0}, timeout=self.timeout)

    def keep_only(self, model: str) -> list[str]:
        """Gỡ mọi model đang nạp khác `model`; trả danh sách đã gỡ."""
        others = [m for m in self.loaded() if m != model]
        for m in others:
            self.unload(m)
        return others


# ---------------------------------------------------------------- khoá, log, index


@contextmanager
def exclusive_lock(path: Path) -> Iterator[None]:
    """Khoá tiến trình bằng khoá file của hệ điều hành: tự nhả khi tiến trình chết, không để lại khoá treo."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+")
    try:
        try:
            if os.name == "nt":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise RuntimeError(f"đang có một tiến trình m6_generate khác giữ {path}") from e
        yield
    finally:
        f.close()


class Tee:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f: TextIO = open(path, "a", encoding="utf-8")

    def __call__(self, line: str = "") -> None:
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()


def update_index(path: Path, run: PlannedRun, status: RunStatus, **extra: Any) -> None:
    index = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"runs": {}}
    manifest = load_manifest(run.run_dir) or {}
    entry = index["runs"].get(run.name, {})
    entry.update(
        run=run.spec.name, rep=run.rep, priority=run.spec.priority, model=run.spec.model, mode=run.spec.mode,
        overrides=run.spec.overrides, run_dir=str(run.run_dir), input=str(run.input_file),
        config_sha1=manifest.get("config_sha1"), n_inputs=status.n_inputs, counts=status.counts,
        complete=status.complete, updated=datetime.now().isoformat(timespec="seconds"), **extra,
    )
    index["runs"][run.name] = entry
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def stream(cmd: list[str], log: Callable[[str], None]) -> int:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", env=env)
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            log("    " + line.rstrip("\n"))
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait(timeout=30)
        raise


# ---------------------------------------------------------------- main


def check_inputs(lay: EvalLayout) -> dict[str, list[str]]:
    """Fingerprint input khớp bộ câu; trả id câu theo chế độ."""
    doc, _ = load_eval_set(lay.eval_set)
    meta_path = lay.inputs_dir / "meta.json"
    if not meta_path.exists():
        raise SystemExit(f"chưa có {meta_path}: chạy scripts/m6_build_eval_set.py --eval {lay.name}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("eval_fingerprint") != doc["fingerprint"]:
        raise SystemExit(f"input ở {lay.inputs_dir} không khớp {lay.eval_set}: chạy lại scripts/m6_build_eval_set.py")
    return {mode: [it.query.id for it in read_inputs(lay.input_file(mode))]
            for mode in ("given", "retrieved", "closedbook")}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", choices=EVAL_NAMES, required=True)
    ap.add_argument("--priority", type=int, nargs="+", choices=(1, 2, 3), help="mặc định: mọi mức")
    ap.add_argument("--runs", nargs="+", metavar="CẤU_HÌNH", help="chỉ các cấu hình này (tên trong eval/matrix.py)")
    ap.add_argument("--reps", type=int, help="ghi đè số lượt của mọi cấu hình")
    ap.add_argument("--config", help="file YAML thay cho configs/default.yaml (truyền tiếp cho run_pipeline.py)")
    ap.add_argument("--dry-run", action="store_true", help="chỉ in kế hoạch và trạng thái")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    cfg: Config = load_config(args.config)
    lay = layout(args.eval, cfg)
    ids = check_inputs(lay)
    runs = plan_runs(lay, select_runs(args.priority, args.runs), args.reps)
    if not runs:
        print("không có cấu hình nào khớp")
        return 1
    blocked = sorted({r.spec.name for r in runs if r.spec.dev_only})
    if lay.split == "test" and blocked:
        print(f"LỖI: {blocked} chỉ dùng để chọn phương án trên dev, không chạy trên bộ test")
        return 2

    print(f"bộ {lay.name}: {len(runs)} run | given {len(ids['given'])}, retrieved {len(ids['retrieved'])}, "
          f"closedbook {len(ids['closedbook'])} câu")
    for r in runs:
        st = run_status(r.run_dir, ids[r.spec.mode])
        print(f"  {r.name:<26} P{r.spec.priority} {r.spec.model:<28} {r.spec.mode:<10} {st.label}")
    if args.dry_run:
        print("\nlệnh của run đầu tiên chưa xong:")
        todo = [r for r in runs if not run_status(r.run_dir, ids[r.spec.mode]).complete]
        if todo:
            print("  " + " ".join(build_command(todo[0], config=args.config)))
        return 0

    ollama = Ollama(cfg.llm.base_url)
    try:
        missing = [m for m in models_needed([r.spec for r in runs]) if m not in ollama.available()]
    except requests.RequestException as e:
        print(f"không gọi được Ollama ở {cfg.llm.base_url}: {e}")
        return 2
    if missing:
        print(f"Ollama chưa có model {missing} (D: ollama pull; L/F: scripts/m5_create_ollama_model.py)")
        return 2

    log = Tee(lay.root / "generate.log")
    index_path = lay.root / "runs_index.json"
    try:
        with exclusive_lock(lay.root / "generate.lock"):
            log(f"\n=== {datetime.now():%Y-%m-%d %H:%M:%S} m6_generate --eval {lay.name} "
                f"priority={args.priority} runs={args.runs} reps={args.reps}")
            return _run_all(runs, ids, args, ollama, log, index_path)
    except RuntimeError as e:
        print(f"LỖI: {e}")
        return 2
    except KeyboardInterrupt:
        log("Đã ngắt. Chạy lại đúng lệnh để chạy tiếp (run nào xong rồi sẽ được bỏ qua).")
        return 130
    finally:
        log.close()


def _run_all(runs: list[PlannedRun], ids: dict[str, list[str]], args: argparse.Namespace, ollama: Ollama,
             log: Tee, index_path: Path) -> int:
    t_all = time.perf_counter()
    for k, run in enumerate(runs, start=1):
        input_ids = ids[run.spec.mode]
        st = run_status(run.run_dir, input_ids)
        if st.complete:
            log(f"[{k}/{len(runs)}] {run.name}: đã xong ({st.counts}), bỏ qua")
            update_index(index_path, run, st)
            continue
        unloaded = ollama.keep_only(run.spec.model)
        log(f"[{k}/{len(runs)}] {run.name}: {run.spec.model} | {run.spec.mode} | {len(input_ids)} câu | "
            f"{run.spec.overrides or 'config mặc định'}" + (f" | gỡ {unloaded}" if unloaded else ""))
        t0 = time.perf_counter()
        attempts = []
        for retry in (False, True):
            if retry and run_status(run.run_dir, input_ids).complete:
                break
            cmd = build_command(run, config=args.config, retry_errors=retry)
            log("  $ " + " ".join(cmd[1:]))
            code = stream(cmd, log)
            attempts.append(code)
            if code == 2:  # LLM không chạy được hoặc config khác manifest: dừng hẳn, không chạy run sau
                st = run_status(run.run_dir, input_ids)
                update_index(index_path, run, st, exit_codes=attempts)
                log(f"  DỪNG: lệnh trả mã 2 (xem log ở trên)")
                return 2
        st = run_status(run.run_dir, input_ids)
        elapsed = time.perf_counter() - t0
        prev = json.loads(index_path.read_text(encoding="utf-8"))["runs"].get(run.name, {}) \
            if index_path.exists() else {}
        update_index(index_path, run, st, exit_codes=attempts,
                     wall_s=round(prev.get("wall_s", 0.0) + elapsed, 1))
        log(f"  → {st.label} | {st.counts} | {elapsed / 60:.1f} phút")
    log(f"=== xong {len(runs)} run trong {(time.perf_counter() - t_all) / 60:.1f} phút")
    return 0
