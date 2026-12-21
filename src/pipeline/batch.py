"""Chạy batch: nhiều câu hỏi qua Pipeline, ghi kết quả từng câu ngay khi xong, chạy tiếp được sau khi bị ngắt.

Thư mục kết quả (CLI mặc định outputs/runs/<tên>/):
    results.jsonl   mỗi dòng một PipelineResult, ghi + flush + fsync ngay khi xong câu
    results.csv     bản phẳng để đọc nhanh, sinh lại từ results.jsonl cuối mỗi lần chạy
    manifest.json   config đầy đủ + sha1, model, seed, git commit, các phiên chạy (run_id, nguồn input, số câu)

Input: list[PipelineInput]. File JSONL đọc bằng read_inputs, mỗi dòng là một trong hai dạng
    {"id": ..., "text": ..., "metadata": {...}}                     Query → truy xuất
    {"query": {...}, "passages": [{"id", "text", "source"}, ...]}   ngữ cảnh cho sẵn

Chạy tiếp: gọi lại với cùng thư mục. Câu đã có kết quả ok/degraded được bỏ qua; câu error chỉ chạy lại khi
retry_errors=True (ghi thêm dòng mới; khi đọc lấy dòng cuối của mỗi id). Dòng cuối dở dang (tiến trình bị
kill lúc đang ghi) được cắt bỏ trước khi ghi tiếp. Config khác manifest → ConfigMismatch, trừ khi force=True.
Ctrl+C: câu đang chạy không được ghi; manifest và CSV vẫn được cập nhật.

Ngắt mạch: max_consecutive_errors câu liên tiếp có status "error" (vd. Ollama bị tắt) → dừng batch; các câu
chưa chạy không có dòng nào nên lần chạy tiếp (kèm retry_errors) sẽ làm nốt.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from core.config import PROJECT_ROOT
from core.schemas import Passage, Query
from pipeline.orchestrator import Pipeline
from pipeline.result import PipelineResult
from pipeline.retrieval import validate_given

RESULTS_FILE = "results.jsonl"
CSV_FILE = "results.csv"
MANIFEST_FILE = "manifest.json"


class PipelineInput(BaseModel):
    """Một câu của batch: passages = None → truy xuất; có passages → ngữ cảnh cho sẵn."""

    query: Query
    passages: list[Passage] | None = None


class ConfigMismatch(RuntimeError):
    """Chạy tiếp vào thư mục kết quả đã có nhưng config khác."""


# ---------------------------------------------------------------- input


def parse_input(obj: dict[str, Any]) -> PipelineInput:
    if "query" in obj:
        return PipelineInput.model_validate(obj)
    return PipelineInput(query=Query.model_validate(obj))


def read_inputs(path: str | Path) -> list[PipelineInput]:
    items = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                items.append(parse_input(json.loads(line)))
            except (ValueError, ValidationError) as e:
                raise ValueError(f"{path}:{n}: dòng input không hợp lệ: {str(e).splitlines()[0]}") from e
    return items


def write_inputs(path: str | Path, items: Iterable[PipelineInput | Query]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for item in items:
            if isinstance(item, Query):
                f.write(item.model_dump_json() + "\n")
            elif item.passages is None:
                f.write(item.query.model_dump_json() + "\n")
            else:
                f.write(item.model_dump_json() + "\n")


def validate_inputs(items: Sequence[PipelineInput]) -> None:
    """Kiểm tra cả batch trước khi chạy câu đầu tiên: id không trùng, ngữ cảnh cho sẵn hợp lệ."""
    ids = [it.query.id for it in items]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError(f"id câu hỏi bị trùng: {dup[:10]}")
    for it in items:
        if it.passages is not None:
            try:
                validate_given(it.passages)
            except ValueError as e:
                raise ValueError(f"{it.query.id}: {e}") from e


# ---------------------------------------------------------------- results.jsonl


def repair_tail(path: Path) -> int:
    """Cắt dòng cuối dở dang (không có xuống dòng hoặc không parse được). Trả số byte đã cắt."""
    if not path.exists():
        return 0
    data = path.read_bytes()
    cut = len(data) if data.endswith(b"\n") else data.rfind(b"\n") + 1
    last_start = data.rfind(b"\n", 0, max(cut - 1, 0)) + 1
    last = data[last_start:cut].strip()
    if last:
        try:
            json.loads(last)
        except ValueError:
            cut = last_start
    if cut < len(data):
        with open(path, "r+b") as f:
            f.truncate(cut)
    return len(data) - cut


def append_result(path: Path, res: PipelineResult) -> None:
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(res.model_dump_json() + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_results(path: str | Path) -> dict[str, PipelineResult]:
    """Kết quả theo id câu hỏi (dòng sau ghi đè dòng trước). Bỏ qua dòng cuối dở dang."""
    path = Path(path)
    out: dict[str, PipelineResult] = {}
    if not path.exists():
        return out
    lines = path.read_text(encoding="utf-8").splitlines()
    for n, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            res = PipelineResult.model_validate_json(line)
        except ValidationError:
            if n == len(lines):
                break  # dòng cuối dở dang
            raise
        out[res.query.id] = res
    return out


# ---------------------------------------------------------------- results.csv

CSV_FIELDS = [
    "id", "status", "stop_reason", "refused", "answerability", "answer", "context", "n_queries", "sub_queries", "n_passages",
    "chunk_ids", "source_passage_ids", "cited_chunk_ids", "num_rounds", "n_edits", "final_checked",
    "latency_s", "llm_calls", "prompt_tokens", "output_tokens", "warnings", "error", "run_id",
]


def result_row(res: PipelineResult) -> dict[str, Any]:
    ctx = res.context
    final = res.final
    return {
        "id": res.query.id,
        "status": res.status,
        "stop_reason": res.stop_reason,
        "refused": None if final is None else final.refused,
        "answerability": res.answerability.decision if res.answerability else "",
        "answer": None if final is None else final.text,
        "context": None if ctx is None else ctx.source,
        "n_queries": None if ctx is None else len(ctx.queries),
        "sub_queries": " | ".join(sq.text for sq in res.plan.sub_queries) if res.plan else "",
        "n_passages": len(res.passages),
        "chunk_ids": " ".join(p.id for p in res.passages),
        "source_passage_ids": " ".join(str(p.metadata.get("passage_id", p.id)) for p in res.passages),
        "cited_chunk_ids": "" if final is None else " ".join(final.passage_ids),
        "num_rounds": None if final is None else final.num_rounds,
        "n_edits": res.n_edits,
        "final_checked": res.final_checked,
        "latency_s": res.latency_s,
        "llm_calls": res.llm_calls,
        "prompt_tokens": res.prompt_tokens,
        "output_tokens": res.output_tokens,
        "warnings": " ".join(res.warnings),
        "error": res.error or "",
        "run_id": res.run_id,
    }


def write_csv(results: Iterable[PipelineResult], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(result_row(r) for r in results)


# ---------------------------------------------------------------- manifest


def git_commit() -> str | None:
    """Commit hiện tại (+dirty nếu có thay đổi chưa commit); None nếu không lấy được."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
                             text=True, timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=PROJECT_ROOT,
                               capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{sha}+dirty" if dirty else sha


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_manifest(out_dir: str | Path) -> dict[str, Any] | None:
    path = Path(out_dir) / MANIFEST_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _manifest(out_dir: Path, pipeline: Pipeline, force: bool) -> dict[str, Any]:
    manifest = load_manifest(out_dir)
    if manifest is None:
        return {
            "created": _now(),
            "model": getattr(pipeline.llm, "model", None),
            "seed": pipeline.cfg.seed,
            "config_sha1": pipeline.config_sha1,
            "config": pipeline.cfg.model_dump(mode="json", exclude={"paths"}),
            "sessions": [],
        }
    if manifest.get("config_sha1") != pipeline.config_sha1 and not force:
        raise ConfigMismatch(
            f"{out_dir} được tạo với config {manifest.get('config_sha1')}, config hiện tại là "
            f"{pipeline.config_sha1}. Dùng thư mục khác, hoặc force=True (--force) nếu cố ý trộn."
        )
    return manifest


# ---------------------------------------------------------------- chạy batch


@dataclass
class BatchSummary:
    out_dir: Path
    n_inputs: int
    n_skipped: int
    n_run: int = 0
    counts: dict[str, int] = field(default_factory=dict)
    stopped_early: bool = False
    run_id: str | None = None


def run_batch(
    pipeline: Pipeline,
    inputs: Iterable[PipelineInput],
    out_dir: str | Path,
    *,
    retry_errors: bool = False,
    max_consecutive_errors: int | None = 3,
    force: bool = False,
    source: dict[str, Any] | None = None,
    on_result: Callable[[PipelineResult, int, int], None] | None = None,
) -> BatchSummary:
    """Chạy các câu chưa có kết quả trong out_dir theo thứ tự input; ghi từng câu ngay khi xong.

    on_result(res, i, n): gọi sau khi câu thứ i (trên n câu cần chạy) đã được ghi, vd. để in tiến độ.
    """
    items = list(inputs)
    validate_inputs(items)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / RESULTS_FILE
    manifest = _manifest(out_dir, pipeline, force)
    repaired = repair_tail(results_path)
    done = read_results(results_path)
    skip = {qid for qid, r in done.items() if r.status != "error" or not retry_errors}
    todo = [it for it in items if it.query.id not in skip]

    session: dict[str, Any] = {
        "run_id": pipeline.run_id, "started": _now(), "git_commit": git_commit(),
        "config_sha1": pipeline.config_sha1, "source": source, "n_inputs": len(items),
        "n_skipped": len(items) - len(todo), "retry_errors": retry_errors, "repaired_bytes": repaired,
    }
    manifest["sessions"].append(session)
    _write_json(out_dir / MANIFEST_FILE, manifest)

    summary = BatchSummary(out_dir=out_dir, n_inputs=len(items), n_skipped=len(items) - len(todo),
                           run_id=pipeline.run_id)
    counts: Counter[str] = Counter()
    consecutive = 0
    try:
        for item in todo:
            res = pipeline.run(item.query, item.passages)
            append_result(results_path, res)
            summary.n_run += 1
            counts[res.status] += 1
            consecutive = consecutive + 1 if res.status == "error" else 0
            if on_result is not None:
                on_result(res, summary.n_run, len(todo))
            if max_consecutive_errors and consecutive >= max_consecutive_errors:
                summary.stopped_early = True
                break
    except KeyboardInterrupt:
        session["interrupted"] = True
        raise
    finally:
        summary.counts = dict(counts)
        session.update(finished=_now(), n_run=summary.n_run, counts=summary.counts,
                       stopped_early=summary.stopped_early)
        _write_json(out_dir / MANIFEST_FILE, manifest)
        write_csv(read_results(results_path).values(), out_dir / CSV_FILE)
    return summary
