"""Ghi input/output của từng agent ra outputs/logs/<run_id>.jsonl.

Mỗi dòng là một bản ghi JSON:
    {"ts", "run_id", "agent", "query_id", "input", "output", "meta", "duration_s", "error"}

Dùng trực tiếp:
    logger.log("planner", input=query, output=plan, query_id=query.id)
hoặc bọc một bước để tự đo thời gian và ghi cả lỗi:
    with logger.step("planner", input=query, query_id=query.id) as step:
        step.output = planner.run(query)
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


@dataclass
class _Step:
    output: Any = None
    meta: dict[str, Any] = field(default_factory=dict)


class AgentLogger:
    def __init__(self, log_dir: str | Path, run_id: str | None = None):
        # Hậu tố ngẫu nhiên để hai lần chạy cùng giây không ghi chung một file
        self.run_id = run_id or f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.log_dir / f"{self.run_id}.jsonl"

    def log(
        self,
        agent: str,
        input: Any,
        output: Any,
        query_id: str | None = None,
        meta: dict[str, Any] | None = None,
        duration_s: float | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        record = {
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "run_id": self.run_id,
            "agent": agent,
            "query_id": query_id,
            "input": _to_jsonable(input),
            "output": _to_jsonable(output),
            "meta": _to_jsonable(meta or {}),
            "duration_s": None if duration_s is None else round(duration_s, 3),
            "error": error,
        }
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    @contextmanager
    def step(self, agent: str, input: Any, query_id: str | None = None) -> Iterator[_Step]:
        """Bọc một bước: ghi output (hoặc lỗi) và thời gian chạy; lỗi vẫn được raise lại."""
        s = _Step()
        start = time.perf_counter()
        try:
            yield s
        except Exception as e:
            self.log(agent, input, s.output, query_id, s.meta,
                     time.perf_counter() - start, error=f"{type(e).__name__}: {e}")
            raise
        self.log(agent, input, s.output, query_id, s.meta, time.perf_counter() - start)

    def read(self) -> list[dict[str, Any]]:
        """Đọc lại toàn bộ bản ghi của run này (tiện cho test/báo cáo)."""
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
