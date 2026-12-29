"""Bắt sự kiện từng bước của Pipeline mà không sửa M3/M4.

Pipeline.run() chạy một mạch, không có callback. Nhưng mọi agent đều ghi log qua AgentLogger.step() và pipeline
nhận retriever từ ngoài, nên:
- EventLogger ghi đè step() → biết lúc một agent BẮT ĐẦU, và log() → biết kết quả lúc nó XONG (hoặc lỗi);
- TracingRetriever bọc retriever thật → biết lúc truy xuất bắt đầu, và giữ text các đoạn: bản ghi log
  "retriever" chỉ có id và điểm.

File log vẫn được ghi đầy đủ như khi chạy bằng dòng lệnh.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.logger import AgentLogger
from core.schemas import Passage
from pipeline.retrieval import RetrieverLike

STEP_AGENTS = ("planner", "retriever", "writer", "critic", "editor")


@dataclass(frozen=True)
class StepEvent:
    """kind = "start": bước vừa bắt đầu; "done": xong; "failed": lần thử này lỗi (pipeline có thể thử lại)."""

    kind: str
    step: str
    round: int | None = None  # Writer 0; Critic/Editor 1, 2... (như StepRecord.round)
    attempt: int = 1
    output: Any = None        # output đã đổi sang kiểu JSON (dict/list), như trong file log
    meta: dict[str, Any] = field(default_factory=dict)
    duration_s: float | None = None
    error: str | None = None


Emit = Callable[[StepEvent], None]


class EventLogger(AgentLogger):
    """AgentLogger ghi file như cũ, đồng thời phát StepEvent. Mỗi câu hỏi dùng một logger riêng."""

    def __init__(self, log_dir: str | Path, run_id: str, emit: Emit):
        super().__init__(log_dir, run_id)
        self._emit = emit
        self._critiques = 0               # số lần Critic đã xong → vòng hiện tại
        self._attempts: dict[str, int] = {}  # số lần đã bắt đầu kể từ lần xong gần nhất

    def _round(self, step: str) -> int | None:
        return {"writer": 0, "critic": self._critiques + 1, "editor": self._critiques}.get(step)

    def started(self, step: str) -> None:
        self._attempts[step] = self._attempts.get(step, 0) + 1
        self._emit(StepEvent("start", step, self._round(step), self._attempts[step]))

    @contextmanager
    def step(self, agent: str, input: Any, query_id: str | None = None) -> Iterator[Any]:
        self.started(agent)
        with super().step(agent, input, query_id) as s:
            yield s

    def log(self, agent: str, input: Any, output: Any, query_id: str | None = None,
            meta: dict[str, Any] | None = None, duration_s: float | None = None,
            error: str | None = None) -> dict[str, Any]:
        record = super().log(agent, input, output, query_id, meta, duration_s, error)
        if agent in STEP_AGENTS:  # bản ghi "pipeline" không phải một bước: kết quả cuối lấy từ Pipeline.run()
            self._emit(StepEvent("failed" if error else "done", agent, self._round(agent),
                                 self._attempts.get(agent, 1), record["output"], record["meta"],
                                 record["duration_s"], error))
            if not error:
                self._attempts[agent] = 0
                if agent == "critic":
                    self._critiques += 1
        return record


class TracingRetriever:
    """Bọc retriever: báo lúc bắt đầu và giữ các đoạn đã trả về theo chunk id."""

    def __init__(self, inner: RetrieverLike, on_start: Callable[[], None]):
        self.inner = inner
        self.on_start = on_start
        self.seen: dict[str, Passage] = {}

    def retrieve_batch(self, queries: Sequence[str], k: int | None = None) -> list[list[Passage]]:
        self.on_start()
        results = self.inner.retrieve_batch(queries, k)
        self.seen.update({p.id: p for hits in results for p in hits})
        return results
