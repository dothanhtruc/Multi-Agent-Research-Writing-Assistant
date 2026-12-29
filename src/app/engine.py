"""Chạy pipeline cho demo: hai chế độ, một LLM và một Retriever dùng chung, mỗi lúc một câu.

    engine = DemoEngine.load()                       # nạp retriever (~12 s) và làm nóng LLM
    run = engine.start("Câu hỏi?", "fast")           # chạy ở luồng khác, trả về ngay
    run.events, run.done, run.result                 # giao diện đọc lại định kỳ

Vì sao một câu một lúc: GPU 4 GB chỉ chứa một LLM, và hai lượt chen nhau làm sai thời gian đo. Lời gọi LLM đang
chạy không ngắt được, nên đóng trình duyệt giữa chừng thì câu đó vẫn chạy nốt.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from app.events import EventLogger, StepEvent, TracingRetriever
from core.config import Config, load_config, set_seed
from core.llm import LLM, get_llm
from core.schemas import Passage, Query
from pipeline import Pipeline, PipelineResult
from pipeline.retrieval import RetrieverLike

MAX_QUESTION_CHARS = 500
KEEP_RUNS = 20


@dataclass(frozen=True)
class Mode:
    key: str
    label: str
    config: str
    steps: str
    timing: str


# Thời gian: đo ở M6/M6a với retriever thật (docs/results/m6_summary.md, m6a_dev_baseline.md).
MODES: dict[str, Mode] = {
    "fast": Mode("fast", "Nhanh", "configs/m6b.yaml", "Retriever → Writer", "khoảng 5–8 giây"),
    "full": Mode("full", "Đầy đủ", "configs/default.yaml", "Planner → Retriever → Writer → Critic ⇄ Editor",
                 "khoảng 20–35 giây, có câu hơn 1 phút"),
}


class Busy(RuntimeError):
    """Đang chạy một câu khác."""


def load_mode_configs() -> dict[str, Config]:
    """Config của hai chế độ. Chỉ được khác nhau ở mục pipeline, nếu không thì không dùng chung LLM/Retriever."""
    cfgs = {key: load_config(m.config) for key, m in MODES.items()}
    first, *rest = (c.model_dump(exclude={"pipeline"}) for c in cfgs.values())
    if any(other != first for other in rest):
        raise ValueError("config của hai chế độ khác nhau ngoài mục pipeline: không dùng chung LLM/Retriever được")
    return cfgs


class DemoRun:
    """Một câu hỏi đang chạy hoặc đã xong. Luồng pipeline ghi, giao diện chỉ đọc."""

    def __init__(self, question: str, mode: str):
        self.id = f"m7-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
        self.question = question
        self.mode = mode
        self.result: PipelineResult | None = None
        self.crash: str | None = None  # lỗi ngoài dự kiến của chính demo
        self.done = False
        self._events: list[StepEvent] = []
        self._t0 = time.perf_counter()
        self._elapsed: float | None = None
        self._retriever: TracingRetriever | None = None

    @property
    def events(self) -> list[StepEvent]:
        return list(self._events)

    @property
    def elapsed_s(self) -> float:
        return self._elapsed if self._elapsed is not None else time.perf_counter() - self._t0

    @property
    def passages(self) -> list[Passage]:
        """Các đoạn theo đúng thứ tự [k] mà agent thấy. Đang chạy: lấy từ retriever (chưa cắt theo ngân sách
        token); xong: lấy từ PipelineResult.passages (đúng text agent đã đọc)."""
        if self.result is not None:
            return list(self.result.passages)
        for e in reversed(self.events):
            if e.step == "retriever" and e.kind == "done":
                seen = self._retriever.seen if self._retriever else {}
                return [seen[i] for i in e.meta.get("passage_ids", []) if i in seen]
        return []

    def _finish(self, result: PipelineResult | None, crash: str | None = None) -> None:
        self._elapsed = time.perf_counter() - self._t0
        self.result, self.crash = result, crash
        self.done = True  # đặt sau cùng: giao diện thấy done thì mọi trường khác đã có


class DemoEngine:
    def __init__(self, llm: LLM, retriever: RetrieverLike, cfgs: dict[str, Config] | None = None):
        self.cfgs = cfgs or load_mode_configs()
        self.llm = llm
        self.retriever = retriever
        self._slot = threading.Lock()
        self._runs: OrderedDict[str, DemoRun] = OrderedDict()

    @classmethod
    def load(cls) -> "DemoEngine":
        """Nạp thật. Gọi sau preflight.check() để lỗi thường gặp đã được báo bằng lời dễ hiểu."""
        from retriever import Retriever  # import nặng (torch)

        cfgs = load_mode_configs()
        cfg = cfgs["fast"]
        set_seed(cfg.seed)
        engine = cls(get_llm(cfg), Retriever.from_config(cfg), cfgs)
        engine.llm.generate("Xin chào", max_tokens=1)  # nạp model vào GPU trước câu hỏi đầu tiên
        return engine

    @property
    def busy(self) -> bool:
        return self._slot.locked()

    def get(self, run_id: str | None) -> DemoRun | None:
        """Lượt chạy gần đây theo id (còn trong bộ nhớ của tiến trình này)."""
        return self._runs.get(run_id) if run_id else None

    def start(self, question: str, mode: str) -> DemoRun:
        """Chạy một câu ở luồng khác. ValueError: câu hỏi không hợp lệ; Busy: đang chạy câu khác."""
        question = " ".join((question or "").split())
        if not question:
            raise ValueError("Bạn chưa nhập câu hỏi.")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"Câu hỏi dài quá {MAX_QUESTION_CHARS} ký tự.")
        cfg = self.cfgs[mode]
        if not self._slot.acquire(blocking=False):
            raise Busy("Đang chạy một câu khác, đợi câu đó xong đã.")
        try:
            run = DemoRun(question, mode)
            logger = EventLogger(cfg.paths.logs, run.id, run._events.append)
            run._retriever = TracingRetriever(self.retriever, lambda: logger.started("retriever"))
            pipe = Pipeline(self.llm, run._retriever, logger, cfg)
            thread = threading.Thread(target=self._work, args=(pipe, run), name=run.id, daemon=True)
            self._runs[run.id] = run
            while len(self._runs) > KEEP_RUNS:
                self._runs.popitem(last=False)
            thread.start()
        except BaseException:
            self._slot.release()
            raise
        return run

    def _work(self, pipe: Any, run: DemoRun) -> None:
        result, crash = None, None
        try:
            result = pipe.run(Query(id=run.id, text=run.question))
        except Exception as e:  # Pipeline.run không raise vì lỗi của một câu; đây là lỗi lập trình
            crash = f"{type(e).__name__}: {e}"
        finally:
            self._slot.release()       # nhả trước khi báo xong: thấy done là hỏi được câu mới
            run._finish(result, crash)
