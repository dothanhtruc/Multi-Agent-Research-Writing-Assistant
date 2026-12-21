"""Công cụ dùng chung cho test pipeline: LLM soạn sẵn theo từng agent, retriever giả, đồng hồ giả,
output JSON soạn sẵn cho Planner/Critic. conftest.py đưa thư mục này vào sys.path để test import được."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from core.schemas import Passage

# Nhận ra agent theo câu mở đầu system prompt (src/agents/prompts/*.txt).
_SYSTEM_PREFIX = {
    "Bạn là bộ lập kế hoạch": "planner",
    "Bạn là trợ lý nghiên cứu.": "writer",
    "Bạn là người kiểm tra chất lượng": "critic",
    "Bạn là người kiểm tra của một trợ lý": "critic_refusal",
    "Bạn là biên tập viên": "editor",
}


def agent_of(system: str) -> str:
    for prefix, name in _SYSTEM_PREFIX.items():
        if system.startswith(prefix):
            return name
    raise AssertionError(f"không nhận ra agent từ system prompt: {system[:60]!r}")


class ScriptedLLM:
    """LLM giả: mỗi agent một danh sách output trả lần lượt (hết thì lặp lại phần tử cuối).

    Phần tử là chuỗi, một Exception (bị raise), hoặc hàm (prompt, params) -> str.
    """

    def __init__(self, script: dict[str, list[Any]], model: str = "scripted"):
        self.script = {k: list(v) for k, v in script.items()}
        self.model = model
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.last_meta: dict[str, Any] = {}

    def generate(self, prompt: str, **params: Any) -> str:
        agent = agent_of(params.get("system", ""))
        self.calls.append((agent, prompt, params))
        self.last_meta = {"model": self.model, "latency_s": 0.01, "prompt_tokens": 100, "output_tokens": 10}
        items = self.script.get(agent)
        if not items:
            raise AssertionError(f"không có output soạn sẵn cho {agent}")
        item = items.pop(0) if len(items) > 1 else items[0]
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            return item(prompt, params)
        return item

    def n(self, agent: str) -> int:
        return sum(1 for a, _, _ in self.calls if a == agent)

    def prompts(self, agent: str) -> list[str]:
        return [p for a, p, _ in self.calls if a == agent]


class FakeRetriever:
    """Retriever giả: tra bảng theo text truy vấn; truy vấn lạ trả `default`."""

    def __init__(
        self,
        table: dict[str, list[Passage]] | None = None,
        default: list[Passage] | None = None,
        error: Exception | None = None,
    ):
        self.table = table or {}
        self.default = default or []
        self.error = error
        self.calls: list[tuple[list[str], int | None]] = []

    def retrieve_batch(self, queries: Sequence[str], k: int | None = None) -> list[list[Passage]]:
        self.calls.append((list(queries), k))
        if self.error is not None:
            raise self.error
        return [list(self.table.get(q, self.default))[: k or None] for q in queries]


class FakeClock:
    """Đồng hồ giả: mỗi lần đọc trả `now`; `advance` để giả lập thời gian trôi; sleep cũng làm trôi."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def chunk(pid: str, text: str, i: int = 0, n: int = 1, score: float = 0.5, subset: str = "viQuAD") -> Passage:
    """Passage giống output của Retriever M2: id = chunk id, metadata.passage_id = passage gốc."""
    return Passage(
        id=f"{pid}#{i}", text=text, source=f"Vietnamese_RAG/{subset}", score=score,
        metadata={"passage_id": pid, "chunk_index": i, "n_chunks": n},
    )


# ---------------------------------------------------------------- output soạn sẵn cho agent


def plan_json(*subs: tuple[str, str, list[str]]) -> str:
    return json.dumps({"sub_queries": [{"id": i, "text": t, "depends_on": d} for i, t, d in subs]},
                      ensure_ascii=False)


def critic_json(*verdicts: str | tuple[str, str], missing: list[str] | None = None) -> str:
    """Kết luận cho từng câu của bản nháp: "supported" hoặc (verdict, evidence)."""
    items = []
    for i, v in enumerate(verdicts, start=1):
        verdict, evidence = (v, "") if isinstance(v, str) else v
        items.append({"id": i, "evidence": evidence, "verdict": verdict})
    return json.dumps({"sentences": items, "missing": [{"evidence": e} for e in (missing or [])]},
                      ensure_ascii=False)


def refusal_json(found: bool, evidence: str = "", passage: int = 1) -> str:
    return json.dumps({"evidence": evidence, "passage": passage, "answer_found": found}, ensure_ascii=False)


QUESTION = "Đồng hồ cát được dùng trên biển từ thế kỷ nào?"
P1 = "Việc sử dụng đồng hồ cát ở biển được thấy từ thế kỷ 14 trong nhật ký tàu."
P2 = "Đồng hồ mặt trời là dụng cụ đo thời gian cổ nhất của loài người."
P3 = "Nhật ký tàu châu Âu ghi lại việc dùng đồng hồ cát để đo tốc độ tàu."
