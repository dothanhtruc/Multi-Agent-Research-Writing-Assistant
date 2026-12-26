"""Công cụ cho test M6: bộ câu nhỏ (một câu mỗi nhóm), layout trong thư mục tạm, ghi kết quả run giả."""

from __future__ import annotations

from pathlib import Path

from agents.common import REFUSAL_TEXT
from core.schemas import Draft, FinalAnswer, Passage, Query
from eval.eval_set import EvalItem, KeyPoint
from eval.layout import EvalLayout
from pipeline.batch import append_result
from pipeline.result import ContextInfo, PipelineResult

NOISE = EvalItem(id="BKAI_RAG-00001", group="noise", subtype="noise_bkai", source="Vietnamese_RAG/BKAI_RAG",
                 question="Huế là kinh đô trong giai đoạn nào?", reference="Từ năm 1802 đến năm 1945.",
                 passage_ids=["d1", "g1", "d2"], gold_ids=["g1"], gold_positions=[2], est_tokens=100,
                 modes=["given", "retrieved", "closedbook"])
REFUSAL = EvalItem(id="viQuAD-00001", group="refusal", subtype="refusal_adversarial", source="Vietnamese_RAG/viQuAD",
                   question="Huế là kinh đô của nhà Lê từ năm nào?", plausible_answer="1802",
                   passage_ids=["a1", "a2", "a3"], est_tokens=120, modes=["given", "retrieved"])
INTEGRATION = EvalItem(id="expert-00001", group="integration", subtype="integration_expert",
                       source="Vietnamese_RAG/expert", question="PPI nào không nên dùng cùng clopidogrel?",
                       key_points=[KeyPoint(id="k1", text="Omeprazole không nên dùng cùng clopidogrel."),
                                   KeyPoint(id="k2", text="Omeprazole ức chế CYP2C19."),
                                   KeyPoint(id="k3", text="Pantoprazole có thể dùng thay.")],
                       passage_ids=["k1", "k2", "k3"], gold_ids=["k1", "k2", "k3"], gold_positions=[1, 2, 3],
                       est_tokens=80, modes=["given", "retrieved", "closedbook"])
ITEMS = {it.id: it for it in (NOISE, REFUSAL, INTEGRATION)}


def make_layout(tmp: Path, name: str = "test") -> EvalLayout:
    root = tmp / "m6"
    return EvalLayout(name=name, split=name, root=root, eval_set=root / "eval_set.json",
                      inputs_dir=root / "inputs", run_prefix="m6", runs_root=tmp / "runs",
                      grading_dir=root / "grading", report_dir=tmp / "report", report_prefix="m6_")


def result(qid: str, final: str | None, *, draft: str | None = None, status: str | None = None,
           stop: str = "accepted", checked: bool = True, latency: float = 10.0, calls: int = 3,
           passages: list[str] | None = None, cited: list[str] | None = None,
           context_source: str = "given") -> PipelineResult:
    """passages: id passage gốc theo thứ tự Writer thấy; retrieved → chunk id "c-<id>" kèm metadata passage_id."""
    q = Query(id=qid, text=ITEMS[qid].question)
    if final is None:
        return PipelineResult(query=q, status="error", stop_reason="error", error="LLMError: tắt", latency_s=latency)
    drafts = [Draft(query_id=qid, text=draft if draft is not None else final, round=0)]
    if draft is not None and draft != final:
        drafts.append(Draft(query_id=qid, text=final, round=1))
    chunk = (lambda i: f"c-{i}") if context_source == "retriever" else (lambda i: i)
    ps = [Passage(id=chunk(i), text=f"đoạn {i}", source="t",
                  metadata={"passage_id": i} if context_source == "retriever" else {}) for i in passages or []]
    return PipelineResult(
        query=q, status=status or "ok", stop_reason=stop, final_checked=checked,
        final=FinalAnswer(query_id=qid, text=final, passage_ids=[chunk(i) for i in cited or []],
                          refused=final == REFUSAL_TEXT, num_rounds=len(drafts) - 1),
        drafts=drafts, latency_s=latency, llm_calls=calls, prompt_tokens=1000, output_tokens=100,
        context=ContextInfo(source=context_source), passages=ps,
    )


def write_run(lay: EvalLayout, run: str, rep: int, results: list[PipelineResult]) -> Path:
    d = lay.run_dir(run, rep)
    d.mkdir(parents=True, exist_ok=True)
    for r in results:
        append_result(d / "results.jsonl", r)
    return d
