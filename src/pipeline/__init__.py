"""M4 — Pipeline: Planner → Retriever → Writer → Critic → Editor.

    from pipeline import Pipeline
    pipe = Pipeline.from_config(cfg, logger)          # LLM + Retriever của M2 theo config
    res = pipe.run(query)                             # PipelineResult; res.final là FinalAnswer
    res = pipe.run(query, passages=[...])             # ngữ cảnh cho sẵn (bỏ Planner, Retriever)
    run_batch(pipe, inputs, "outputs/runs/<tên>")     # nhiều câu, chạy tiếp được sau khi bị ngắt

Quyết định và lý do: docs/design-decisions.md mục 8.
"""

from pipeline.batch import (
    BatchSummary,
    ConfigMismatch,
    PipelineInput,
    read_inputs,
    read_results,
    run_batch,
    write_csv,
    write_inputs,
)
from pipeline.orchestrator import Pipeline
from pipeline.result import (
    AnswerabilityCheck,
    ContextInfo,
    PipelineResult,
    SearchQuery,
    StepRecord,
    config_fingerprint,
)
from pipeline.retrieval import build_queries, given_context, merge_round_robin, retrieve_context, validate_given

__all__ = [
    "Pipeline",
    "PipelineInput", "run_batch", "read_inputs", "write_inputs", "read_results", "write_csv",
    "BatchSummary", "ConfigMismatch",
    "PipelineResult", "StepRecord", "ContextInfo", "SearchQuery", "AnswerabilityCheck", "config_fingerprint",
    "build_queries", "merge_round_robin", "retrieve_context", "given_context", "validate_given",
]
