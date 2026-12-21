"""M4 — Pipeline: Planner → Retriever → Writer → Critic → Editor.

    from pipeline import Pipeline
    pipe = Pipeline.from_config(cfg, logger)          # LLM + Retriever của M2 theo config
    res = pipe.run(query)                             # PipelineResult; res.final là FinalAnswer
    res = pipe.run(query, passages=[...])             # ngữ cảnh cho sẵn (bỏ Planner, Retriever)

Quyết định và lý do: docs/design-decisions.md mục 8.
"""

from pipeline.orchestrator import Pipeline
from pipeline.result import ContextInfo, PipelineResult, SearchQuery, StepRecord, config_fingerprint
from pipeline.retrieval import build_queries, given_context, merge_round_robin, retrieve_context, validate_given

__all__ = [
    "Pipeline",
    "PipelineResult", "StepRecord", "ContextInfo", "SearchQuery", "config_fingerprint",
    "build_queries", "merge_round_robin", "retrieve_context", "given_context", "validate_given",
]
