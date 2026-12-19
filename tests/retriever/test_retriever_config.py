"""Phần `retriever` của Config (thêm ở M2)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from core.config import PROJECT_ROOT, RetrieverConfig, load_config
from retriever.index import index_dir
from retriever.models import MODEL_REVISIONS, resolve_revision


def test_default_retriever_config():
    r = load_config().retriever
    assert r.method in ("dense", "bm25", "hybrid")
    assert r.embedding_model in MODEL_REVISIONS
    assert r.embedding_revision == MODEL_REVISIONS[r.embedding_model]
    assert 0 <= r.chunk_overlap < r.chunk_size
    assert r.device == "cpu"  # GPU để dành cho LLM lúc chạy pipeline


def test_yaml_without_retriever_section_still_valid(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("seed: 1\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg.retriever == RetrieverConfig()


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValidationError):
        RetrieverConfig(chunk_size=64, chunk_overlap=64)


def test_index_dir_named_after_model_and_chunking():
    cfg = load_config(overrides={"retriever": {"embedding_model": "BAAI/bge-m3", "chunk_size": 384,
                                               "chunk_overlap": 48}})
    assert index_dir(cfg) == PROJECT_ROOT / "data" / "processed" / "retriever" / "bge-m3-c384-o48"
    assert index_dir(cfg, "khac").name == "khac"


def test_resolve_revision_uses_pinned_table_for_other_models():
    cfg = load_config()
    assert resolve_revision("BAAI/bge-m3", cfg) == MODEL_REVISIONS["BAAI/bge-m3"]
    with pytest.raises(ValueError):
        resolve_revision("ai-do/model-chua-ghim", cfg)
