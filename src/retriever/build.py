"""Dựng dense index: corpus → chunk → embedding → lưu (embeddings.npy + chunks.jsonl + meta.json).

Gọi từ scripts/build_index.py. Mọi tham số lấy từ cfg.retriever (ghi đè bằng overrides của
load_config), nên một config ↔ một index, ghi đủ vào meta.json để tái lập.
"""

from __future__ import annotations

import platform
from collections import Counter
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from core.config import Config, load_config, set_seed
from data.store import read_meta
from retriever.chunking import Chunk, HFTokenCounter, TokenCounter, chunk_corpus
from retriever.corpus import build_corpus
from retriever.index import DenseIndex, index_dir
from retriever.models import MODEL_LICENSES, ensure_model, resolve_revision
from retriever.profiling import cuda_peak_mb, cuda_reset_peak, peak_rss_mb, timer

N_SPECIAL_TOKENS = 2  # <s> ... </s> của XLM-R


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for pkg in ("torch", "sentence-transformers", "transformers", "tokenizers", "numpy"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def build_chunks(cfg: Config, counter: TokenCounter, limit: int | None = None) -> list[Chunk]:
    corpus = build_corpus(cfg)
    if limit:
        corpus = corpus[:limit]
    return chunk_corpus(corpus, counter, cfg.retriever.chunk_size, cfg.retriever.chunk_overlap)


def build_index(
    cfg: Config | None = None,
    *,
    device: str | None = None,
    name: str | None = None,
    limit: int | None = None,
    show_progress: bool = True,
) -> tuple[DenseIndex, Path]:
    """Dựng và lưu index theo cfg.retriever. `limit`: chỉ lấy N passage đầu (chạy thử)."""
    from retriever.embedder import SentenceTransformerEmbedder

    cfg = cfg or load_config()
    r = cfg.retriever
    set_seed(cfg.seed)
    device = device or r.build_device
    revision = resolve_revision(r.embedding_model, cfg)

    with timer() as t_model:
        model_dir = ensure_model(r.embedding_model, revision, cfg)
    counter = HFTokenCounter(model_dir / "tokenizer.json")
    with timer() as t_chunk:
        chunks = build_chunks(cfg, counter, limit)
    max_tokens = max(c.n_tokens for c in chunks)

    with timer() as t_load:
        embedder = SentenceTransformerEmbedder(
            model_dir, name=r.embedding_model, device=device, fp16=r.fp16, batch_size=r.batch_size
        )
        # Đủ chỗ cho chunk dài nhất → không chunk nào bị model cắt cụt (trừ khi vượt giới hạn của model).
        embedder.model.max_seq_length = min(embedder.max_seq_length, max_tokens + N_SPECIAL_TOKENS)
    truncated = sum(c.n_tokens + N_SPECIAL_TOKENS > embedder.max_seq_length for c in chunks)

    cuda_reset_peak()
    with timer() as t_encode:
        emb = embedder.encode_passages([c.text for c in chunks], show_progress=show_progress)

    meta: dict[str, Any] = {
        "model": r.embedding_model,
        "revision": revision,
        "license": MODEL_LICENSES.get(r.embedding_model),
        "dim": int(emb.shape[1]),
        "normalized": True,
        "similarity": "cosine (tích vô hướng trên vector chuẩn hoá L2)",
        "chunk_size": r.chunk_size,
        "chunk_overlap": r.chunk_overlap,
        "tokenizer": "tokenizer.json của model",
        "max_seq_length": embedder.max_seq_length,
        "max_chunk_tokens": max_tokens,
        "truncated_chunks": truncated,
        "n_passages": len({c.passage_id for c in chunks}),
        "n_chunks": len(chunks),
        "chunks_per_subset": dict(sorted(Counter(c.subset for c in chunks).items())),
        "tokens_encoded": sum(c.n_tokens for c in chunks),
        "limit": limit,
        "seed": cfg.seed,
        "data": {k: v for k, v in read_meta("vietnamese_rag", cfg).items() if k in ("repo_id", "revision", "seed")},
        "build": {
            "device": device,
            "fp16": embedder.fp16,
            "batch_size": r.batch_size,
            "model_dir_s": round(t_model["s"], 1),
            "chunking_s": round(t_chunk["s"], 1),
            "model_load_s": round(t_load["s"], 1),
            "encode_s": round(t_encode["s"], 1),
            "peak_rss_mb": round(peak_rss_mb() or 0, 1),
            "cuda_peak_mb": cuda_peak_mb(),
        },
        "versions": _versions(),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    index = DenseIndex(emb, chunks, meta)
    path = index.save(index_dir(cfg, name))
    return index, path
