"""Dense index: ma trận embedding numpy (đã chuẩn hoá L2) + danh sách chunk, tìm kiếm chính xác.

Corpus ~20k chunk × 1024 chiều (~90 MB float32): nhân ma trận trên CPU mất vài ms/câu hỏi, nên
không cần FAISS hay vector DB (docs/design-decisions.md mục 6).

Lưu trên đĩa (thư mục đã gitignore, mặc định data/processed/retriever/<tên index>/):
    embeddings.npy   float32 (n_chunk, dim)
    chunks.jsonl     một Chunk mỗi dòng, cùng thứ tự với hàng của embeddings.npy
    meta.json        model, revision, chunk size, số chunk, seed, thời gian dựng...
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from core.config import Config, load_config
from data.store import read_jsonl, write_jsonl
from retriever.chunking import Chunk

EMB_FILE = "embeddings.npy"
CHUNKS_FILE = "chunks.jsonl"
META_FILE = "meta.json"


def default_index_name(model: str, chunk_size: int, overlap: int) -> str:
    """vd. "greennode-embedding-large-vn-mixed-v1-c256-o32"."""
    return f"{model.split('/')[-1].lower()}-c{chunk_size}-o{overlap}"


def index_root(cfg: Config | None = None) -> Path:
    cfg = cfg or load_config()
    return Path(cfg.paths.data_processed) / "retriever"


def index_dir(cfg: Config | None = None, name: str | None = None) -> Path:
    """Thư mục index theo config (tên tự đặt từ model + chunk size + overlap nếu không chỉ định)."""
    cfg = cfg or load_config()
    r = cfg.retriever
    name = name or r.index_name or default_index_name(r.embedding_model, r.chunk_size, r.chunk_overlap)
    return index_root(cfg) / name


def top_n(scores: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-n theo điểm giảm dần cho từng hàng; hoà điểm thì giữ thứ tự chunk (sắp xếp ổn định)."""
    scores = np.atleast_2d(scores)
    n = min(n, scores.shape[1])
    order = np.argsort(-scores, axis=1, kind="stable")[:, :n]
    return order, np.take_along_axis(scores, order, axis=1)


class DenseIndex:
    def __init__(self, embeddings: np.ndarray, chunks: Sequence[Chunk], meta: dict[str, Any] | None = None):
        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise ValueError(f"embeddings {embeddings.shape} không khớp {len(chunks)} chunk")
        self.embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.chunks = list(chunks)
        self.meta = dict(meta or {})

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def dim(self) -> int:
        return int(self.embeddings.shape[1])

    def search(self, query_vecs: np.ndarray, n: int, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
        """Trả về (chỉ số chunk, điểm cosine), mỗi hàng một câu hỏi. Chia lô để giới hạn bộ nhớ."""
        query_vecs = np.atleast_2d(query_vecs).astype(np.float32)
        idx, sc = [], []
        for i in range(0, len(query_vecs), batch):
            o, s = top_n(query_vecs[i : i + batch] @ self.embeddings.T, n)
            idx.append(o)
            sc.append(s)
        if not idx:
            return np.zeros((0, 0), dtype=np.int64), np.zeros((0, 0), dtype=np.float32)
        return np.concatenate(idx), np.concatenate(sc)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / EMB_FILE, self.embeddings)
        write_jsonl(path / CHUNKS_FILE, self.chunks)
        with open(path / META_FILE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2)
            f.write("\n")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "DenseIndex":
        path = Path(path)
        if not (path / EMB_FILE).is_file():
            raise FileNotFoundError(f"chưa có index ở {path}. Chạy: python scripts/build_index.py")
        embeddings = np.load(path / EMB_FILE)
        chunks = read_jsonl(path / CHUNKS_FILE, Chunk)
        with open(path / META_FILE, encoding="utf-8") as f:
            meta = json.load(f)
        return cls(embeddings, chunks, meta)


def load_chunks(path: str | Path) -> list[Chunk]:
    return read_jsonl(Path(path) / CHUNKS_FILE, Chunk)
