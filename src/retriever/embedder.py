"""Embedder: interface nhỏ để retriever không phụ thuộc thư viện model.

- SentenceTransformerEmbedder: model thật (sentence-transformers + torch), import muộn.
- HashEmbedder: embedder giả, tất định, không cần model; dùng cho test.

Mọi embedder trả về ma trận float32 (n, dim) đã chuẩn hoá L2, nên tích vô hướng = cosine.
Các model đã duyệt (GreenNode, AITeamVN, bge-m3) không cần prefix cho câu hỏi/passage.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from retriever.bm25 import tokenize_vi


class Embedder(Protocol):
    name: str
    dim: int

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_passages(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray: ...


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.where(norms == 0, 1, norms)).astype(np.float32)


class HashEmbedder:
    """Bag-of-syllables băm vào `dim` chiều (md5, có dấu ±). Tất định giữa các tiến trình."""

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.name = f"hash-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in tokenize_vi(text):
            h = int.from_bytes(hashlib.md5(tok.encode("utf-8")).digest()[:8], "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return v

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self.encode_passages(texts)

    def encode_passages(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.stack([self._vec(t) for t in texts]))


class SentenceTransformerEmbedder:
    """Model sentence-transformers nạp từ thư mục snapshot cục bộ (không gọi mạng)."""

    def __init__(
        self,
        model_dir: str | Path,
        name: str,
        device: str = "cpu",
        fp16: bool = True,
        batch_size: int = 32,
        max_seq_length: int | None = None,
    ):
        from sentence_transformers import SentenceTransformer

        self.name = name
        self.device = device
        self.batch_size = batch_size
        # Nạp trên CPU, đổi sang fp16 rồi mới đưa lên GPU: nạp thẳng fp32 lên GPU 4 GB (2,3 GB trọng số)
        # sẽ tràn VRAM khi LLM đang chiếm một phần.
        self.model = SentenceTransformer(str(model_dir), device="cpu", local_files_only=True)
        self.fp16 = fp16 and device.startswith("cuda")
        if self.fp16:
            self.model.half()
        if device != "cpu":
            self.model.to(device)
        if max_seq_length is not None:
            self.model.max_seq_length = max_seq_length
        self.dim = int(self.model.get_embedding_dimension())

    @property
    def max_seq_length(self) -> int:
        return int(self.model.max_seq_length)

    def _encode(self, texts: Sequence[str], show_progress: bool) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        emb = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )
        return np.asarray(emb, dtype=np.float32)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, show_progress=False)

    def encode_passages(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        return self._encode(texts, show_progress=show_progress)
