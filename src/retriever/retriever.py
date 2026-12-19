"""Retriever: câu hỏi → top-k chunk dưới dạng Passage của core.

Ba phương pháp (config `retriever.method`):
- dense:  cosine giữa embedding câu hỏi và embedding chunk (DenseIndex).
- bm25:   BM25 theo âm tiết trên cùng tập chunk.
- hybrid: Reciprocal Rank Fusion, score = Σ 1/(rrf_k + hạng) trên top `hybrid_candidates` của
          mỗi nhánh. Không cần chuẩn hoá điểm giữa hai nhánh, dễ giải thích.

Passage trả về: id = chunk id ("<passage_id>#<i>"), source = "Vietnamese_RAG/<bộ con>",
score = điểm của phương pháp, metadata ghi passage id gốc, thứ tự chunk và khoảng ký tự.

Dùng nhanh:  from retriever import retrieve;  retrieve("câu hỏi", k=5)
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from core.config import Config, load_config
from core.schemas import Passage
from retriever.bm25 import BM25Index
from retriever.chunking import Chunk
from retriever.embedder import Embedder
from retriever.index import DenseIndex, index_dir, load_chunks, top_n

Method = Literal["dense", "bm25", "hybrid"]
METHODS: tuple[str, ...] = ("dense", "bm25", "hybrid")


def rrf_fuse(rankings: Sequence[Sequence[int]], rrf_k: int, n: int) -> list[tuple[int, float]]:
    """Gộp nhiều danh sách xếp hạng (chỉ số chunk, tốt nhất trước) bằng RRF.

    Hoà điểm thì chỉ số chunk nhỏ hơn đứng trước (tất định).
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class Retriever:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        method: Method = "dense",
        dense: DenseIndex | None = None,
        embedder: Embedder | None = None,
        bm25: BM25Index | None = None,
        rrf_k: int = 60,
        hybrid_candidates: int = 100,
        default_k: int = 5,
    ):
        if method not in METHODS:
            raise ValueError(f"method phải thuộc {METHODS}, nhận {method!r}")
        self.chunks = list(chunks)
        self.method = method
        if method in ("dense", "hybrid"):
            if dense is None or embedder is None:
                raise ValueError(f"method={method} cần dense index và embedder")
            if dense.chunks and [c.id for c in dense.chunks] != [c.id for c in self.chunks]:
                raise ValueError("chunks của dense index khác chunks truyền vào")
        if method in ("bm25", "hybrid") and bm25 is None:
            bm25 = BM25Index([c.text for c in self.chunks])
        self.dense, self.embedder, self.bm25 = dense, embedder, bm25
        self.rrf_k = rrf_k
        self.hybrid_candidates = hybrid_candidates
        self.default_k = default_k

    # ------------------------------------------------------------ dựng từ config

    @classmethod
    def from_config(
        cls,
        cfg: Config | None = None,
        *,
        method: Method | None = None,
        device: str | None = None,
        index_name: str | None = None,
        embedder: Embedder | None = None,
    ) -> "Retriever":
        """Nạp index đã dựng (scripts/build_index.py). Model encode câu hỏi lấy theo meta của index,
        nên luôn khớp với model đã encode chunk."""
        cfg = cfg or load_config()
        r = cfg.retriever
        method = method or r.method
        path = index_dir(cfg, index_name)
        dense = None
        if method in ("dense", "hybrid"):
            dense = DenseIndex.load(path)
            if embedder is None:
                from retriever.embedder import SentenceTransformerEmbedder
                from retriever.models import ensure_model

                model, revision = dense.meta["model"], dense.meta["revision"]
                embedder = SentenceTransformerEmbedder(
                    ensure_model(model, revision, cfg),
                    name=model,
                    device=device or r.device,
                    fp16=r.fp16,
                    batch_size=r.batch_size,
                    max_seq_length=dense.meta.get("max_seq_length"),
                )
            chunks = dense.chunks
        else:
            chunks = load_chunks(path)
        return cls(
            chunks,
            method=method,
            dense=dense,
            embedder=embedder,
            rrf_k=r.rrf_k,
            hybrid_candidates=r.hybrid_candidates,
            default_k=r.top_k,
        )

    # ------------------------------------------------------------ xếp hạng

    def dense_rank(self, queries: Sequence[str], n: int) -> list[list[tuple[int, float]]]:
        vecs = self.embedder.encode_queries(list(queries))
        idx, sc = self.dense.search(vecs, n)
        return [list(zip(map(int, i), map(float, s))) for i, s in zip(idx, sc)]

    def bm25_rank(self, queries: Sequence[str], n: int) -> list[list[tuple[int, float]]]:
        out = []
        for q in queries:
            idx, sc = top_n(self.bm25.scores(q), n)
            out.append(list(zip(map(int, idx[0]), map(float, sc[0]))))
        return out

    def rank(self, queries: Sequence[str], n: int) -> list[list[tuple[int, float]]]:
        """Top-n (chỉ số chunk, điểm) cho từng câu hỏi."""
        if not queries:
            return []
        if self.method == "dense":
            return self.dense_rank(queries, n)
        if self.method == "bm25":
            return self.bm25_rank(queries, n)
        c = max(n, self.hybrid_candidates)
        dense = self.dense_rank(queries, c)
        lexical = self.bm25_rank(queries, c)
        return [
            rrf_fuse([[i for i, _ in d], [i for i, _ in b]], self.rrf_k, n)
            for d, b in zip(dense, lexical)
        ]

    # ------------------------------------------------------------ API cho pipeline

    def to_passage(self, chunk_idx: int, score: float) -> Passage:
        c = self.chunks[chunk_idx]
        return Passage(
            id=c.id,
            text=c.text,
            source=f"Vietnamese_RAG/{c.subset}",
            score=float(score),
            metadata={
                "passage_id": c.passage_id,
                "chunk_index": c.index,
                "n_chunks": c.n_chunks,
                "char_start": c.char_start,
                "char_end": c.char_end,
                "method": self.method,
            },
        )

    def retrieve_batch(self, queries: Sequence[str], k: int | None = None) -> list[list[Passage]]:
        k = k or self.default_k
        return [[self.to_passage(i, s) for i, s in hits] for hits in self.rank(queries, k)]

    def retrieve(self, query: str, k: int | None = None) -> list[Passage]:
        return self.retrieve_batch([query], k)[0]


_DEFAULT: Retriever | None = None


def get_retriever(cfg: Config | None = None) -> Retriever:
    """Retriever mặc định theo config, nạp một lần rồi dùng lại."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Retriever.from_config(cfg)
    return _DEFAULT


def retrieve(query: str, k: int | None = None) -> list[Passage]:
    """top-k chunk liên quan tới query (k mặc định = retriever.top_k trong config)."""
    return get_retriever().retrieve(query, k)
