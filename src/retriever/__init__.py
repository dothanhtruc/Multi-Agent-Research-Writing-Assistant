"""M2 — Retriever: chunking, dense index (numpy), BM25, hybrid RRF, metric truy xuất.

Dựng index:   python scripts/build_index.py
Đo chất lượng: python scripts/eval_retriever.py
Trong code:   from retriever import retrieve;  retrieve("câu hỏi", k=5) -> list[Passage]

Thư viện nặng (torch, sentence-transformers, rank-bm25) chỉ được import khi cần.
"""

from retriever.chunking import Chunk, HFTokenCounter, WhitespaceTokenCounter, chunk_corpus, chunk_passage, split_units
from retriever.corpus import CorpusPassage, build_corpus, corpus_from_records
from retriever.embedder import Embedder, HashEmbedder
from retriever.index import DenseIndex, default_index_name, index_dir
from retriever.metrics import KS, QueryResult, aggregate
from retriever.retriever import METHODS, Retriever, get_retriever, retrieve

__all__ = [
    "Chunk", "HFTokenCounter", "WhitespaceTokenCounter", "chunk_corpus", "chunk_passage", "split_units",
    "CorpusPassage", "build_corpus", "corpus_from_records",
    "Embedder", "HashEmbedder",
    "DenseIndex", "default_index_name", "index_dir",
    "KS", "QueryResult", "aggregate",
    "METHODS", "Retriever", "get_retriever", "retrieve",
]
