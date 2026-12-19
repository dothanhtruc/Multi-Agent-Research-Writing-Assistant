"""Test trên dữ liệu / model / index thật. Tự skip nếu chưa có:
- data/processed/vietnamese_rag (scripts/prepare_data.py),
- tokenizer của model trong data/raw/hub (scripts/build_index.py tự tải),
- index trong data/processed/retriever (scripts/build_index.py).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from core.config import load_config
from data.store import dataset_dir
from retriever.chunking import HFTokenCounter, chunk_corpus
from retriever.corpus import build_corpus
from retriever.index import CHUNKS_FILE, META_FILE, index_dir, load_chunks
from retriever.models import resolve_revision, snapshot_dir

pytestmark = [pytest.mark.data, pytest.mark.retriever_index]

CFG = load_config()
R = CFG.retriever


def _need_data():
    if not (dataset_dir("vietnamese_rag", CFG) / "val.jsonl").is_file():
        pytest.skip("chưa có data/processed/vietnamese_rag (chạy scripts/prepare_data.py)")


def _tokenizer_path() -> Path:
    p = snapshot_dir(R.embedding_model, resolve_revision(R.embedding_model, CFG), CFG) / "tokenizer.json"
    if not p.is_file():
        pytest.skip(f"chưa có tokenizer của {R.embedding_model} trong data/raw/hub")
    return p


def _need_index() -> Path:
    path = index_dir(CFG)
    if not (path / CHUNKS_FILE).is_file():
        pytest.skip(f"chưa dựng index {path.name} (chạy scripts/build_index.py)")
    return path


@pytest.fixture(scope="module")
def corpus():
    _need_data()
    return build_corpus(CFG)


def test_corpus_size(corpus):
    # Số passage khác nhau sau khử trùng (docs/design-decisions.md mục 6). Đổi dữ liệu M1 thì cập nhật có chủ đích.
    assert len(corpus) == 15_842
    assert len({p.id for p in corpus}) == len(corpus)


def test_real_tokenizer_chunks_within_limit(corpus):
    counter = HFTokenCounter(_tokenizer_path())
    longest = sorted(corpus, key=lambda p: len(p.text))[-50:]  # gồm passage dài nhất (~253k ký tự)
    chunks = chunk_corpus(longest, counter, R.chunk_size, R.chunk_overlap)
    by_id = {p.id: p for p in longest}
    for c in chunks:
        assert by_id[c.passage_id].text[c.char_start : c.char_end] == c.text
    # Đếm token của chuỗi ghép có thể lệch tổng token từng câu một chút (khoảng trắng giữa câu)
    assert max(c.n_tokens for c in chunks) <= R.chunk_size + 8


def test_built_index_maps_back_to_corpus(corpus):
    path = _need_index()
    chunks = load_chunks(path)
    texts = {p.id: p.text for p in corpus}
    assert {c.passage_id for c in chunks} == set(texts)
    for c in chunks:
        assert texts[c.passage_id][c.char_start : c.char_end] == c.text
    import json

    meta = json.loads((path / META_FILE).read_text(encoding="utf-8"))
    assert meta["n_chunks"] == len(chunks) and meta["truncated_chunks"] == 0


def test_bm25_retrieve_on_real_index():
    _need_index()
    if importlib.util.find_spec("rank_bm25") is None:
        pytest.skip("chưa cài rank-bm25")
    from retriever.retriever import Retriever

    r = Retriever.from_config(CFG, method="bm25")
    out = r.retrieve("Người lao động được nghỉ phép năm bao nhiêu ngày?", k=5)
    assert len(out) == 5 and all(p.metadata["passage_id"] in p.id for p in out)
