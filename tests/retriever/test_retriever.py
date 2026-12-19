"""Retriever trên corpus nhỏ với embedder giả (HashEmbedder): dense, BM25, hybrid, lưu/nạp index."""

from __future__ import annotations

import numpy as np
import pytest

from core.config import load_config
from core.schemas import Passage
from retriever.chunking import WhitespaceTokenCounter, chunk_corpus
from retriever.corpus import CorpusPassage
from retriever.embedder import HashEmbedder
from retriever.index import DenseIndex, default_index_name, index_dir
from retriever.retriever import Retriever, rrf_fuse

CORPUS = [
    CorpusPassage(id="p-bongda", subset="BKAI_RAG",
                  text="Đội tuyển bóng đá Việt Nam thắng trận chung kết. Huấn luyện viên khen các cầu thủ."),
    CorpusPassage(id="p-luat", subset="LegalRAG",
                  text="Điều 5. Người lao động được nghỉ phép năm mười hai ngày làm việc."),
    CorpusPassage(id="p-songhong", subset="viQuAD",
                  text="Sông Hồng chảy qua Hà Nội và đổ ra vịnh Bắc Bộ. Phù sa sông Hồng màu đỏ."),
    CorpusPassage(id="p-caphe", subset="expert",
                  text="Cà phê chứa caffeine giúp tỉnh táo."),
    CorpusPassage(id="p-lua", subset="viQuAD",
                  text="Lúa nước được trồng nhiều ở đồng bằng sông Cửu Long. Nông dân gieo mạ vào mùa mưa. "
                       "Mùa gặt lúa thường vào cuối năm. Gạo xuất khẩu đi nhiều nước."),
]
WS = WhitespaceTokenCounter()
EMB = HashEmbedder(dim=512)


def _chunks():
    return chunk_corpus(CORPUS, WS, size=12, overlap=4)


def _dense_index(chunks):
    return DenseIndex(EMB.encode_passages([c.text for c in chunks]), chunks, {"model": EMB.name, "revision": "-"})


@pytest.fixture(scope="module")
def chunks():
    return _chunks()


def _make(method, chunks):
    dense = _dense_index(chunks) if method != "bm25" else None
    return Retriever(chunks, method=method, dense=dense, embedder=EMB if dense else None, default_k=3)


@pytest.mark.parametrize("method", ["dense", "bm25", "hybrid"])
def test_retrieve_finds_relevant_passage(method, chunks):
    if method != "dense":
        pytest.importorskip("rank_bm25")
    r = _make(method, chunks)
    cases = {
        "nghỉ phép năm của người lao động": "p-luat",
        "sông Hồng chảy qua đâu": "p-songhong",
        "caffeine trong cà phê": "p-caphe",
        "đội tuyển bóng đá thắng chung kết": "p-bongda",
    }
    for q, pid in cases.items():
        top = r.retrieve(q, k=2)
        assert top[0].metadata["passage_id"] == pid, (method, q, [p.id for p in top])


def test_retrieve_returns_core_passages_with_metadata(chunks):
    r = _make("dense", chunks)
    out = r.retrieve("mùa gặt lúa", k=3)
    assert len(out) == 3 and all(isinstance(p, Passage) for p in out)
    scores = [p.score for p in out]
    assert scores == sorted(scores, reverse=True)
    by_id = {c.id: c for c in chunks}
    for p in out:
        c = by_id[p.id]
        assert p.text == c.text and p.source == f"Vietnamese_RAG/{c.subset}"
        assert p.metadata["passage_id"] == c.passage_id and p.id.startswith(c.passage_id + "#")
        assert p.metadata["chunk_index"] == c.index and p.metadata["n_chunks"] == c.n_chunks
        assert p.metadata["method"] == "dense"
    assert len(r.retrieve("mùa gặt lúa")) == 3  # k mặc định = default_k


def test_long_passage_is_split_into_several_chunks(chunks):
    assert sum(c.passage_id == "p-lua" for c in chunks) > 1


def test_retrieve_batch_matches_single(chunks):
    r = _make("dense", chunks)
    qs = ["sông Hồng", "bóng đá", "luật lao động"]
    batch = r.retrieve_batch(qs, k=2)
    assert [[p.id for p in ps] for ps in batch] == [[p.id for p in r.retrieve(q, k=2)] for q in qs]


def test_rrf_fuse_by_hand():
    # chunk 1: 1/61 + 1/62; chunk 3: 1/63 + 1/61; chunk 2: 1/62
    fused = rrf_fuse([[1, 2, 3], [3, 1]], rrf_k=60, n=3)
    assert [i for i, _ in fused] == [1, 3, 2]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    # hoà điểm → chỉ số nhỏ trước
    assert [i for i, _ in rrf_fuse([[5], [4]], rrf_k=60, n=2)] == [4, 5]


def test_invalid_construction(chunks):
    with pytest.raises(ValueError):
        Retriever(chunks, method="dense")  # thiếu index + embedder
    with pytest.raises(ValueError):
        Retriever(chunks, method="sparse")  # type: ignore[arg-type]


def test_save_load_roundtrip_same_results(tmp_path, chunks):
    index = _dense_index(chunks)
    index.save(tmp_path / "idx")
    loaded = DenseIndex.load(tmp_path / "idx")
    assert np.array_equal(loaded.embeddings, index.embeddings)
    assert [c.model_dump() for c in loaded.chunks] == [c.model_dump() for c in chunks]
    assert loaded.meta == index.meta
    a = Retriever(chunks, method="dense", dense=index, embedder=EMB)
    b = Retriever(loaded.chunks, method="dense", dense=loaded, embedder=EMB)
    for q in ["sông Hồng", "nghỉ phép", "gạo xuất khẩu"]:
        assert [(p.id, p.score) for p in a.retrieve(q, 4)] == [(p.id, p.score) for p in b.retrieve(q, 4)]


def test_load_missing_index(tmp_path):
    with pytest.raises(FileNotFoundError):
        DenseIndex.load(tmp_path / "khong-co")


def test_from_config_with_injected_embedder(tmp_path, chunks):
    cfg = load_config(overrides={"paths": {"data_processed": str(tmp_path)},
                                 "retriever": {"index_name": "nho", "top_k": 2}})
    _dense_index(chunks).save(index_dir(cfg))
    r = Retriever.from_config(cfg, method="dense", embedder=EMB)
    out = r.retrieve("sông Hồng chảy qua đâu")
    assert len(out) == 2 and out[0].metadata["passage_id"] == "p-songhong"


def test_default_index_name():
    assert default_index_name("BAAI/bge-m3", 256, 32) == "bge-m3-c256-o32"
