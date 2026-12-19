"""Test trên dữ liệu thật. Tự skip nếu data/raw/ chưa có cache của dataset tương ứng.

Số dòng sau chia split phụ thuộc seed (42) và thuật toán chia: đổi một trong hai thì
các con số dưới đây phải cập nhật có chủ đích, kèm ghi chú trong docs/design-decisions.md.
"""

from __future__ import annotations

import pytest

from core.config import load_config
from data import eval_rag, vi_alpaca, vietnamese_rag
from data.hub import has_raw_cache
from data.splits import SPLITS
from data.store import dataset_dir, load_split
from data.schemas import AlpacaRecord, EvalRagSample, RagRecord

pytestmark = pytest.mark.data

CFG = load_config()


def _need(repo_id: str) -> None:
    if not has_raw_cache(repo_id, CFG):
        pytest.skip(f"chưa có cache {repo_id} trong data/raw (chạy scripts/prepare_data.py)")


def _ids(records) -> list[str]:
    return [r.id for r in records]


def _assert_disjoint(splits: dict[str, list]) -> None:
    sets = {s: set(_ids(splits[s])) for s in SPLITS if s in splits}
    for a in sets:
        for b in sets:
            if a < b:
                assert not sets[a] & sets[b], f"{a} và {b} giao nhau"


def _assert_matches_saved(name: str, splits: dict[str, list], model) -> None:
    """Bản dựng trong tiến trình này phải trùng id với bản đã lưu (nếu đã chạy prepare)."""
    if not (dataset_dir(name, CFG) / "meta.json").exists():
        return
    for s, records in splits.items():
        assert _ids(load_split(name, s, model, CFG)) == _ids(records), f"{name}/{s} khác bản đã lưu"


# ---------------------------------------------------------------- vi-alpaca


@pytest.fixture(scope="module")
def alpaca():
    _need(vi_alpaca.REPO_ID)
    return vi_alpaca.build_vi_alpaca(CFG)


def test_vi_alpaca_counts(alpaca):
    splits, meta = alpaca
    assert meta["stats"] == {"raw": 50006, "dropped_empty": 1, "dropped_duplicate": 0, "kept": 50005}
    assert {s: len(splits[s]) for s in SPLITS} == {"train": 48005, "val": 1000, "test": 1000}


def test_vi_alpaca_splits(alpaca):
    splits, _ = alpaca
    _assert_disjoint(splits)
    recs = [r for s in SPLITS for r in splits[s]]
    again = vi_alpaca.split_vi_alpaca(sorted(recs, key=lambda r: r.id), CFG.seed)
    assert {s: _ids(again[s]) for s in SPLITS} == {s: _ids(splits[s]) for s in SPLITS}
    _assert_matches_saved(vi_alpaca.NAME, splits, AlpacaRecord)


# ---------------------------------------------------------------- Vietnamese_RAG

RAG_EXPECTED = {
    #            raw,  kept, answerable, (train, val, test)
    "expert":   (1772, 1769, 1769, (1415, 177, 177)),
    "viQuAD":   (2321, 2321, 1667, (1857, 232, 232)),
    "LegalRAG": (3176, 3176, 3176, (2525, 320, 331)),
    "BKAI_RAG": (1141, 1141, 1141, (913, 114, 114)),
}


@pytest.fixture(scope="module")
def rag():
    _need(vietnamese_rag.REPO_ID)
    return vietnamese_rag.build_vietnamese_rag(CFG)


@pytest.mark.parametrize("subset", list(RAG_EXPECTED))
def test_vietnamese_rag_counts(rag, subset):
    splits, meta = rag
    raw, kept, answerable, sizes = RAG_EXPECTED[subset]
    m = meta["subsets"][subset]
    assert (m["raw"], m["kept"], m["answerable"]) == (raw, kept, answerable)
    got = tuple(sum(r.subset == subset for r in splits[s]) for s in SPLITS)
    assert got == sizes


def test_vietnamese_rag_splits_disjoint_by_id_and_group(rag):
    splits, _ = rag
    _assert_disjoint(splits)
    owner: dict[tuple[str, str], str] = {}
    for s in SPLITS:
        for r in splits[s]:
            key = (r.subset, vietnamese_rag.group_key(r))
            assert owner.setdefault(key, s) == s, f"nhóm {key} nằm ở cả {owner[key]} và {s}"


def test_vietnamese_rag_split_reproducible(rag):
    splits, _ = rag
    for subset in RAG_EXPECTED:
        recs = sorted((r for s in SPLITS for r in splits[s] if r.subset == subset), key=lambda r: r.id)
        again = vietnamese_rag.split_subset(recs, CFG.seed)
        for s in SPLITS:
            assert _ids(again[s]) == [r.id for r in splits[s] if r.subset == subset]
    _assert_matches_saved(vietnamese_rag.NAME, splits, RagRecord)


def test_vietnamese_rag_labels(rag):
    splits, _ = rag
    recs = [r for s in SPLITS for r in splits[s]]
    # chỉ viQuAD có câu không trả lời được; câu trả lời được của viQuAD có đáp án trong đoạn gold
    assert {r.subset for r in recs if not r.answerable} == {"viQuAD"}
    viquad = [r for r in recs if r.subset == "viQuAD" and r.answerable]
    gold_text = {r.id: next(p.text for p in r.passages if p.id == r.gold_passage_ids[0]) for r in viquad}
    assert all(r.answer in gold_text[r.id] for r in viquad)
    # mỗi split test đều có câu không trả lời được (M6 cần cho nhóm "từ chối")
    assert sum(not r.answerable for r in splits["test"]) > 0


# ---------------------------------------------------------------- EvalRAGData


@pytest.fixture(scope="module")
def evalrag():
    _need(eval_rag.REPO_ID)
    return eval_rag.build_eval_rag_data(CFG)


def test_eval_rag_counts(evalrag):
    splits, _ = evalrag
    samples = splits["test"]
    assert len(samples) == 120
    assert sum(s.metadata["numbered_contexts"] for s in samples) == 80
    assert all(s.question and s.answer and s.passages for s in samples)
    _assert_matches_saved(eval_rag.NAME, splits, EvalRagSample)
