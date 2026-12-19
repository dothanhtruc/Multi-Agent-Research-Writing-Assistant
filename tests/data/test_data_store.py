import pytest

from core.config import load_config
from data import load_vi_alpaca, load_vietnamese_rag
from data.schemas import AlpacaRecord, RagPassage, RagRecord
from data.store import read_meta, save_dataset


@pytest.fixture
def cfg(tmp_path):
    return load_config(overrides={"paths": {"data_processed": str(tmp_path)}})


def _rag(i, subset):
    p = RagPassage.from_text(f"Đoạn {i}")
    return RagRecord(id=f"{subset}-{i:05d}", subset=subset, question=f"Hỏi {i}?", answer="Đáp",
                     passages=[p], gold_passage_ids=[p.id])


def test_roundtrip_vietnamese_rag_and_subset_filter(cfg, tmp_path):
    splits = {"train": [_rag(0, "viQuAD"), _rag(1, "LegalRAG")], "val": [], "test": [_rag(2, "viQuAD")]}
    save_dataset("vietnamese_rag", splits, {"seed": 42}, cfg)
    assert load_vietnamese_rag("train", cfg=cfg) == splits["train"]
    assert [r.id for r in load_vietnamese_rag("train", subsets=["LegalRAG"], cfg=cfg)] == ["LegalRAG-00001"]
    assert load_vietnamese_rag("val", cfg=cfg) == []
    assert read_meta("vietnamese_rag", cfg) == {"seed": 42}
    # tiếng Việt ghi thẳng, không escape \uXXXX
    assert "Hỏi 0?" in (tmp_path / "vietnamese_rag" / "train.jsonl").read_text(encoding="utf-8")


def test_load_errors(cfg):
    with pytest.raises(FileNotFoundError, match="prepare_data.py"):
        load_vi_alpaca("train", cfg=cfg)
    with pytest.raises(ValueError):
        load_vi_alpaca("dev", cfg=cfg)
    save_dataset("vietnamese_rag", {"train": []}, {}, cfg)
    with pytest.raises(ValueError):
        load_vietnamese_rag("train", subsets=["khong_co"], cfg=cfg)


def test_roundtrip_alpaca(cfg):
    recs = [AlpacaRecord(id="alpaca-00000", instruction="Dịch", output="OK")]
    save_dataset("vi_alpaca", {"test": recs}, {}, cfg)
    assert load_vi_alpaca("test", cfg=cfg) == recs
