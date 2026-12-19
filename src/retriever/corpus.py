"""Corpus truy xuất: passages của Vietnamese_RAG, khử trùng theo id (sha1 nội dung).

Corpus gồm passages của MỌI split (train/val/test), vì truy xuất cần có tài liệu chứa đáp án;
tách train/val/test ở mức câu hỏi, không ở mức tài liệu (docs/design-decisions.md mục 5.4).
Câu hỏi test chỉ dùng ở M6 / lần đo cuối cùng.
"""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel

from core.config import Config
from data import SPLITS, RagRecord, load_vietnamese_rag


class CorpusPassage(BaseModel):
    id: str      # = RagPassage.id (sha1 nội dung, 12 ký tự)
    text: str
    subset: str  # bộ con của Vietnamese_RAG đầu tiên chứa passage này


def corpus_from_records(records: Iterable[RagRecord]) -> list[CorpusPassage]:
    """Gom passages của các record, khử trùng theo id, sắp theo id (thứ tự cố định, tái lập được)."""
    seen: dict[str, CorpusPassage] = {}
    for rec in records:
        for p in rec.passages:
            prev = seen.get(p.id)
            if prev is None:
                seen[p.id] = CorpusPassage(id=p.id, text=p.text, subset=rec.subset)
            elif prev.text != p.text:  # không xảy ra nếu id là hash nội dung; kiểm tra cho chắc
                raise ValueError(f"passage {p.id} có hai nội dung khác nhau")
    return [seen[i] for i in sorted(seen)]


def build_corpus(cfg: Config | None = None) -> list[CorpusPassage]:
    """Corpus từ mọi split của Vietnamese_RAG đã xử lý (data/processed/vietnamese_rag)."""
    records: list[RagRecord] = []
    for split in SPLITS:
        records.extend(load_vietnamese_rag(split, cfg=cfg))
    return corpus_from_records(records)
