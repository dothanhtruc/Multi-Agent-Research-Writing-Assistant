"""BM25 (rank-bm25, BM25Okapi) trên cùng tập chunk với dense, làm baseline và nhánh lexical của hybrid.

Tokenize tiếng Việt theo âm tiết: NFC → chữ thường → các chuỗi \\w+ (giữ dấu, giữ số, không
stopword). Không tách từ ghép (pyvi): đơn giản, không thêm thư viện; IDF đã giảm trọng số từ phổ biến.
Index không lưu ra đĩa: dựng lại từ chunks.jsonl mất vài giây.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

import numpy as np

_WORD = re.compile(r"\w+")


def tokenize_vi(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFC", text).lower())


class BM25Index:
    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75):
        from rank_bm25 import BM25Okapi

        if not texts:
            raise ValueError("BM25Index cần ít nhất một văn bản")
        self.k1, self.b = k1, b
        self._bm25 = BM25Okapi([tokenize_vi(t) for t in texts], k1=k1, b=b)
        self.size = len(texts)

    def scores(self, query: str) -> np.ndarray:
        """Điểm BM25 của query với từng văn bản (theo thứ tự lúc dựng)."""
        tokens = tokenize_vi(query)
        if not tokens:
            return np.zeros(self.size)
        return np.asarray(self._bm25.get_scores(tokens), dtype=np.float64)
