"""Schema chuẩn của dữ liệu đã xử lý (M1).

- AlpacaRecord: một mẫu SFT từ vi-alpaca.
- RagRecord: một câu hỏi của Vietnamese_RAG, cả 4 bộ con chuẩn hoá về cùng dạng.
- EvalRagSample: một mẫu của EvalRAGData (mẫu thiết kế eval cho M6).

RagRecord/EvalRagSample chuyển sang schema của core bằng to_query()/to_passages().
Nhãn (gold_passage_ids, answerable, answer) chỉ nằm ở đây, không đưa vào Query/Passage
để agent không nhìn thấy đáp án.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any, Literal, get_args

from pydantic import BaseModel, Field, model_validator

from core.schemas import Passage, Query

RagSubset = Literal["expert", "viQuAD", "LegalRAG", "BKAI_RAG"]
RAG_SUBSETS: tuple[str, ...] = get_args(RagSubset)
EVAL_RAG_SOURCE = "EvalRAGData"


# Ký tự vô hình hay gặp trong dữ liệu (zero-width space, word joiner, BOM). Không bỏ
# ‌/‍ vì chúng dùng để ghép emoji.
_INVISIBLE = re.compile("[​⁠﻿]")


def clean_text(text: str | None) -> str:
    """Chuẩn hoá Unicode NFC, bỏ ký tự vô hình, đổi \\r\\n thành \\n, bỏ khoảng trắng đầu/cuối.

    NFC để cùng một chữ tiếng Việt luôn có cùng chuỗi byte (dấu dựng sẵn và dấu tổ hợp
    nhìn giống nhau nhưng khác byte), nên hash và so khớp chuỗi mới ổn định.
    """
    if not text:
        return ""
    text = _INVISIBLE.sub("", unicodedata.normalize("NFC", text))
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def passage_id(text: str) -> str:
    """Id theo nội dung (sha1, 12 ký tự hex): cùng đoạn văn ở nhiều câu hỏi → cùng id."""
    return hashlib.sha1(clean_text(text).encode("utf-8")).hexdigest()[:12]


class AlpacaRecord(BaseModel):
    id: str  # "alpaca-<số dòng gốc, 5 chữ số>"
    instruction: str
    input: str = ""
    output: str


class RagPassage(BaseModel):
    id: str
    text: str

    @classmethod
    def from_text(cls, text: str) -> "RagPassage":
        t = clean_text(text)
        return cls(id=passage_id(t), text=t)


class RagRecord(BaseModel):
    """Một câu hỏi của Vietnamese_RAG sau chuẩn hoá.

    passages giữ thứ tự gốc của dataset (đoạn gold thường đứng đầu) → bên dùng
    (M3/M6) phải tự xáo thứ tự theo seed nếu đưa cho model.
    """

    id: str  # "<subset>-<số dòng gốc, 5 chữ số>"
    subset: RagSubset
    question: str
    answer: str = ""  # "" khi không trả lời được
    answerable: bool = True
    passages: list[RagPassage] = Field(min_length=1)
    gold_passage_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> "RagRecord":
        ids = [p.id for p in self.passages]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{self.id}: passage id bị trùng")
        unknown = set(self.gold_passage_ids) - set(ids)
        if unknown:
            raise ValueError(f"{self.id}: gold_passage_ids không có trong passages: {sorted(unknown)}")
        if self.answerable and not self.answer:
            raise ValueError(f"{self.id}: answerable=True nhưng answer rỗng")
        if not self.answerable and (self.answer or self.gold_passage_ids):
            raise ValueError(f"{self.id}: answerable=False thì answer và gold_passage_ids phải rỗng")
        return self

    @property
    def source(self) -> str:
        return f"Vietnamese_RAG/{self.subset}"

    def to_query(self) -> Query:
        return Query(id=self.id, text=self.question, metadata={"source": self.source})

    def to_passages(self) -> list[Passage]:
        return [Passage(id=p.id, text=p.text, source=self.source) for p in self.passages]


class EvalRagSample(BaseModel):
    """Một mẫu EvalRAGData: prompt gốc đã tách thành câu hỏi + các đoạn ngữ cảnh.

    Dataset không có cột nhóm năng lực nên không gán nhãn nhóm ở đây.
    """

    id: str  # "evalrag-<số dòng gốc, 3 chữ số>"
    row_index: int
    question: str
    passages: list[RagPassage] = Field(default_factory=list)
    answer: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_query(self) -> Query:
        return Query(id=self.id, text=self.question, metadata={"source": EVAL_RAG_SOURCE})

    def to_passages(self) -> list[Passage]:
        return [Passage(id=p.id, text=p.text, source=EVAL_RAG_SOURCE) for p in self.passages]
