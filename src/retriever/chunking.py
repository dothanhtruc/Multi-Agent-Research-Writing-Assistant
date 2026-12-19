"""Chunking: cắt passage thành đoạn ≤ chunk_size token, tách theo dòng → câu, overlap theo câu.

Quy tắc (docs/design-decisions.md mục 6):
1. Passage ≤ size token: giữ nguyên, 1 chunk (toàn bộ claim expert, phần lớn viQuAD).
2. Ngược lại tách thành đơn vị: mỗi dòng không rỗng → các câu. Câu nào vẫn > size token thì
   cắt cứng theo token: cửa sổ `size`, bước `size - overlap`, dùng offset ký tự của tokenizer.
3. Ghép tham lam các đơn vị liên tiếp tới ≤ size token. Chunk sau bắt đầu lại bằng các đơn vị
   cuối của chunk trước có tổng ≤ overlap token (overlap theo câu, không cắt giữa câu).
4. Text của chunk luôn là chuỗi con liên tục `passage.text[char_start:char_end]` nên map ngược
   về passage gốc chính xác. Chunk id = "<passage_id>#<thứ tự>".

Đếm token bằng tokenizer của embedding model (TokenCounter), để chunk không bị model cắt cụt.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from retriever.corpus import CorpusPassage


class Chunk(BaseModel):
    id: str            # "<passage_id>#<index>"
    passage_id: str
    subset: str
    index: int
    n_chunks: int
    char_start: int
    char_end: int
    n_tokens: int      # đếm lại trên chính text của chunk
    text: str


def chunk_id(passage_id: str, index: int) -> str:
    return f"{passage_id}#{index}"


# ---------------------------------------------------------------- tokenizer


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...

    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Khoảng ký tự (start, end) của từng token, không gồm token đặc biệt."""
        ...


class WhitespaceTokenCounter:
    """Token = chuỗi không chứa khoảng trắng. Dùng cho test (không cần tokenizer thật)."""

    _TOKEN = re.compile(r"\S+")

    def count(self, text: str) -> int:
        return sum(1 for _ in self._TOKEN.finditer(text))

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [m.span() for m in self._TOKEN.finditer(text)]


class HFTokenCounter:
    """Tokenizer của embedding model, đọc từ tokenizer.json (thư viện `tokenizers`, không cần torch)."""

    def __init__(self, tokenizer_json: str | Path):
        from tokenizers import Tokenizer

        self.path = str(tokenizer_json)
        self._tok = Tokenizer.from_file(self.path)
        self._tok.no_truncation()
        self._tok.no_padding()

    def count(self, text: str) -> int:
        return len(self._tok.encode(text, add_special_tokens=False).ids)

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [tuple(o) for o in self._tok.encode(text, add_special_tokens=False).offsets]


# ---------------------------------------------------------------- tách đơn vị

# Kết thúc câu: . ! ? … (có thể kèm ngoặc/nháy đóng), theo sau là khoảng trắng.
_SENT_END = re.compile(r"(?<=[.!?…])([\"'”’)\]]*)(\s+)")
# Từ đứng ngay trước dấu chấm mà không coi là hết câu: số ≤ 3 chữ số ("Điều 125."; năm "2020." vẫn
# tách), chữ hoa viết tắt ("TP.", "UBND."), một chữ cái ("a.").
_NO_BREAK_WORD = re.compile(r"(?:\d{1,3}|[A-ZĐ]{1,4}|\w)")
_LAST_WORD = re.compile(r"(\w+)\W*$")


def _strip_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def split_units(text: str) -> list[tuple[int, int]]:
    """Tách text thành khoảng ký tự của các câu, theo dòng trước rồi theo câu.

    Không tách khi chữ đầu câu sau là chữ thường ("v.v. và ..."), hoặc từ trước dấu chấm là số /
    chữ hoa viết tắt / một chữ cái ("Điều 5. Phạm vi", "TP. Hồ Chí Minh"). Tách thừa không gây hại
    nhiều vì các câu sẽ được ghép lại khi đóng gói chunk.
    """
    spans: list[tuple[int, int]] = []
    for line in re.finditer(r"[^\n]+", text):
        ls, le = line.span()
        start = ls
        for m in _SENT_END.finditer(text, ls, le):
            nxt = m.end()
            if nxt >= le or text[nxt].islower():
                continue
            word = _LAST_WORD.search(text, max(start, m.start() - 40), m.start())
            if word and _NO_BREAK_WORD.fullmatch(word.group(1)):
                continue
            span = _strip_span(text, start, m.end(1))
            if span:
                spans.append(span)
            start = nxt
        span = _strip_span(text, start, le)
        if span:
            spans.append(span)
    return spans


@dataclass(frozen=True)
class _Unit:
    start: int
    end: int
    n_tokens: int


def _hard_split(text: str, start: int, end: int, counter: TokenCounter, size: int, overlap: int) -> list[_Unit]:
    """Cắt một câu quá dài thành các cửa sổ `size` token, bước `size - overlap`."""
    offs = [(s + start, e + start) for s, e in counter.offsets(text[start:end]) if e > s]
    if not offs:
        return []
    step = size - overlap
    units = []
    i = 0
    while True:
        j = min(i + size, len(offs))
        span = _strip_span(text, offs[i][0], offs[j - 1][1])
        if span:
            units.append(_Unit(span[0], span[1], j - i))
        if j >= len(offs):
            break
        i += step
    return units


def _pack(units: Sequence[_Unit], size: int, overlap: int) -> list[tuple[int, int]]:
    """Ghép tham lam các đơn vị thành chunk ≤ size token, overlap bằng các đơn vị cuối ≤ overlap token."""
    chunks: list[tuple[int, int]] = []
    cur: list[_Unit] = []
    cur_tokens = 0
    for u in units:
        if cur and cur_tokens + u.n_tokens > size:
            chunks.append((cur[0].start, cur[-1].end))
            tail: list[_Unit] = []
            t = 0
            for v in reversed(cur):
                if t + v.n_tokens > overlap:
                    break
                tail.insert(0, v)
                t += v.n_tokens
            if t + u.n_tokens > size:  # không đủ chỗ cho overlap → bỏ overlap ở ranh giới này
                tail, t = [], 0
            cur, cur_tokens = tail, t
        cur.append(u)
        cur_tokens += u.n_tokens
    if cur:
        chunks.append((cur[0].start, cur[-1].end))
    # Overlap có thể làm chunk cuối nằm gọn trong chunk trước (vd. đơn vị cuối là cửa sổ cắt cứng) → bỏ.
    out: list[tuple[int, int]] = []
    for s, e in chunks:
        if out and s >= out[-1][0] and e <= out[-1][1]:
            continue
        out.append((s, e))
    return out


def chunk_passage(passage: CorpusPassage, counter: TokenCounter, size: int, overlap: int) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError(f"cần 0 <= overlap < size, nhận overlap={overlap}, size={size}")
    text = passage.text
    n_total = counter.count(text)
    if n_total <= size:
        spans = [(0, len(text))]
    else:
        units: list[_Unit] = []
        for s, e in split_units(text):
            n = counter.count(text[s:e])
            if n <= size:
                units.append(_Unit(s, e, n))
            else:
                units.extend(_hard_split(text, s, e, counter, size, overlap))
        spans = _pack(units, size, overlap) or [(0, len(text))]
    whole = spans == [(0, len(text))]
    return [
        Chunk(
            id=chunk_id(passage.id, i),
            passage_id=passage.id,
            subset=passage.subset,
            index=i,
            n_chunks=len(spans),
            char_start=s,
            char_end=e,
            n_tokens=n_total if whole else counter.count(text[s:e]),
            text=text[s:e],
        )
        for i, (s, e) in enumerate(spans)
    ]


def chunk_corpus(passages: Iterable[CorpusPassage], counter: TokenCounter, size: int, overlap: int) -> list[Chunk]:
    """Chunk toàn bộ corpus; thứ tự = thứ tự passage (theo id) rồi thứ tự chunk trong passage."""
    out: list[Chunk] = []
    for p in passages:
        out.extend(chunk_passage(p, counter, size, overlap))
    return out
