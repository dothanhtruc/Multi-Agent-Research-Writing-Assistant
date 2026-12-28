"""M6c — câu trả lời mục tiêu có trích dẫn [k].

Số [k] luôn suy từ nội dung: mỗi câu trích tài liệu trùng chữ với nó nhiều nhất trong đúng danh sách tài liệu mà model
thấy, và câu không tài liệu nào chứa thì cả mẫu bị loại. Không dùng lại [k] có sẵn trong `revised_answer` của expert:
số đó trỏ tới nguồn gốc của ExpertQA, không phải thứ tự "Bối cảnh N" (chỉ ~15% trùng vị trí).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from agents.common import bigram_coverage, contains_refusal, split_sentences, syllables
from core.schemas import Passage
from data.schemas import RagRecord
from eval.eval_set import contains_answer

MAX_ANSWER_SYLLABLES = 200    # prompt Writer yêu cầu ~150 từ; đáp án expert có trung vị 160 âm tiết
SHORT_SENTENCE = 5
SENTENCE_MAX_SYLLABLES = 60   # câu nguồn của viQuAD
SENTENCE_MIN_QUESTION = 0.4   # tỉ lệ âm tiết của câu hỏi có trong câu nguồn

_OLD_CITATION = re.compile(r"\s*\[\s*(?:số\s*)?\d+(?:\s*[,;\-–]\s*\d+)*\s*\]")
_BRACKET_NOTE = re.compile(r"\s*\[[^\]]*\]")   # "[cần dẫn nguồn]", "[a]" của Wikipedia
_END_PUNCT = re.compile(r"^(.*?)([.!?:;…]*)$", re.S)
_LIST_MARK = re.compile(r"^(?:[-–•+*]|\d{1,2}[.)]|[a-zđ][.)])\s*$", re.I)
_MOJIBAKE = re.compile(r"[ÃÂâÎÏ][\u0080-\u00bfˆ‚„€™œ]|\ufffd")
# Đáp án expert do chatbot sinh ("Là một mô hình ngôn ngữ AI, tôi…"); tin tức BKAI thì "tôi" có thể là lời trích
_FIRST_PERSON = re.compile(r"(?i)\btôi\b")
# Đáp án bị cắt giữa câu: không có dấu kết, và đã có câu trước đó hoặc dừng ở một từ chức năng
_ENDS_CLEANLY = re.compile(r"[.!?…:;)\]\"”'’%]\s*$")
_CUT_WORD = re.compile(r"(?i)\b(là|của|và|với|rằng|như|gồm|hoặc|để|do|vì|cho|theo|tại|từ|các|những|một|có thể)\s*$")
# Lời dẫn của hệ thống gốc, hoặc nhắc tới "đoạn văn/ngữ cảnh" thay vì trả lời
_META_TALK = re.compile(
    r"(?i)\b(ngữ|bối) cảnh (được|đã|trên|này|\d)|đoạn (văn|trích)|kết quả tìm kiếm|tôi (đã|không) tìm|\bID\b"
    r"|được cung cấp|(^|[.!?]\s+)theo (các )?(tài liệu|nguồn|thông tin)")
# Câu nguồn không đứng riêng được: mở đầu bằng từ nối hoặc đại từ thay cho đối tượng ở câu trước
_DANGLING = re.compile(
    r"(?i)^(thứ (hai|ba|tư|năm)|tuy|nhưng|và|hoặc|ngoài ra|do (đó|vậy)|vì (thế|vậy)|bởi vậy|bên cạnh đó|trong khi đó|"
    r"đồng thời|sau đó|khi đó|lúc (này|đó)|từ đó|ngược lại|mặt khác|hơn nữa|ví dụ|cụ thể|điều|việc này|đây|đó|nó|"
    r"chúng|họ|ông|bà|cô|anh ta|cả hai)\b|^\S+(\s\S+){0,2}\s(này|đó|ấy|trên)\b")


def source_passage_id(p: Passage) -> str:
    """Id passage gốc: chunk của retriever ghi ở metadata, passage của dataset thì chính là id."""
    return p.metadata.get("passage_id", p.id)


def strip_citations(text: str) -> str:
    """Bỏ [k] cũ và dấu ** của markdown, dọn khoảng trắng trước dấu câu."""
    text = _OLD_CITATION.sub("", text)
    text = re.sub(r"\*\s?\*", "", text)
    return re.sub(r"[ \t]+([.,;:!?])", r"\1", text).strip()


def _units(line: str) -> list[str]:
    """Các câu của một dòng; mẩu đầu dòng quá ngắn ("1.", "a)") được nối vào câu sau."""
    out: list[str] = []
    carry = ""
    for s in split_sentences(line):
        s = f"{carry} {s}".strip()
        carry = ""
        if _LIST_MARK.match(s):
            carry = s
        else:
            out.append(s)
    if carry:
        out.append(carry)
    return out


def _with_citation(sentence: str, k: int) -> str:
    body, punct = _END_PUNCT.match(sentence).groups()
    return f"{body.rstrip()} [{k}]{punct or '.'}"


def cite_answer(answer: str, passages: Sequence[Passage], min_coverage: float,
                gold_ids: frozenset[str] = frozenset()) -> str | None:
    """Gắn [k] vào cuối mỗi câu, ngay trước dấu câu. None nếu có câu không tài liệu nào chứa đủ min_coverage.

    gold_ids: id passage gốc của đoạn gold. Khi trùng chữ ngang nhau thì ưu tiên đoạn gold; câu dưới SHORT_SENTENCE âm
    tiết ("Có.", "5 điểm.") khớp ngẫu nhiên với quá nhiều đoạn nên chỉ được trích đoạn gold.
    """
    is_gold = [source_passage_id(p) in gold_ids for p in passages]
    lines = []
    for line in strip_citations(answer).split("\n"):
        cited = []
        for s in _units(line):
            if not syllables(s):
                continue
            short = bool(gold_ids) and len(syllables(s)) < SHORT_SENTENCE
            ranked = [(bigram_coverage(s, p.text), g, -i) for i, (p, g) in enumerate(zip(passages, is_gold))
                      if g or not short]
            best, _, neg = max(ranked, default=(0.0, False, 0))
            if best < min_coverage:
                return None
            cited.append(_with_citation(s, 1 - neg))
        if cited:
            lines.append(" ".join(cited))
    return "\n".join(lines) or None


def is_truncated(text: str) -> bool:
    text = text.strip()
    return not _ENDS_CLEANLY.search(text) and (len(split_sentences(text)) > 1 or bool(_CUT_WORD.search(text)))


def usable_answer(answer: str, *, by_chatbot: bool = False) -> bool:
    """Đáp án dùng được làm mục tiêu: không quá dài, không bị cắt, không có lời dẫn hệ thống gốc, chữ hỏng hay câu từ
    chối. by_chatbot (expert): bỏ thêm câu xưng "tôi"."""
    text = strip_citations(answer)
    if by_chatbot and _FIRST_PERSON.search(text):
        return False
    return (not is_truncated(text) and 0 < len(syllables(text)) <= MAX_ANSWER_SYLLABLES and not _META_TALK.search(text)
            and not _MOJIBAKE.search(text) and not contains_refusal(text))


def viquad_answer(rec: RagRecord) -> str | None:
    """Đáp án viQuAD là cụm ngắn → câu nguồn trong đoạn gold nếu câu đó đứng riêng được, nếu không thì chính cụm đáp án.

    None nếu đáp án không nằm nguyên vẹn trong đoạn gold (đáp án bị cắt chữ).
    """
    gold = rec.passages[0].text
    if not contains_answer(rec.answer, gold):
        return None
    question = set(syllables(rec.question))
    best, best_overlap = "", 0.0
    for s in split_sentences(gold):
        if contains_answer(rec.answer, s):
            overlap = len(question & set(syllables(s))) / max(1, len(question))
            if overlap > best_overlap:
                best, best_overlap = s, overlap
    sentence = re.sub(r"\s+", " ", _BRACKET_NOTE.sub("", best)).strip()
    if (best_overlap >= SENTENCE_MIN_QUESTION and len(syllables(sentence)) <= SENTENCE_MAX_SYLLABLES
            and not _DANGLING.search(sentence) and contains_answer(rec.answer, sentence)):
        return sentence
    short = _BRACKET_NOTE.sub("", rec.answer).strip(" .,;:")
    return short[:1].upper() + short[1:] if short else None


def cite_viquad(rec: RagRecord, passages: Sequence[Passage]) -> str | None:
    """Mục tiêu của câu viQuAD, trích đoạn (hoặc chunk) gold có chứa đáp án. None nếu không có đoạn đó."""
    text = viquad_answer(rec)
    if text is None:
        return None
    gold = [(bigram_coverage(text, p.text), -k) for k, p in enumerate(passages, start=1)
            if source_passage_id(p) == rec.passages[0].id and contains_answer(rec.answer, p.text)]
    return _with_citation(text, -max(gold)[1]) if gold else None
