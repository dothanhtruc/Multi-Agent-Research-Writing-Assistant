"""M6c bản 2 — đáp án câu tích hợp do chính model gốc sinh (docs mục 11.4).

Đáp án expert của dataset gần như là các claim ghép lại (13/419 mẫu chép dưới 70% ngữ cảnh), nên dạy model chép. Thay vào
đó: model gốc (qwen2.5-3b-llamacpp) trả lời mỗi câu train N_SAMPLES lần, giữ câu tốt nhất qua được mọi bộ lọc:
đủ ý, không chép, câu nào cũng gắn được trích dẫn và chỉ trích đoạn của chính câu hỏi.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from agents.common import REFUSAL_TEXT, bigram_coverage, contains_refusal, postprocess_answer
from core.schemas import Passage
from data.schemas import RagRecord
from eval.auto_metrics import KEY_POINT_MIN
from eval.m6b import copied_context
from training.rag_sft.targets import cite_answer, usable_answer

N_SAMPLES = 4
TEMPERATURE = 0.8
MIN_KEY_POINTS = 0.6   # tỉ lệ claim được nhắc tới
MAX_COPIED = 0.6       # tỉ lệ bigram của các claim bị chép
CITE_MIN = 0.4

# [k] đóng vai danh từ ("được nêu ở [1] và [3]", "tài liệu [2]"): gỡ số ra thì câu cụt
_CITATION_AS_NOUN = re.compile(r"(?i)\b(ở|trong|tại|từ|theo|và|hoặc|là|của|số|liệu|nguồn|đoạn)\s*\[\s*\d")
# "Theo tài liệu [3], X" → "X": prompt Writer cấm lời dẫn này, bỏ đi thì câu vẫn trọn
_LEAD_IN = re.compile(r"(?i)(^|[.!?]\s+|\n)(?:theo|dựa trên|dựa vào)\s+(?:các\s+|thông tin (?:từ|trong)\s+)*tài liệu"
                      r"(?:\s*(?:số\s*)?\[\d+\](?:\s*(?:,|và)\s*(?=\[))?)+\s*,\s*(\w)")
_FOREIGN_SCRIPT = re.compile(r"[\u0400-\u04ff\u0e00-\u0e7f\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")
# Qwen đôi khi chen từ Indonesia ("atau" = hoặc) hoặc dính chữ; danh sách lấy từ lần đọc các đáp án đạt
_FOREIGN_WORD = re.compile(r"(?i)\b(atau|dengan|untuk|yang|trananh)\b")


@dataclass(frozen=True)
class Scored:
    text: str          # đã gắn [k]
    key_points: float
    copied: float


def drop_lead_ins(raw: str) -> str:
    return _LEAD_IN.sub(lambda m: m[1] + m[2].upper(), raw)


def score_self_answer(rec: RagRecord, raw: str, shown: Sequence[Passage]) -> tuple[Scored | None, str]:
    """(đáp án dùng được, lý do loại). `shown` = danh sách tài liệu model đã thấy; claim của câu hỏi = rec.passages."""
    raw = drop_lead_ins(raw)
    text = postprocess_answer(raw, list(shown)).text
    if contains_refusal(text) or text == REFUSAL_TEXT:
        return None, "từ chối"
    if _CITATION_AS_NOUN.search(raw):
        return None, "trích dẫn nằm trong câu văn"
    if _FOREIGN_SCRIPT.search(text) or _FOREIGN_WORD.search(text) or not usable_answer(text, by_chatbot=True):
        return None, "câu chữ không dùng được"
    cited = cite_answer(text, shown, CITE_MIN)
    if cited is None:
        return None, "có câu không tài liệu nào chứa"
    # đo trên đáp án cuối: vị trí [k] đổi thì bigram đổi theo
    claims = [p.text for p in rec.passages]
    kp = sum(bigram_coverage(c, cited) >= KEY_POINT_MIN for c in claims) / len(claims)
    if kp < MIN_KEY_POINTS:
        return None, "thiếu ý"
    copied = copied_context(cited, claims)
    if copied >= MAX_COPIED:
        return None, "chép"
    own = {p.id for p in rec.passages}
    if any(shown[int(k) - 1].id not in own for k in re.findall(r"\[(\d+)\]", cited)):
        return None, "dùng đoạn không liên quan"
    return Scored(cited, kp, copied), ""


def pick_best(rec: RagRecord, raws: Sequence[str], shown: Sequence[Passage]) -> Scored | None:
    """Đủ ý nhất; bằng nhau thì ít chép hơn, rồi tới lượt sinh trước."""
    ok = [s for raw in raws if (s := score_self_answer(rec, raw, shown)[0])]
    return max(ok, key=lambda s: (s.key_points, -s.copied), default=None)
