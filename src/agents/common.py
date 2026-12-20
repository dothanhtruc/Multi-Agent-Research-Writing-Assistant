"""Phần dùng chung của các agent: câu từ chối, trích dẫn [k], ước lượng token, cắt passages.

Quy ước (docs/design-decisions.md mục 7):
- Passages được đánh số [1], [2], ... theo đúng thứ tự đầu vào. Writer, Critic và Editor phải
  nhận cùng một danh sách passages, cùng thứ tự, thì số [k] mới chỉ cùng một tài liệu.
- Khi tài liệu không đủ thông tin, Writer/Editor viết đúng REFUSAL_TEXT. M4 đặt
  FinalAnswer.refused và M6 nhận diện từ chối bằng is_refusal().
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from core.schemas import Passage

REFUSAL_TEXT = "Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này."

# ---------------------------------------------------------------- chuẩn hoá để so khớp

_CITATION_ANY = re.compile(r"\[[\d\s,;\-–]*\]")
_NON_WORD = re.compile(r"[^\w\s]")
_SPACES = re.compile(r"\s+")


def normalize_for_match(text: str) -> str:
    """NFC, chữ thường, bỏ trích dẫn [k], bỏ dấu câu, gộp khoảng trắng."""
    text = unicodedata.normalize("NFC", text or "").lower()
    text = _CITATION_ANY.sub(" ", text)
    text = _NON_WORD.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


_REFUSAL_NORM = normalize_for_match(REFUSAL_TEXT)
# Phần lõi (bỏ chủ ngữ "tôi"): model đôi khi viết thiếu chữ "Tôi" ở đầu câu từ chối.
_REFUSAL_CORE = _REFUSAL_NORM.removeprefix("tôi ")


def is_refusal(text: str) -> bool:
    """True nếu text BẮT ĐẦU bằng câu từ chối cố định (bỏ qua hoa/thường, dấu câu, [k], chữ "Tôi")."""
    return normalize_for_match(text).removeprefix("tôi ").startswith(_REFUSAL_CORE)


def contains_refusal(text: str) -> bool:
    """True nếu câu từ chối nằm ở bất kỳ đâu trong text (vd. sau một phần câu trả lời)."""
    return _REFUSAL_CORE in normalize_for_match(text)


def syllables(text: str) -> list[str]:
    """Tách âm tiết: NFC → chữ thường → \\w+ (giữ dấu tiếng Việt, giữ số)."""
    return re.findall(r"\w+", unicodedata.normalize("NFC", text or "").lower())


def bigram_coverage(needle: str, haystack: str) -> float:
    """Tỉ lệ bigram âm tiết của needle có trong haystack (1 âm tiết → so unigram)."""
    a, h = syllables(needle), syllables(haystack)
    if not a:
        return 0.0
    if len(a) == 1:
        return float(a[0] in set(h))
    ab = set(zip(a, a[1:]))
    return len(ab & set(zip(h, h[1:]))) / len(ab)


def find_in_passages(evidence: str, passages: Sequence[Passage], min_coverage: float = 0.8) -> int | None:
    """Số thứ tự (1-based) của passage chứa evidence (theo bigram_coverage), None nếu không có.

    Dùng để kiểm tra đoạn "trích nguyên văn" model đưa ra có thật trong tài liệu không:
    model hay chép lệch vài chữ nên không đòi khớp tuyệt đối.
    """
    if len(syllables(evidence)) < 3:
        return None
    best_k, best = None, 0.0
    for k, p in enumerate(passages, start=1):
        c = bigram_coverage(evidence, p.text)
        if c > best:
            best_k, best = k, c
    return best_k if best >= min_coverage else None


def clean_quote(text: str, max_chars: int = 300) -> str:
    """Đoạn trích của model để đưa vào mô tả lỗi: bỏ tiền tố "[k] " model hay chép theo, gộp
    khoảng trắng, cắt bớt nếu quá dài."""
    text = _SPACES.sub(" ", re.sub(r"^\s*\[\d+\]\s*", "", text or "")).strip()
    return text if len(text) <= max_chars else text[: max_chars - 1].rstrip() + "…"


def span_in_text(span: str, text: str, min_coverage: float = 0.8) -> bool:
    """span có phải trích đoạn của text không: chuỗi con sau chuẩn hoá, hoặc ≥ 80% bigram âm tiết
    của span có trong text (model hay chép lệch vài chữ)."""
    s = normalize_for_match(span)
    if not s:
        return False
    return s in normalize_for_match(text) or bigram_coverage(span, text) >= min_coverage


_SENTENCE_BREAK = re.compile(r"(?<=[.!?…])\s+|\n+")
_LEADING_CITATIONS = re.compile(r"((?:\[[\d\s,;\-–]+\]\s*)+)")


def split_sentences(text: str) -> list[str]:
    """Tách câu theo dấu kết thúc câu và xuống dòng. Mẩu quá ngắn (vd. chỉ có "[3]" đứng sau dấu
    chấm) được nối vào câu trước để trích dẫn đi cùng câu của nó."""
    out: list[str] = []
    for part in _SENTENCE_BREAK.split(text or ""):
        part = part.strip()
        if not part:
            continue
        lead = _LEADING_CITATIONS.match(part)
        if out and lead:  # "... năm 2001. [3] Câu sau" → [3] thuộc câu trước
            out[-1] = f"{out[-1]} {lead.group(1).strip()}"
            part = part[lead.end():].strip()
            if not part:
                continue
        if out and len(syllables(normalize_for_match(part))) < 3:
            out[-1] = f"{out[-1]} {part}"
        else:
            out.append(part)
    return out


_VI_CHARS = set("ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ")


def vietnamese_ratio(text: str) -> float:
    """Tỉ lệ từ có chữ cái riêng của tiếng Việt. Chỉ để thống kê (câu tiếng Việt thường ≥ 0,4)."""
    words = re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", text or "").lower())
    if not words:
        return 0.0
    return round(sum(any(c in _VI_CHARS for c in w) for w in words) / len(words), 3)


# ---------------------------------------------------------------- trích dẫn

# [2], [1, 3], [1;3], [1-3], [1–3]; khoảng trắng tuỳ ý. Ngoặc vuông chứa chữ (vd. [EMIM]) không động tới.
_CITATION = re.compile(r"\[\s*(\d+(?:\s*[,;\-–]\s*\d+)*)\s*\]")
_MAX_RANGE = 20  # [1-100] không phải trích dẫn hợp lệ


@dataclass
class Citations:
    text: str                 # text sau khi bỏ số trích dẫn không hợp lệ
    cited: list[int]          # số hợp lệ (1-based), theo thứ tự xuất hiện đầu tiên, không trùng
    invalid: list[int] = field(default_factory=list)  # số ngoài 1..n (đã bỏ khỏi text)


def _expand(group: str) -> list[int]:
    out: list[int] = []
    for part in re.split(r"\s*[,;]\s*", group.strip()):
        m = re.fullmatch(r"(\d+)\s*[\-–]\s*(\d+)", part)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            out.extend(range(lo, hi + 1) if 0 <= hi - lo <= _MAX_RANGE else [lo, hi])
        elif part:
            out.append(int(part))
    return out


def parse_citations(text: str, n_passages: int) -> Citations:
    """Tìm trích dẫn [k] trong text; k hợp lệ khi 1 ≤ k ≤ n_passages.

    Số không hợp lệ bị bỏ khỏi text (cả cặp ngoặc nếu không còn số nào), để bản nháp không
    trỏ tới tài liệu không tồn tại.
    """
    cited: list[int] = []
    invalid: list[int] = []

    def repl(m: re.Match[str]) -> str:
        nums = _expand(m.group(1))
        good = [k for k in nums if 1 <= k <= n_passages]
        invalid.extend(k for k in nums if not 1 <= k <= n_passages)
        for k in good:
            if k not in cited:
                cited.append(k)
        if len(good) == len(nums):
            return m.group(0)
        return "[" + ", ".join(dict.fromkeys(str(k) for k in good)) + "]" if good else ""

    new_text = _CITATION.sub(repl, text)
    if invalid:
        new_text = re.sub(r"[ \t]+([.,;:!?])", r"\1", new_text)  # bỏ khoảng trắng thừa trước dấu câu
        new_text = re.sub(r"[ \t]{2,}", " ", new_text).strip()
    return Citations(text=new_text, cited=cited, invalid=invalid)


@dataclass
class Answer:
    """Kết quả hậu xử lý output văn bản của Writer/Editor."""

    text: str
    passage_ids: list[str]
    info: dict[str, Any]


def postprocess_answer(raw: str, passages: Sequence[Passage]) -> Answer:
    """Chuẩn hoá output văn bản của model thành (text, passage_ids) cho Draft.

    - Rỗng → câu từ chối, info["fallback"] = "empty_output" (không có gì thì từ chối, không bịa);
      chỉ có trích dẫn (model 3B đôi khi trả về mỗi "[1]") → như rỗng, fallback = "citation_only_output".
    - Bắt đầu bằng câu từ chối → text = đúng REFUSAL_TEXT, passage_ids = [] (bỏ [k] thừa).
    - Còn lại: bỏ trích dẫn không hợp lệ; passage_ids = id các passage được trích.
    """
    text = (raw or "").strip()
    if not normalize_for_match(text):  # rỗng, hoặc chỉ có trích dẫn/dấu câu (vd. "[1]")
        info = {"refused": True, "fallback": "empty_output" if not text else "citation_only_output"}
        return Answer(REFUSAL_TEXT, [], info)
    if is_refusal(text):
        info: dict[str, Any] = {"refused": True}
        if text != REFUSAL_TEXT:
            info["refusal_normalized_from"] = text  # có [k] thừa hoặc câu viết thêm sau lời từ chối
        return Answer(REFUSAL_TEXT, [], info)
    c = parse_citations(text, len(passages))
    info = {
        "refused": False,
        "cited": c.cited,
        "invalid_citations": c.invalid,
        "no_citation": not c.cited,
        "mixed_refusal": contains_refusal(text),
        "vi_ratio": vietnamese_ratio(c.text),
    }
    return Answer(c.text, [passages[k - 1].id for k in c.cited], info)


# ---------------------------------------------------------------- token và passages


def estimate_tokens(text: str, chars_per_token: float) -> int:
    """Ước lượng số token Qwen2.5 (Ollama không có endpoint tokenize). Cố ý ước lượng dư."""
    return math.ceil(len(text or "") / chars_per_token)


def format_passages(passages: Sequence[Passage]) -> str:
    """Đánh số passages theo thứ tự: "[1] ...\\n\\n[2] ..."."""
    return "\n\n".join(f"[{k}] {p.text.strip()}" for k, p in enumerate(passages, start=1))


_MIN_KEEP_TOKENS = 50  # còn ít hơn chừng này thì bỏ hẳn passage thay vì giữ một mẩu vụn


def _cut_at_sentence(text: str, max_chars: int) -> str:
    cut = text[:max_chars]
    ends = [m.end() for m in re.finditer(r"[.!?…](?=\s)|\n", cut)]
    if ends and ends[-1] >= max_chars // 2:
        cut = cut[: ends[-1]]
    return cut.rstrip() + " …"


def fit_passages(
    passages: Sequence[Passage], budget_tokens: int, chars_per_token: float
) -> tuple[list[Passage], dict[str, list[str]]]:
    """Giữ passages theo thứ tự cho tới khi hết ngân sách token.

    Passage làm tràn ngân sách bị cắt ở ranh giới câu (thêm " …"), các passage sau bị bỏ.
    Số thứ tự [k] của các passage còn lại không đổi vì chỉ bỏ ở cuối.
    Trả về (passages đã cắt, {"truncated": [id], "dropped": [id]}).
    """
    kept: list[Passage] = []
    info: dict[str, list[str]] = {"truncated": [], "dropped": []}
    used = 0
    for i, p in enumerate(passages):
        cost = estimate_tokens(f"[{i + 1}] {p.text.strip()}\n\n", chars_per_token)
        if used + cost <= budget_tokens:
            kept.append(p)
            used += cost
            continue
        left = budget_tokens - used
        if left >= _MIN_KEEP_TOKENS:
            max_chars = int((left - 3) * chars_per_token)  # 3 token cho "[k] " và " …"
            kept.append(p.model_copy(update={"text": _cut_at_sentence(p.text.strip(), max_chars)}))
            info["truncated"].append(p.id)
            info["dropped"].extend(q.id for q in passages[i + 1:])
        else:
            info["dropped"].extend(q.id for q in passages[i:])
        break
    return kept, info
