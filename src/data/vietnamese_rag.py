"""Vietnamese_RAG (sailor2/Vietnamese_RAG): chuẩn hoá 4 bộ con về RagRecord.

Schema thật của từng bộ con: xem bảng trong CLAUDE.md. Tóm tắt cách map:

| Bộ con   | passages                                   | gold                          |
|----------|--------------------------------------------|-------------------------------|
| expert   | mỗi khối "Bối cảnh N:" của revised_claims  | tất cả passages               |
| viQuAD   | 4 đoạn "Ngữ cảnh 0..3" trong contexts      | đoạn 0 nếu trả lời được, [] nếu không |
| LegalRAG | 5 phần tử của context                      | đoạn 1 (nhãn nhiễu)           |
| BKAI_RAG | 5 phần tử của context                      | đoạn 1                        |

Chia split riêng trong từng bộ con, 80/10/10, theo nhóm = đoạn đầu tiên (expert: chính câu đó).
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterable
from typing import Any

from core.config import Config, load_config
from data.hub import REVISIONS, load_hf_split
from data.schemas import RAG_SUBSETS, RagPassage, RagRecord, clean_text
from data.splits import SPLITS, ratio_sizes, split_by_group
from data.store import load_split

REPO_ID = "sailor2/Vietnamese_RAG"
NAME = "vietnamese_rag"
VAL_FRAC = 0.1
TEST_FRAC = 0.1

# "ngữ cảnh 3: ..." (LegalRAG/BKAI) hoặc "Bối cảnh 1: ..." (expert) ở đầu đoạn
_CTX_PREFIX = re.compile(r"^\s*(?:ngữ|bối)\s+cảnh\s*\d+\s*:\s*", re.IGNORECASE)
# Marker bắt đầu một claim của expert; claim kéo dài tới marker kế tiếp
_CLAIM_MARKER = re.compile(r"(?:^|\n)[ \t]*(?:Bối|Ngữ) cảnh\s*\d+\s*:[ \t]*", re.IGNORECASE)
# Trích dẫn: "[3]", "[7 ]", "[3, 4]", "[5-7]", "[số 8]" (GPT dịch nhầm "[8]").
# Không đụng tới ngoặc vuông có chữ khác như "[EMIM]", "[(NH4)2WO4]" (ký hiệu hoá học).
_CITATION = re.compile(r"[ \t]*\[\s*(?:số\s*)?\d+(?:\s*[-–,]\s*\d+)*\s*\]")
# Marker đoạn của viQuAD: "Ngữ cảnh 0: ...\nNgữ cảnh 1: ...\n Ngữ cảnh 2: ..." (có khi thụt 1 dấu cách)
_VIQUAD_MARKER = re.compile(r"(?:^|\n)[ \t]*Ngữ cảnh (\d+):[ \t]*")
VIQUAD_N_CONTEXTS = 4


# ---------------------------------------------------------------- hàm parse thuần (test được không cần dữ liệu)


def strip_context_prefix(text: str) -> str:
    return _CTX_PREFIX.sub("", clean_text(text), count=1)


def make_passages(texts: Iterable[str]) -> list[RagPassage]:
    """Chuỗi → RagPassage; bỏ đoạn rỗng và đoạn trùng trong cùng một câu (giữ thứ tự)."""
    out: list[RagPassage] = []
    seen: set[str] = set()
    for t in texts:
        if not clean_text(t):
            continue
        p = RagPassage.from_text(t)
        if p.id not in seen:
            seen.add(p.id)
            out.append(p)
    return out


def split_expert_claims(raw: str | None) -> list[str]:
    """Tách revised_claims thành các claim.

    Tách theo marker "Bối cảnh N:" chứ không theo dòng: ~60 câu có dòng không marker,
    đó là đoạn nối tiếp của claim trước nên được gộp vào claim đó. Phần trước marker đầu
    tiên bị bỏ. Bỏ dòng "/NA" (rác của quá trình sinh dữ liệu) và trích dẫn "[k]".
    """
    text = clean_text(raw)
    if not text:
        return []
    blocks = _CLAIM_MARKER.split(text)[1:]  # [0] là phần trước marker đầu tiên
    claims = []
    for block in blocks:
        lines = [ln for ln in block.split("\n") if ln.strip() != "/NA"]
        claim = _CITATION.sub("", "\n".join(lines))
        claim = re.sub(r"\n{3,}", "\n\n", claim).strip()
        if claim:
            claims.append(claim)
    return claims


def parse_numpy_answers(raw: str | None) -> list[str]:
    """Parse chuỗi repr numpy của viQuAD → danh sách text đáp án.

    Vd. "{'text': array(['a', 'b'], dtype=object), 'answer_start': array([1, 5])}".
    Đáp án có thể chứa "]" nên không tách bằng regex; đổi "array(...)" thành
    tuple rồi dùng ast.literal_eval (an toàn, không chạy code).
    """
    if not raw or not raw.strip():
        return []
    s = re.sub(r",\s*dtype=\w+\)", ")", raw).replace("array(", "(")
    data = ast.literal_eval(s)
    return [clean_text(t) for t in data["text"]]


def split_viquad_contexts(raw: str) -> list[str]:
    """Tách chuỗi contexts của viQuAD thành 4 đoạn theo thứ tự Ngữ cảnh 0..3."""
    parts = _VIQUAD_MARKER.split(clean_text(raw))
    labels, texts = parts[1::2], parts[2::2]
    expected = [str(i) for i in range(VIQUAD_N_CONTEXTS)]
    if labels != expected:
        raise ValueError(f"viQuAD contexts có marker {labels}, cần {expected}")
    return texts


# ---------------------------------------------------------------- dòng thô → RagRecord


def parse_expert(row: dict[str, Any], idx: int) -> RagRecord | None:
    passages = make_passages(split_expert_claims(row.get("revised_claims")))
    if not passages:
        return None  # 3 dòng revised_claims = None
    return RagRecord(
        id=f"expert-{idx:05d}",
        subset="expert",
        question=clean_text(row["question"]),
        answer=clean_text(row["revised_answer"]),
        answerable=True,
        passages=passages,
        gold_passage_ids=[p.id for p in passages],
        metadata={
            k: clean_text(row.get(k))
            for k in ("system", "field", "spec_field", "question_type", "question_type_symbol")
        },
    )


def parse_viquad(row: dict[str, Any], idx: int) -> RagRecord:
    impossible = row["is_impossible"]
    if impossible not in ("True", "False"):
        raise ValueError(f"viQuAD dòng {idx}: is_impossible lạ {impossible!r}")
    answerable = impossible == "False"
    answers = parse_numpy_answers(row.get("answers"))
    passages = make_passages(split_viquad_contexts(row["contexts"]))
    return RagRecord(
        id=f"viQuAD-{idx:05d}",
        subset="viQuAD",
        question=clean_text(row["question"]),
        answer=answers[0] if answerable and answers else "",
        answerable=answerable,
        passages=passages,
        gold_passage_ids=[passages[0].id] if answerable else [],
        metadata={
            "title": clean_text(row.get("title")),
            "uit_id": row.get("uit_id"),
            "source_id": row.get("id"),  # id gốc, không duy nhất
            "answers": answers,
            "plausible_answers": parse_numpy_answers(row.get("plausible_answers")),
        },
    )


def _parse_context_list(row: dict[str, Any], idx: int, subset: str) -> RagRecord:
    passages = make_passages(strip_context_prefix(c) for c in row["context"])
    return RagRecord(
        id=f"{subset}-{idx:05d}",
        subset=subset,  # type: ignore[arg-type]
        question=clean_text(row["question"]),
        answer=clean_text(row["answer"]),
        answerable=True,
        passages=passages,
        gold_passage_ids=[passages[0].id],
        metadata={"gold_noisy": True} if subset == "LegalRAG" else {},
    )


def parse_legal(row: dict[str, Any], idx: int) -> RagRecord:
    return _parse_context_list(row, idx, "LegalRAG")


def parse_bkai(row: dict[str, Any], idx: int) -> RagRecord:
    return _parse_context_list(row, idx, "BKAI_RAG")


PARSERS: dict[str, Callable[[dict[str, Any], int], RagRecord | None]] = {
    "expert": parse_expert,
    "viQuAD": parse_viquad,
    "LegalRAG": parse_legal,
    "BKAI_RAG": parse_bkai,
}


def normalize_subset(subset: str, rows: Iterable[dict[str, Any]]) -> tuple[list[RagRecord], dict[str, int]]:
    parse = PARSERS[subset]
    records: list[RagRecord] = []
    raw = 0
    for i, row in enumerate(rows):
        raw += 1
        rec = parse(row, i)
        if rec is not None:
            records.append(rec)
    return records, {"raw": raw, "kept": len(records), "dropped": raw - len(records)}


# ---------------------------------------------------------------- chia split


def group_key(rec: RagRecord) -> str:
    """Khoá nhóm khi chia split: đoạn đầu tiên (đoạn gold/đoạn chủ đề); expert: chính câu đó."""
    return rec.id if rec.subset == "expert" else rec.passages[0].id


def split_subset(records: list[RagRecord], seed: int) -> dict[str, list[RagRecord]]:
    n_val, n_test = ratio_sizes(len(records), VAL_FRAC, TEST_FRAC)
    return split_by_group(records, group_key, n_val=n_val, n_test=n_test, seed=seed)


# ---------------------------------------------------------------- build / load


def build_vietnamese_rag(
    cfg: Config | None = None,
    subsets: Iterable[str] | None = None,
) -> tuple[dict[str, list[RagRecord]], dict[str, Any]]:
    """Tải 4 bộ con → chuẩn hoá → chia split trong từng bộ con → gộp. Trả về (splits, meta)."""
    cfg = cfg or load_config()
    subsets = list(subsets or RAG_SUBSETS)
    splits: dict[str, list[RagRecord]] = {s: [] for s in SPLITS}
    per_subset: dict[str, Any] = {}
    for subset in subsets:
        ds = load_hf_split(REPO_ID, subset, "train", cfg)
        records, stats = normalize_subset(subset, ds)
        sub_splits = split_subset(records, cfg.seed)
        for s in SPLITS:
            splits[s].extend(sub_splits[s])
        per_subset[subset] = {
            **stats,
            "answerable": sum(r.answerable for r in records),
            "unique_passages": len({p.id for r in records for p in r.passages}),
            "counts": {s: len(sub_splits[s]) for s in SPLITS},
        }
    meta = {
        "repo_id": REPO_ID,
        "revision": REVISIONS[REPO_ID],
        "license": "Apache-2.0",
        "seed": cfg.seed,
        "split_rule": (
            f"trong từng bộ con, val={VAL_FRAC}, test={TEST_FRAC}, theo nhóm "
            "(đoạn đầu tiên; expert: từng câu)"
        ),
        "subsets": per_subset,
        "counts": {s: len(splits[s]) for s in SPLITS},
    }
    return splits, meta


def load_vietnamese_rag(
    split: str = "train",
    subsets: Iterable[str] | None = None,
    cfg: Config | None = None,
) -> list[RagRecord]:
    """Đọc Vietnamese_RAG đã xử lý; lọc theo bộ con nếu truyền subsets."""
    if split not in SPLITS:
        raise ValueError(f"split phải thuộc {SPLITS}, nhận {split!r}")
    records = load_split(NAME, split, RagRecord, cfg)
    if subsets is not None:
        wanted = set(subsets)
        unknown = wanted - set(RAG_SUBSETS)
        if unknown:
            raise ValueError(f"bộ con không tồn tại: {sorted(unknown)}; có {RAG_SUBSETS}")
        records = [r for r in records if r.subset in wanted]
    return records
