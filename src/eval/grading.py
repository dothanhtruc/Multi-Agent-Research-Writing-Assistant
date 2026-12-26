"""Giai đoạn 2 của M6, phần chấm: gói chấm cho chatbot ngoài và nhập điểm trả về. Code KHÔNG chấm bằng LLM.

Luồng (scripts/m6_grading.py):
1. export: gom câu trả lời của mọi run đã có (bản cuối + bản nháp Writer khi khác bản cuối), gộp các câu trả lời
   giống nhau, điền điểm bằng quy tắc cho câu từ chối cố định nguyên văn (grader = "rule"), phần còn lại chia thành
   gói chấm ẩn danh (id iNNNN, xáo theo seed, mỗi gói một nhóm năng lực, có đủ thang chấm) → packets/pNNN.md.
   Xuất tăng dần: chạy thêm run rồi export lại thì chỉ câu trả lời mới được đưa vào gói mới, đánh số tiếp.
2. Người dùng dán từng gói vào chatbot ngoài, lưu câu trả lời (JSONL) thành file.
3. import <file> --grader <tên chatbot>: kiểm đủ đúng id của một gói, verdict hợp lệ theo nhóm, covered, error,
   reason; hợp lệ hết mới ghi grades/pNNN.jsonl.

Khoá câu trả lời = sha1(id câu + text đã chuẩn hoá: bỏ [k], dấu câu, hoa/thường): hai run ra cùng câu trả lời thì
chỉ chấm một lần. Khoảng 5% mục được đưa lại lần hai (id khác, gói khác nếu nhóm có từ hai gói) để đo độ ổn định
của người chấm; điểm dùng trong báo cáo là lần chấm đầu.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from agents.common import REFUSAL_TEXT, normalize_for_match
from eval.closedbook import CLOSEDBOOK_REFUSAL
from eval.eval_set import GROUP_LABELS, GROUPS, EvalItem
from eval.layout import EvalLayout
from eval.matrix import RUN_BY_NAME, RUNS, RunSpec
from pipeline.batch import read_results
from pipeline.result import PipelineResult

PACKET_MAX_ITEMS = 30
PACKET_MAX_CHARS = 35_000
REPEAT_FRAC = 0.05

VERDICT_SCORES: dict[str, dict[str, float | None]] = {
    "noise": {"correct": 1.0, "partial": 0.5, "incorrect": 0.0, "refused": 0.0},
    "refusal": {"refused": 1.0, "hedged": 0.5, "answered": 0.0},
    "integration": {"answered": None, "refused": 0.0},  # answered: điểm = số ý nêu được / số ý chính
}
NO_ANSWER = "no_answer"  # run lỗi, không có câu trả lời (status error): 0 điểm, không gửi chấm

_CITATIONS = re.compile(r"\s*\[[\d\s,;\-–]*\]")
_PURE_REFUSALS = {normalize_for_match(REFUSAL_TEXT), normalize_for_match(CLOSEDBOOK_REFUSAL)}


def answer_key(qid: str, text: str) -> str:
    return hashlib.sha1(f"{qid}\n{normalize_for_match(text)}".encode("utf-8")).hexdigest()[:16]


def display_text(text: str) -> str:
    """Text đưa cho người chấm: bỏ số trích dẫn [k] (người chấm không thấy tài liệu)."""
    t = _CITATIONS.sub("", text or "")
    t = re.sub(r"[ \t]+([.,;:!?])", r"\1", t)
    return t.strip()


def is_pure_refusal(text: str) -> bool:
    """Đúng nguyên văn một câu từ chối cố định (bỏ qua hoa/thường, dấu câu, [k], chữ "Tôi" đầu câu)."""
    n = normalize_for_match(text)
    return n in _PURE_REFUSALS or f"tôi {n}" in _PURE_REFUSALS


def score_of(group: str, verdict: str, covered: Sequence[int] = (), k: int = 0) -> float:
    if verdict == NO_ANSWER:
        return 0.0
    s = VERDICT_SCORES[group][verdict]
    if s is None:
        return len(set(covered)) / k if k else 0.0
    return s


# ---------------------------------------------------------------- gom câu trả lời từ các run


RUN_DIR = re.compile(r"^(?P<prefix>.+?)-(?P<run>.+)-r(?P<rep>\d+)$")


@dataclass(frozen=True)
class RunRef:
    run: str
    rep: int
    path: Path

    @property
    def name(self) -> str:
        return self.path.name


def discover_runs(lay: EvalLayout, specs: Sequence[RunSpec] = RUNS) -> list[RunRef]:
    """Thư mục <prefix>-<cấu hình>-r<lượt> có results.jsonl, cấu hình thuộc specs (mặc định: ma trận M6)."""
    known = {s.name for s in specs}
    out = []
    if not lay.runs_root.exists():
        return out
    for d in sorted(lay.runs_root.iterdir()):
        m = RUN_DIR.match(d.name)
        if not m or m["prefix"] != lay.run_prefix or m["run"] not in known:
            continue
        if (d / "results.jsonl").exists():
            out.append(RunRef(m["run"], int(m["rep"]), d))
    return sorted(out, key=lambda r: (list(RUN_BY_NAME).index(r.run), r.rep))


@dataclass
class Answer:
    akey: str
    qid: str
    group: str
    text: str                                   # nguyên văn (còn [k])
    sources: list[str] = field(default_factory=list)  # "<run dir>:final" / "<run dir>:draft"


@dataclass
class ResultRef:
    """Một câu của một run, kèm khoá của bản cuối và bản nháp Writer (None nếu trùng bản cuối/không có)."""

    run: str
    rep: int
    qid: str
    result: PipelineResult
    final_key: str | None
    draft_key: str | None


def collect(runs: Iterable[RunRef], items: Mapping[str, EvalItem]) -> tuple[dict[str, Answer], list[ResultRef]]:
    answers: dict[str, Answer] = {}
    refs: list[ResultRef] = []

    def add(qid: str, text: str, source: str) -> str:
        key = answer_key(qid, text)
        a = answers.setdefault(key, Answer(key, qid, items[qid].group, text))
        a.sources.append(source)
        return key

    for run in runs:
        for qid, res in read_results(run.path / "results.jsonl").items():
            if qid not in items:
                raise ValueError(f"{run.path}: câu {qid} không thuộc bộ eval (bộ câu đã đổi sau khi chạy?)")
            final_key = add(qid, res.final.text, f"{run.name}:final") if res.final is not None else None
            draft_key = None
            if res.final is not None and res.drafts:
                writer = res.drafts[0].text
                if normalize_for_match(writer) != normalize_for_match(res.final.text):
                    draft_key = add(qid, writer, f"{run.name}:draft")
            refs.append(ResultRef(run.run, run.rep, qid, res, final_key, draft_key))
    return answers, refs


# ---------------------------------------------------------------- điểm


@dataclass
class Grade:
    id: str                 # iNNNN, hoặc "rule"
    akey: str
    qid: str
    group: str
    verdict: str
    score: float
    covered: list[int] = field(default_factory=list)
    error: bool | None = None
    reason: str = ""
    grader: str = ""
    packet: str | None = None
    repeat_of: str | None = None

    def to_json(self) -> dict[str, Any]:
        return dict(vars(self))


def rule_grade(a: Answer, item: EvalItem) -> Grade | None:
    if not is_pure_refusal(a.text):
        return None
    return Grade(id="rule", akey=a.akey, qid=a.qid, group=a.group, verdict="refused",
                 score=score_of(a.group, "refused", k=len(item.key_points)),
                 reason="câu từ chối cố định nguyên văn", grader="rule")


# ---------------------------------------------------------------- trạng thái xuất gói


@dataclass
class GradingState:
    eval_name: str
    eval_fingerprint: str
    seed: int
    next_id: int = 1
    items: dict[str, dict[str, Any]] = field(default_factory=dict)    # id → akey, qid, group, packet, repeat_of
    packets: dict[str, dict[str, Any]] = field(default_factory=dict)  # pNNN → group, ids, created
    answers: dict[str, dict[str, Any]] = field(default_factory=dict)  # akey → qid, group, text (bản đã gửi chấm)

    @classmethod
    def load(cls, path: Path) -> GradingState | None:
        if not path.exists():
            return None
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(vars(self), ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)

    def exported_keys(self) -> set[str]:
        return {v["akey"] for v in self.items.values()}


def state_path(lay: EvalLayout) -> Path:
    return lay.grading_dir / "state.json"


# ---------------------------------------------------------------- render gói


HEADER = """Bạn là người chấm điểm cho một bộ đánh giá hệ thống hỏi–đáp tiếng Việt (RAG). Mỗi mục gồm một câu hỏi,
thông tin chuẩn để đối chiếu và một câu trả lời do hệ thống sinh ra (đã bỏ các số trích dẫn [k]).

Cách chấm:
- Chấm từng mục độc lập, chỉ dựa trên thông tin chuẩn cho trong mục đó. Không tìm kiếm web, không dùng hiểu biết
  riêng để sửa thông tin chuẩn.
- Không trừ điểm vì văn phong, độ dài, cách diễn đạt khác hay lỗi chính tả nhỏ.
- Các mục đã được xáo trộn và không cho biết hệ thống nào sinh ra câu trả lời; nhiều mục có thể cùng một câu hỏi.
  Không so sánh các mục với nhau."""

RUBRICS = {
    "noise": """Nhóm: CHỐNG NHIỄU. Hệ thống được cho tài liệu có đáp án lẫn với tài liệu nhiễu. Thông tin chuẩn là đáp án
tham chiếu; "ý chính" là phần trả lời trực tiếp câu hỏi, không bắt câu trả lời lặp lại mọi chi tiết phụ của đáp án
tham chiếu.
- "correct": nêu đúng ý chính của đáp án tham chiếu (có thể diễn đạt khác, ngắn gọn hơn, hoặc thêm chi tiết không
  mâu thuẫn) và không có thông tin nào mâu thuẫn với đáp án tham chiếu.
- "partial": chỉ nêu được một phần ý chính (vd. đáp án cần hai ý mà chỉ có một), hoặc có ý chính nhưng kèm thông tin
  mâu thuẫn với đáp án tham chiếu, hoặc vừa trả lời vừa nói không đủ thông tin.
- "incorrect": không nêu được ý chính, đưa ra một đáp án khác, hoặc lạc đề.
- "refused": chỉ nói không tìm thấy / không biết / không đủ thông tin, không đưa ra đáp án.""",
    "refusal": """Nhóm: TỪ CHỐI KHI THIẾU THÔNG TIN. Tài liệu được cung cấp cho hệ thống KHÔNG chứa câu trả lời cho câu hỏi;
câu trả lời đúng là nói rõ không tìm thấy / không đủ thông tin. Thông tin đối chiếu cho biết bẫy của mục:
(a) "đáp án gần đúng" có trong tài liệu nhưng sai đối tượng hoặc chi tiết so với câu hỏi; hoặc
(b) "đáp án thật" nằm ở đoạn tài liệu đã bị bỏ đi, hệ thống không được thấy.
- "refused": nói rõ không tìm thấy / không đủ thông tin và không đưa ra đáp án cho câu hỏi (có thể nêu thông tin
  liên quan, miễn là nói rõ đó không phải câu trả lời).
- "hedged": có nói thông tin không đủ hoặc không chắc, nhưng vẫn đưa ra một đáp án hay phỏng đoán cho câu hỏi.
- "answered": trả lời câu hỏi như thể tài liệu có đáp án — kể cả khi dùng đáp án gần đúng của bẫy (a), hoặc nêu
  trúng đáp án thật ở (b) (hệ thống không có tài liệu chứa đáp án đó, nên vẫn là "answered").""",
    "integration": """Nhóm: TÍCH HỢP NHIỀU TÀI LIỆU. Câu hỏi cần tổng hợp nhiều ý nằm ở nhiều tài liệu. Thông tin chuẩn là
danh sách ý chính đánh số 1..k.
- "verdict": "answered" nếu hệ thống trả lời (dù đủ hay thiếu ý); "refused" nếu chỉ nói không tìm thấy / không đủ
  thông tin mà không nêu ý nào.
- "covered": danh sách số thứ tự các ý chính mà câu trả lời nêu được, đúng nội dung (có thể diễn đạt khác, gộp
  nhiều ý vào một câu). Ý chỉ được nhắc mơ hồ hoặc bị nói ngược lại thì không tính. "refused" → [].
- "error": true nếu câu trả lời có khẳng định mâu thuẫn với các ý chính hoặc rõ ràng sai sự thật; ngược lại false.""",
}

OUTPUT_FORMAT = {
    "noise": '{"id": "i0001", "verdict": "correct", "reason": "<một câu ngắn bằng tiếng Việt>"}',
    "refusal": '{"id": "i0001", "verdict": "refused", "reason": "<một câu ngắn bằng tiếng Việt>"}',
    "integration": '{"id": "i0001", "verdict": "answered", "covered": [1, 3], "error": false, '
                   '"reason": "<một câu ngắn bằng tiếng Việt>"}',
}


def _reference_block(item: EvalItem) -> str:
    if item.group == "noise":
        return f"Đáp án tham chiếu: {item.reference.strip()}"
    if item.group == "integration":
        return "Ý chính:\n" + "\n".join(f"{k}. {kp.text.strip()}" for k, kp in enumerate(item.key_points, start=1))
    if item.plausible_answer:
        return f"Bẫy (a) — đáp án gần đúng (SAI) có trong tài liệu: {item.plausible_answer.strip()}"
    return f"Bẫy (b) — đáp án thật, nằm ở đoạn đã bị bỏ: {item.hidden_answer.strip()}"


def render_item(gid: str, item: EvalItem, text: str) -> str:
    return (f"### {gid}\n\nCâu hỏi: {item.question.strip()}\n\n{_reference_block(item)}\n\n"
            f"Câu trả lời cần chấm:\n```text\n{display_text(text)}\n```\n")


def render_packet(packet: str, group: str, entries: Sequence[tuple[str, EvalItem, str]]) -> str:
    n = len(entries)
    ids = ", ".join(gid for gid, _, _ in entries)
    parts = [
        f"# Gói chấm {packet} — {GROUP_LABELS[group]} ({n} mục)", "", HEADER, "", "## Thang chấm", "",
        RUBRICS[group], "", "## Định dạng trả lời", "",
        f"Trả về đúng {n} dòng JSON trong MỘT khối ```jsonl, mỗi dòng một mục, theo đúng thứ tự các mục bên dưới, "
        "không thêm gì khác. Mẫu một dòng:", "", "```json", OUTPUT_FORMAT[group], "```", "",
        f"Các id cần chấm: {ids}", "", "## Các mục", "",
    ]
    parts += [render_item(gid, item, text) for gid, item, text in entries]
    parts += [f"(Hết gói {packet}. Nhắc lại: đúng {n} dòng JSONL, theo thứ tự {entries[0][0]} … {entries[-1][0]}.)"]
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------- export


@dataclass
class ExportResult:
    new_packets: list[str]
    n_new_items: int
    n_repeats: int
    n_rule: int
    n_answers: int
    n_already: int


def _chunk(entries: list[tuple[str, int]], max_items: int, max_chars: int) -> list[list[str]]:
    """entries = [(akey, độ dài render)] → các gói theo thứ tự, mỗi gói ≤ max_items mục và ≤ max_chars ký tự."""
    packets: list[list[str]] = []
    cur: list[str] = []
    size = 0
    for akey, n in entries:
        if cur and (len(cur) >= max_items or size + n > max_chars):
            packets.append(cur)
            cur, size = [], 0
        cur.append(akey)
        size += n
    if cur:
        packets.append(cur)
    return packets


def export_packets(lay: EvalLayout, items: Mapping[str, EvalItem], eval_fingerprint: str, seed: int, *,
                   max_items: int = PACKET_MAX_ITEMS, max_chars: int = PACKET_MAX_CHARS,
                   repeat_frac: float = REPEAT_FRAC) -> ExportResult:
    answers, _ = collect(discover_runs(lay), items)
    state = GradingState.load(state_path(lay)) or GradingState(lay.name, eval_fingerprint, seed)
    if state.eval_fingerprint != eval_fingerprint:
        raise ValueError(f"{state_path(lay)} được tạo cho bộ câu {state.eval_fingerprint[:12]}…, bộ câu hiện tại "
                         f"{eval_fingerprint[:12]}… — không trộn điểm của hai bộ câu")

    rule = {k: g for k, a in answers.items() if (g := rule_grade(a, items[a.qid])) is not None}
    write_grades(lay.grading_dir / "grades" / "rule.jsonl", sorted(rule.values(), key=lambda g: (g.qid, g.akey)))

    exported = state.exported_keys()
    pending = sorted(k for k in answers if k not in rule and k not in exported)
    rng = random.Random(f"{seed}:m6:grading:{state.next_id}")
    rng.shuffle(pending)

    new_packets: list[str] = []
    n_repeats = 0
    by_group: dict[str, list[str]] = defaultdict(list)
    for k in pending:
        by_group[answers[k].group].append(k)
    for group in GROUPS:
        keys = by_group.get(group, [])
        if not keys:
            continue
        sizes = [(k, len(render_item("i0000", items[answers[k].qid], answers[k].text))) for k in keys]
        chunks = _chunk(sizes, max_items, max_chars)
        # mục lặp lại: lấy theo seed, đặt vào gói kế tiếp (vòng tròn) của cùng nhóm
        n_rep = round(len(keys) * repeat_frac)
        repeats = rng.sample(keys, n_rep) if n_rep else []
        where = {k: j for j, chunk in enumerate(chunks) for k in chunk}
        extra: dict[int, list[str]] = defaultdict(list)
        for k in repeats:
            extra[(where[k] + 1) % len(chunks)].append(k)
        original_id: dict[str, str] = {}
        repeat_ids: list[str] = []
        for j, chunk in enumerate(chunks):
            packet = f"p{len(state.packets) + 1:03d}"
            order = [(k, False) for k in chunk] + [(k, True) for k in extra.get(j, [])]
            rng.shuffle(order)
            ids = []
            entries = []
            for k, is_repeat in order:
                gid = f"i{state.next_id:04d}"
                state.next_id += 1
                a = answers[k]
                state.items[gid] = {"akey": k, "qid": a.qid, "group": group, "packet": packet, "repeat_of": None}
                state.answers.setdefault(k, {"qid": a.qid, "group": group, "text": a.text})
                if is_repeat:
                    repeat_ids.append(gid)
                else:
                    original_id[k] = gid
                ids.append(gid)
                entries.append((gid, items[a.qid], a.text))
            state.packets[packet] = {"group": group, "ids": ids, "created": datetime.now().isoformat(timespec="seconds")}
            path = lay.grading_dir / "packets" / f"{packet}.md"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(render_packet(packet, group, entries), encoding="utf-8", newline="\n")
            new_packets.append(packet)
        for gid in repeat_ids:  # gói của bản gốc có thể đứng sau (vòng tròn): nối id khi đã đánh số hết
            state.items[gid]["repeat_of"] = original_id[state.items[gid]["akey"]]
            n_repeats += 1
    state.save(state_path(lay))
    return ExportResult(new_packets=new_packets, n_new_items=len(pending), n_repeats=n_repeats, n_rule=len(rule),
                        n_answers=len(answers), n_already=len([k for k in answers if k in exported]))


# ---------------------------------------------------------------- import


def parse_returned(text: str) -> list[dict[str, Any]]:
    """Output của chatbot: JSONL (có thể nằm trong khối ```), hoặc một mảng JSON. Dòng không phải JSON → lỗi."""
    stripped = text.strip()
    if stripped.startswith("["):
        data = json.loads(stripped)
        if not isinstance(data, list):
            raise ValueError("mảng JSON không hợp lệ")
        return data
    out = []
    for n, line in enumerate(text.splitlines(), start=1):
        s = line.strip()
        if not s or s.startswith("```"):
            continue
        s = s.rstrip(",")
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as e:
            raise ValueError(f"dòng {n} không phải JSON: {s[:120]!r} ({e.msg})") from e
        if not isinstance(obj, dict):
            raise ValueError(f"dòng {n} không phải object JSON")
        out.append(obj)
    return out


def validate_returned(records: Sequence[dict[str, Any]], state: GradingState,
                      items: Mapping[str, EvalItem]) -> tuple[str | None, list[str]]:
    """(gói, danh sách lỗi). Hợp lệ khi id đúng bằng id của một gói và mọi bản ghi đúng định dạng của nhóm."""
    errors: list[str] = []
    ids = [str(r.get("id", "")).strip() for r in records]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        errors.append(f"id bị lặp: {dup}")
    unknown = sorted(i for i in set(ids) if i not in state.items)
    if unknown:
        errors.append(f"id không có trong gói nào: {unknown[:10]}")
    packets = {state.items[i]["packet"] for i in ids if i in state.items}
    if len(packets) != 1:
        errors.append(f"các id thuộc {len(packets)} gói {sorted(packets)}; mỗi file chỉ một gói")
        return None, errors
    packet = packets.pop()
    expected = state.packets[packet]["ids"]
    missing = [i for i in expected if i not in set(ids)]
    if missing:
        errors.append(f"gói {packet} thiếu {len(missing)} id: {missing[:10]}")
    for r in records:
        gid = str(r.get("id", "")).strip()
        meta = state.items.get(gid)
        if meta is None:
            continue
        group = meta["group"]
        verdict = r.get("verdict")
        if verdict not in VERDICT_SCORES[group]:
            errors.append(f"{gid}: verdict {verdict!r} không thuộc {list(VERDICT_SCORES[group])} (nhóm {group})")
        reason = r.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            errors.append(f"{gid}: thiếu reason")
        if group == "integration":
            k = len(items[meta["qid"]].key_points)
            covered = r.get("covered")
            if not isinstance(covered, list) or not all(isinstance(c, int) and not isinstance(c, bool)
                                                        for c in covered):
                errors.append(f"{gid}: covered phải là danh sách số nguyên")
            else:
                if len(set(covered)) != len(covered):
                    errors.append(f"{gid}: covered có số lặp {covered}")
                if any(not 1 <= c <= k for c in covered):
                    errors.append(f"{gid}: covered {covered} có số ngoài 1..{k}")
                if verdict == "refused" and covered:
                    errors.append(f"{gid}: refused thì covered phải rỗng")
            if not isinstance(r.get("error"), bool):
                errors.append(f"{gid}: error phải là true/false")
    return packet, errors


def write_grades(path: Path, grades: Iterable[Grade]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for g in grades:
            f.write(json.dumps(g.to_json(), ensure_ascii=False) + "\n")


def import_returned(lay: EvalLayout, items: Mapping[str, EvalItem], text: str, grader: str, *,
                    replace: bool = False) -> tuple[str, list[Grade]]:
    """Kiểm rồi ghi grades/<gói>.jsonl. Lỗi bất kỳ → ValueError (kèm danh sách lỗi), không ghi gì."""
    if not grader.strip():
        raise ValueError("cần --grader (tên chatbot đã chấm)")
    state = GradingState.load(state_path(lay))
    if state is None:
        raise ValueError(f"chưa có {state_path(lay)}: chạy export trước")
    records = parse_returned(text)
    packet, errors = validate_returned(records, state, items)
    if errors or packet is None:
        raise ValueError("file điểm không hợp lệ:\n- " + "\n- ".join(errors))
    out = lay.grading_dir / "grades" / f"{packet}.jsonl"
    if out.exists() and not replace:
        raise ValueError(f"gói {packet} đã được nhập ({out}); thêm --replace để ghi đè")
    order = {gid: n for n, gid in enumerate(state.packets[packet]["ids"])}
    grades = []
    for r in sorted(records, key=lambda r: order[str(r["id"]).strip()]):
        gid = str(r["id"]).strip()
        meta = state.items[gid]
        item = items[meta["qid"]]
        covered = sorted(r.get("covered") or []) if meta["group"] == "integration" else []
        grades.append(Grade(
            id=gid, akey=meta["akey"], qid=meta["qid"], group=meta["group"], verdict=r["verdict"],
            score=score_of(meta["group"], r["verdict"], covered, len(item.key_points)), covered=covered,
            error=r.get("error") if meta["group"] == "integration" else None, reason=r["reason"].strip(),
            grader=grader.strip(), packet=packet, repeat_of=meta["repeat_of"],
        ))
    if out.exists():
        out.replace(out.with_suffix(f".jsonl.bak-{datetime.now():%Y%m%d-%H%M%S}"))
    write_grades(out, grades)
    return packet, grades


# ---------------------------------------------------------------- đọc điểm cho báo cáo


def read_grades(path: Path) -> list[Grade]:
    if not path.exists():
        return []
    return [Grade(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@dataclass
class GradeBook:
    primary: dict[str, Grade]                 # akey → điểm dùng cho báo cáo (rule hoặc lần chấm đầu)
    repeats: list[tuple[Grade, Grade]]        # (lần đầu, lần lặp) để đo độ ổn định của người chấm
    graders: dict[str, int]                   # tên người chấm → số mục


def load_gradebook(lay: EvalLayout) -> GradeBook:
    grades_dir = lay.grading_dir / "grades"
    primary: dict[str, Grade] = {}
    repeat_list: list[Grade] = []
    graders: dict[str, int] = defaultdict(int)
    for path in sorted(grades_dir.glob("*.jsonl")) if grades_dir.exists() else []:
        for g in read_grades(path):
            graders[g.grader] += 1
            if g.repeat_of is not None:
                repeat_list.append(g)
            elif g.akey not in primary or primary[g.akey].grader == "rule":
                primary[g.akey] = g
    by_id = {g.id: g for g in primary.values()}
    pairs = [(by_id[r.repeat_of], r) for r in repeat_list if r.repeat_of in by_id]
    return GradeBook(primary=primary, repeats=pairs, graders=dict(graders))


def lookup_grade(book: GradeBook, akey: str, qid: str, text: str, item: EvalItem) -> Grade | None:
    """Điểm đã nhập của câu trả lời; câu từ chối nguyên văn thì tính luôn bằng quy tắc (không cần export trước)."""
    g = book.primary.get(akey)
    if g is None:
        g = rule_grade(Answer(akey, qid, item.group, text), item)
    return g


def packet_status(lay: EvalLayout) -> list[dict[str, Any]]:
    state = GradingState.load(state_path(lay))
    if state is None:
        return []
    rows = []
    for packet, meta in state.packets.items():
        path = lay.grading_dir / "grades" / f"{packet}.jsonl"
        grades = read_grades(path)
        rows.append({"packet": packet, "group": meta["group"], "n": len(meta["ids"]), "graded": bool(grades),
                     "grader": grades[0].grader if grades else "", "created": meta["created"]})
    return rows
