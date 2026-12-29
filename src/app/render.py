"""Một lượt chạy → HTML cho giao diện. Không phụ thuộc Streamlit nên test được riêng.

Quy tắc an toàn: MỌI text đến từ người dùng, tài liệu hoặc model đều đi qua esc() trước khi ghép vào HTML, và được
hiện như văn bản thường (không diễn giải Markdown).
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Sequence
from html import escape
from typing import Any

from agents.common import contains_refusal
from app.engine import MODES, DemoRun
from app.events import StepEvent
from app.preflight import Problem
from core.schemas import Passage
from pipeline import PipelineResult

STEP_LABELS = {
    "planner": ("Planner", "tách câu hỏi thành truy vấn con"),
    "retriever": ("Retriever", "tìm đoạn tài liệu liên quan"),
    "writer": ("Writer", "viết bản nháp"),
    "critic": ("Critic", "kiểm tra bản nháp"),
    "editor": ("Editor", "sửa theo lỗi Critic nêu"),
}
SOURCE_LABELS = {
    "viQuAD": "viQuAD (từ UIT-ViQuAD 2.0)",
    "expert": "expert (từ ExpertQA, dịch bằng GPT-4)",
    "LegalRAG": "LegalRAG (từ ZALO Legal QA)",
    "BKAI_RAG": "BKAI_RAG (từ BKNewsCorpus)",
}
ISSUE_LABELS = {
    "unsupported_claim": "Không có trong tài liệu",
    "missing_info": "Bỏ sót thông tin",
    "over_refusal": "Từ chối dù tài liệu có câu trả lời",
    "contradiction": "Mâu thuẫn với tài liệu",
    "irrelevant": "Lạc đề",
    "language": "Lỗi diễn đạt",
    "other": "Lỗi khác",
}
SEVERITY_LABELS = {"high": "nặng", "medium": "vừa", "low": "nhẹ"}
STOP_SHORT = {
    "disabled": "chế độ nhanh, không kiểm tra",
    "accepted": "Critic không thấy lỗi",
    "critic_unparsed": "không đọc được kết quả của Critic",
    "no_change": "Editor không đổi gì",
    "refused": "Editor chuyển sang từ chối",
    "cycle": "bản sửa lặp lại bản cũ",
    "max_rounds": "hết số vòng sửa",
    "unanswerable": "cổng kiểm tra báo tài liệu không có câu trả lời",
    "critic_error": "Critic bị lỗi",
    "editor_error": "Editor bị lỗi",
    "deadline": "quá thời hạn",
    "no_passages": "không tìm được tài liệu",
    "error": "lỗi",
}
CHECK_NOTES = {
    "disabled": "Chế độ nhanh không có bước kiểm tra. Hãy đối chiếu với tài liệu được trích.",
    "accepted": "Critic không thấy lỗi. Điều này không có nghĩa là câu trả lời đúng.",
    "no_change": "Critic có nêu lỗi nhưng Editor giữ nguyên bản cũ.",
    "cycle": "Bản sửa lặp lại một bản cũ nên hệ thống dừng. Critic chưa chấp nhận bản này.",
    "max_rounds": "Đã hết số vòng sửa. Bản cuối chưa được Critic kiểm tra lại.",
}
WARNING_LABELS = {
    "planner_error": "Planner bị lỗi, chỉ tìm tài liệu bằng câu hỏi gốc.",
    "planner_fallback": "Không đọc được kết quả của Planner, chỉ tìm tài liệu bằng câu hỏi gốc.",
    "critic_unparsed": "Không đọc được kết quả của Critic, bản nháp được giữ mà chưa qua kiểm tra.",
    "critic_error": "Critic bị lỗi, câu trả lời chưa được kiểm tra.",
    "editor_error": "Editor bị lỗi, câu trả lời vẫn còn lỗi mà Critic đã nêu.",
    "deadline": "Quá thời hạn cho một câu, các bước còn lại bị bỏ.",
    "no_passages": "Không tìm được đoạn tài liệu nào.",
}

_CITATION = re.compile(r"\[\s*\d+(?:\s*[,;\-–]\s*\d+)*\s*\]")


def esc(text: Any) -> str:
    return escape(str(text if text is not None else ""), quote=True)


def num(x: float, digits: int = 1) -> str:
    """Số thập phân kiểu Việt: 7,8."""
    return f"{x:.{digits}f}".replace(".", ",")


def with_citations(text: str, n_passages: int) -> str:
    """Escape rồi biến từng số k trong [k], [1, 3]... thành link tới đoạn k. Số ngoài 1..n giữ là chữ thường."""
    def link(m: re.Match[str]) -> str:
        k = int(m.group(0))
        return f'<a class="cite" href="#doc-{k}">{k}</a>' if 1 <= k <= n_passages else m.group(0)

    return _CITATION.sub(lambda m: re.sub(r"\d+", link, m.group(0)), esc(text))


def diff_html(old: str, new: str) -> str:
    """So hai bản theo từng từ: phần bị xoá trong <del>, phần thêm trong <ins>. Hai bản khác nhau quá nửa (vd. cả
    bản nháp thành câu từ chối) thì hiện trọn bản cũ rồi bản mới, vì so từng từ khi đó không đọc được."""
    a, b = re.findall(r"\s+|\S+", old), re.findall(r"\s+|\S+", new)
    words = difflib.SequenceMatcher(None, old.split(), new.split(), autojunk=False)
    if words.ratio() < 0.5:
        return f"<del>{esc(old)}</del>\n<ins>{esc(new)}</ins>"
    out: list[str] = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            out.append(esc("".join(a[i1:i2])))
            continue
        if i2 > i1:
            out.append(f"<del>{esc(''.join(a[i1:i2]))}</del>")
        if j2 > j1:
            out.append(f"<ins>{esc(''.join(b[j1:j2]))}</ins>")
    return "".join(out)


# ---------------------------------------------------------------- các bước


def _source(source: str) -> str:
    return source.split("/")[-1]


def _planner(e: StepEvent) -> str:
    subs = (e.output or {}).get("sub_queries", [])
    items = "".join(f"<li>{esc(s['text'])}</li>" for s in subs)
    note = "<p class='muted'>Không đọc được kết quả của model, dùng lại câu hỏi gốc.</p>" if e.meta.get("fallback") else ""
    return f"<ol>{items}</ol>{note}"


def _retriever(e: StepEvent) -> str:
    shown = {i: k for k, i in enumerate(e.meta.get("passage_ids", []), start=1)}
    rows = []
    for h in e.output or []:
        k = shown.get(h["chunk_id"])
        if k is None:
            continue
        origin = "câu hỏi gốc" if h.get("query") in (None, "question") else f"truy vấn con {str(h['query']).lstrip('s')}"
        score = "" if h.get("score") is None else f"điểm {num(h['score'], 2)}"
        rows.append(f'<tr><td><a class="cite" href="#doc-{k}">[{k}]</a></td><td>{esc(_source(h["source"]))}</td>'
                    f"<td>{score}</td><td>từ {esc(origin)}</td></tr>")
    dropped = len(e.meta.get("dropped") or [])
    note = f"<p class='muted'>Bỏ {dropped} đoạn vì vượt giới hạn độ dài.</p>" if dropped else ""
    return f"<table>{''.join(rows)}</table>{note}" if rows else "<p>Không tìm được đoạn nào.</p>"


def _critic(e: StepEvent) -> str:
    issues = (e.output or {}).get("issues", [])
    if e.meta.get("fallback"):
        return "<p>Không đọc được kết quả của Critic, giữ nguyên bản nháp.</p>"
    if not issues:
        return "<p>Không thấy lỗi.</p>"
    items = []
    for i in issues:
        span = f"<blockquote>{esc(i['span'])}</blockquote>" if i.get("span") else ""
        items.append(f"<li><b>{esc(ISSUE_LABELS.get(i['type'], i['type']))}</b> "
                     f"<span class='sev sev-{esc(i['severity'])}'>{esc(SEVERITY_LABELS.get(i['severity'], ''))}</span>"
                     f"<br>{esc(i['description'])}{span}</li>")
    return f"<ul>{''.join(items)}</ul>"


def _editor(e: StepEvent, previous: str, n: int) -> str:
    text = (e.output or {}).get("text", "")
    if text == previous:
        return "<p>Giữ nguyên bản cũ.</p>"
    rule = "<p class='muted'>Critic gắn lỗi cho mọi câu của bản nháp nên chuyển thẳng thành câu từ chối, không gọi " \
           "model.</p>" if e.meta.get("rule") else ""
    return f"{rule}<p class='text diff'>{diff_html(previous, text)}</p>"


def step_cards(events: Sequence[StepEvent], n_passages: int, running: bool) -> str:
    """Các bước theo thứ tự xảy ra. Bước đã bắt đầu mà chưa xong hiện là đang chạy."""
    cards: list[str] = []
    pending: StepEvent | None = None
    previous = ""
    for e in events:
        if e.kind == "start":
            pending = e
            continue
        pending = None
        if e.kind == "failed":
            body, state = "<p>Lần gọi này bị lỗi.</p>", "failed"
        else:
            state = "done"
            if e.step == "planner":
                body = _planner(e)
            elif e.step == "retriever":
                body = _retriever(e)
            elif e.step == "writer":
                previous = (e.output or {}).get("text", "")
                body = f"<p class='text'>{with_citations(previous, n_passages)}</p>"
            elif e.step == "critic":
                body = _critic(e)
            else:
                body = _editor(e, previous, n_passages)
                previous = (e.output or {}).get("text", previous)
        cards.append(_card(e, state, body))
    if pending is not None and running:
        cards.append(_card(pending, "running", ""))
    return f"<div class='ma steps'>{''.join(cards)}</div>"


def _card(e: StepEvent, state: str, body: str) -> str:
    name, desc = STEP_LABELS[e.step]
    extra = f" · vòng {e.round}" if e.step in ("critic", "editor") and e.round else ""
    extra += f" · thử lần {e.attempt}" if e.attempt > 1 else ""
    right = "đang chạy…" if state == "running" else f"{num(e.duration_s)} s" if e.duration_s is not None else ""
    icon = {"done": "✓", "failed": "✕", "running": "●"}[state]
    return (f"<section class='step {state}'><header><span class='icon'>{icon}</span><b>{name}</b>"
            f"<span class='muted'>{desc}{extra}</span><span class='time'>{right}</span></header>{body}</section>")


# ---------------------------------------------------------------- câu trả lời


def answer_kind(res: PipelineResult | None) -> str:
    """error | refused | degraded | answer. Câu từ chối do bước nào đó hỏng vẫn là degraded."""
    if res is None or res.final is None:
        return "error"
    if res.status == "degraded":
        return "degraded"
    return "refused" if res.final.refused else "answer"


def answer_card(res: PipelineResult) -> str:
    """Kết quả cuối (res.final khác None; lỗi thì dùng problem_card)."""
    kind, n = answer_kind(res), len(res.passages)
    text = f"<p class='text answer'>{with_citations(res.final.text, n)}</p>"
    notes: list[str] = []
    if kind == "degraded":
        title = "Có kết quả, nhưng một bước đã gặp lỗi"
        notes += [WARNING_LABELS[w] for w in res.warnings if w in WARNING_LABELS]
    elif kind == "refused":
        title = "Hệ thống từ chối trả lời"
        notes.append("Critic nêu lỗi trong bản nháp, và Editor chuyển bản nháp thành câu từ chối."
                     if res.stop_reason == "refused" else
                     "Writer không tìm thấy câu trả lời trong các đoạn tìm được.")
        notes.append("Từ chối cũng có thể nhầm: hãy xem các đoạn tài liệu bên dưới.")
    else:
        title = "Câu trả lời"
        if contains_refusal(res.final.text):
            notes.append("Câu trả lời này vừa nêu thông tin vừa nói tài liệu không đủ, nên đọc thận trọng.")
        if res.stop_reason in CHECK_NOTES:
            notes.append(CHECK_NOTES[res.stop_reason])
        if not res.final.passage_ids:
            notes.append("Câu trả lời không trích dẫn đoạn nào, nên khó kiểm lại.")
    lis = "".join(f"<li>{esc(x)}</li>" for x in notes)
    return f"<div class='ma'><section class='result {kind}'><h3>{title}</h3>{text}<ul>{lis}</ul></section></div>"


def problem_card(p: Problem) -> str:
    cmds = "".join(f"<pre>{esc(c)}</pre>" for c in p.commands)
    return (f"<div class='ma'><section class='result error'><h3>{esc(p.title)}</h3><p>{esc(p.detail)}</p>{cmds}"
            "</section></div>")


def waiting_card() -> str:
    return "<div class='ma'><section class='result waiting'><h3>Đang chạy…</h3><p>Từng bước hiện ở cột bên trái khi " \
           "nó xong.</p></section></div>"


def passages_html(passages: Sequence[Passage], cited: Sequence[str] = (), truncated: Sequence[str] = ()) -> str:
    """Các đoạn [1]..[n] theo đúng thứ tự agent thấy; đoạn được trích thì mở sẵn.

    id="doc-k" (đích của link trích dẫn) nằm ở phần BÊN TRONG <details>: trình duyệt tự mở <details> khi link trỏ
    tới nội dung bên trong nó.
    """
    cards = []
    for k, p in enumerate(passages, start=1):
        source = _source(p.source)
        score = "" if p.score is None else f" · điểm {num(p.score, 2)}"
        badges = "<span class='badge'>được trích</span>" if p.id in cited else ""
        badges += "<span class='badge gray'>bị cắt bớt</span>" if p.id in truncated else ""
        cards.append(f"<details class='doc'{' open' if p.id in cited else ''}><summary><b>[{k}]</b> <span class='muted'>"
                     f"{esc(SOURCE_LABELS.get(source, source))}{score}</span>{badges}</summary>"
                     f"<p class='text' id='doc-{k}'>{esc(p.text.strip())}</p></details>")
    return f"<div class='ma docs'>{''.join(cards)}</div>"


def stats_html(run: DemoRun) -> str:
    """Dòng tóm tắt: thời gian, số lời gọi LLM, lý do dừng."""
    parts = [f"Chế độ {MODES[run.mode].label.lower()}", f"{num(run.elapsed_s)} s"]
    res = run.result
    if res is not None:
        parts.append(f"{res.llm_calls} lời gọi LLM")
        parts.append(f"{res.prompt_tokens} token vào, {res.output_tokens} token ra")
        if res.stop_reason:
            parts.append(f"dừng vì: {STOP_SHORT[res.stop_reason]} (<code>{esc(res.stop_reason)}</code>)")
    return f"<div class='ma stats'>{' · '.join(parts)}</div>"
