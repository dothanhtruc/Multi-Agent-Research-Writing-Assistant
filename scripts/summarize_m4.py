"""Tóm tắt các lần chạy thử pipeline M4 → docs/results/m4_runs.csv + docs/results/m4_summary.md.

Đọc results.jsonl của từng thư mục chạy (scripts/run_pipeline.py), nối với nhãn của dữ liệu (answerable,
gold_passage_ids: pipeline không thấy nhãn) và nhóm trong docs/results/m4_questions.json. Đo:
- latency end-to-end và theo bước, số lần gọi LLM, token vào/ra mỗi câu;
- status, stop_reason, số vòng Critic–Editor, số bản sửa, bản cuối đã được Critic chấp nhận chưa;
- Editor có giữ lại câu bị Critic gắn unsupported_claim/contradiction không;
- gold có trong ngữ cảnh không (và ở vị trí nào), câu trả lời có trích dẫn không, có trích gold không;
- từ chối hay trả lời so với kỳ vọng (không phải chấm điểm: việc của M6);
- với ngữ cảnh cho sẵn của 9 ví dụ M3: bản nháp Writer và kết luận Critic có trùng docs/results/m3_runs.csv không;
- (--repro A B) hai lần chạy cùng input và config cho ra cùng bản nháp/kết quả không (tính tái lập);
- (--gate OFF ON) cùng câu hỏi, tắt/bật cổng "trả lời được không": từ chối, đúng hướng, cổng chặn đúng/sai.

Phần "Nhận xét" viết tay ở cuối file .md (sau dòng <!-- nhận xét viết tay -->) được giữ khi chạy lại.

    python scripts/summarize_m4.py outputs/runs/m4-retrieved outputs/runs/m4-given \
        --repro outputs/runs/m4-given outputs/runs/m4-given-rerun
    python scripts/summarize_m4.py outputs/runs/m4-gate-off outputs/runs/m4-gate-on --prefix m4_gate \
        --questions docs/results/m4_gate_questions.json --gate outputs/runs/m4-gate-off outputs/runs/m4-gate-on
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from agents.common import normalize_for_match
from core.config import PROJECT_ROOT, load_config
from data import load_vietnamese_rag
from pipeline import PipelineResult, read_results
from pipeline.batch import load_manifest

RESULTS = PROJECT_ROOT / "docs" / "results"
QUESTIONS = RESULTS / "m4_questions.json"
M3_EXAMPLES = RESULTS / "m3_examples.json"
M3_RUNS = RESULTS / "m3_runs.csv"
NOTES_MARKER = "<!-- nhận xét viết tay -->"
STEPS = ("planner", "retriever", "context", "writer", "answerability", "critic", "editor")
FIELDS = [
    "run", "context", "id", "split", "subset", "group", "answerable", "expected", "status", "stop_reason",
    "refused", "behavior_ok", "answerability", "num_rounds", "n_edits", "final_checked", "edits_keep_flagged",
    "n_sub_queries",
    "n_queries", "n_passages", "gold_in_context", "gold_rank", "n_cited", "cited_gold", "latency_s",
    *[f"{s}_s" for s in STEPS], "llm_calls", "prompt_tokens", "output_tokens", "warnings", "answer",
]


def short(text: str, n: int = 160) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def edits_keep_flagged(res: PipelineResult) -> int:
    """Số lần Editor tạo bản mới mà vẫn giữ câu bị Critic gắn unsupported_claim/contradiction."""
    n = 0
    for r, critique in enumerate(res.critiques, start=1):
        if not critique.needs_revision or len(res.drafts) <= r:
            continue
        new = normalize_for_match(res.drafts[r].text)
        spans = [i.span for i in critique.issues if i.type in ("unsupported_claim", "contradiction") and i.span]
        if any(normalize_for_match(s) and normalize_for_match(s) in new for s in spans):
            n += 1
    return n


def labels(cfg, questions: Path = QUESTIONS) -> tuple[dict, dict, dict]:
    records = {r.id: r for split in ("train", "val") for r in load_vietnamese_rag(split, cfg=cfg)}
    groups = {q["id"]: q["group"] for q in json.loads(questions.read_text(encoding="utf-8"))["questions"]}
    m3 = {ex["record_id"]: ex for ex in json.loads(M3_EXAMPLES.read_text(encoding="utf-8"))["examples"]}
    return records, groups, m3


def row(run: str, res: PipelineResult, records: dict, groups: dict, m3: dict) -> dict[str, Any]:
    rec = records.get(res.query.id)
    ctx = res.context.source if res.context else None
    ex = m3.get(res.query.id)
    if ctx == "given" and ex is not None:  # ngữ cảnh của M3: gold và kỳ vọng theo ví dụ tay
        gold, expected = set(ex["gold_passage_ids"]), ex["expected_writer"]
    elif rec is not None:
        gold = set(rec.gold_passage_ids)
        expected = None
    else:
        gold, expected = set(), None
    pids = [str(p.metadata.get("passage_id", p.id)) for p in res.passages]
    ranks = [k for k, pid in enumerate(pids, start=1) if pid in gold]
    gold_in = bool(ranks) if gold else None
    if expected is None and rec is not None:
        expected = "refuse" if not rec.answerable else ("answer" if gold_in else "?")
    final = res.final
    cited = [str(next((p.metadata.get("passage_id", p.id) for p in res.passages if p.id == c), c))
             for c in (final.passage_ids if final else [])]
    step_s = defaultdict(float)
    for s in res.steps:
        step_s[s.step] += s.latency_s
    return {
        "run": run, "context": ctx, "id": res.query.id,
        "split": res.query.metadata.get("split"), "subset": rec.subset if rec else None,
        "group": groups.get(res.query.id, f"m3:{ex['id']}" if ex else ""),
        "answerable": rec.answerable if rec else None, "expected": expected,
        "status": res.status, "stop_reason": res.stop_reason,
        "refused": final.refused if final else None,
        "behavior_ok": (final.refused == (expected == "refuse")) if final and expected in ("answer", "refuse") else "",
        "answerability": res.answerability.decision if res.answerability else "",
        "num_rounds": final.num_rounds if final else None, "n_edits": res.n_edits,
        "final_checked": res.final_checked, "edits_keep_flagged": edits_keep_flagged(res),
        "n_sub_queries": len(res.plan.sub_queries) if res.plan else None,
        "n_queries": len(res.context.queries) if res.context else None,
        "n_passages": len(res.passages), "gold_in_context": gold_in, "gold_rank": ranks[0] if ranks else None,
        "n_cited": len(final.passage_ids) if final else 0,
        "cited_gold": (bool(set(cited) & gold) if final and not final.refused and cited and gold else ""),
        "latency_s": res.latency_s, **{f"{s}_s": round(step_s[s], 2) if s in step_s else None for s in STEPS},
        "llm_calls": res.llm_calls, "prompt_tokens": res.prompt_tokens, "output_tokens": res.output_tokens,
        "warnings": " ".join(res.warnings), "answer": short(final.text, 200) if final else res.error,
    }


# ---------------------------------------------------------------- bảng markdown


def stat(values: list, digits: int = 1) -> str:
    vals = [float(v) for v in values if v not in (None, "")]
    if not vals:
        return "–"
    return f"{statistics.mean(vals):.{digits}f} / {statistics.median(vals):.{digits}f} / {max(vals):.{digits}f}"


def frac(rows: list[dict], key: str, value: Any = True) -> str:
    known = [r for r in rows if r[key] not in (None, "")]
    if not known:
        return "–"
    return f"{sum(1 for r in known if r[key] == value)}/{len(known)}"


def counts(rows: list[dict], key: str) -> str:
    return ", ".join(f"{k} {v}" for k, v in Counter(str(r[key]) for r in rows).most_common())


def group_of(r: dict) -> str:
    g = r["group"] or ""
    if g.startswith("m3:"):
        return "M3 " + {"noise": "chống nhiễu", "refuse": "từ chối", "integrate": "tích hợp"}[g[3:].split("-")[0]]
    return "val " + g


def m3_regression(run_rows: list[dict], results: dict[str, PipelineResult], m3: dict) -> list[str]:
    """So bản nháp Writer và kết luận Critic (trên bản nháp Writer) với lần chạy riêng từng agent ở M3."""
    if not M3_RUNS.exists():
        return []
    m3_rows = list(csv.DictReader(open(M3_RUNS, encoding="utf-8")))
    writer = {r["example"]: r["output"] for r in m3_rows if r["agent"] == "writer"}
    critic = {r["example"]: r["output"] for r in m3_rows if r["agent"] == "critic" and r["draft_kind"] == "writer"}
    lines, same_w, same_c, n = [], 0, 0, 0
    for r in run_rows:
        ex = m3.get(r["id"])
        res = results[r["id"]]
        if ex is None or not res.drafts:
            continue
        n += 1
        w_ok = short(res.drafts[0].text, 300) == writer.get(ex["id"])
        types_m3 = re.findall(r"(\w+)/(?:high|medium|low):", critic.get(ex["id"], ""))
        types_now = [i.type for i in res.critiques[0].issues] if res.critiques else None
        c_ok = types_now is not None and types_now == types_m3
        same_w += w_ok
        same_c += c_ok
        lines.append(f"| {ex['id']} | {'✓' if w_ok else '✗'} | {'✓' if c_ok else '✗'} "
                     f"| {', '.join(types_m3) or 'không lỗi'} | "
                     f"{', '.join(types_now) if types_now else ('không lỗi' if types_now == [] else '–')} |")
    head = [f"Bản nháp Writer giống hệt M3: **{same_w}/{n}**; loại lỗi Critic tìm thấy trên bản nháp đó giống M3: "
            f"**{same_c}/{n}**.", "", "| Ví dụ | Writer giống M3 | Critic giống M3 | Critic ở M3 | Critic ở M4 |",
            "|---|---|---|---|---|"]
    return head + lines


def repro_section(a_dir: Path, b_dir: Path) -> list[str]:
    """So hai lần chạy cùng input + config: bản nháp, loại lỗi Critic, bản cuối, stop_reason."""
    a, b = read_results(a_dir / "results.jsonl"), read_results(b_dir / "results.jsonl")
    ids = [i for i in a if i in b]
    ma, mb = load_manifest(a_dir) or {}, load_manifest(b_dir) or {}
    rows, same_all = [], 0
    for i in ids:
        ra, rb = a[i], b[i]
        drafts = [d.text for d in ra.drafts] == [d.text for d in rb.drafts]
        crit = [[x.type for x in c.issues] for c in ra.critiques] == [[x.type for x in c.issues] for c in rb.critiques]
        final = (ra.final.text if ra.final else None) == (rb.final.text if rb.final else None)
        same_all += drafts and crit and final
        if not (drafts and crit and final):
            first = next((k for k, (x, y) in enumerate(zip(ra.drafts, rb.drafts)) if x.text != y.text), None)
            where = "Writer" if first == 0 else (f"Editor vòng {first}" if first else "Critic")
            rows.append(f"| {i} | {where} | {ra.stop_reason} → {rb.stop_reason} | "
                        f"{'từ chối' if ra.final and ra.final.refused else 'trả lời'} → "
                        f"{'từ chối' if rb.final and rb.final.refused else 'trả lời'} |")
    out = [f"## Tái lập: `{a_dir.name}` so với `{b_dir.name}`", "",
           f"Cùng input, config `{ma.get('config_sha1')}` / `{mb.get('config_sha1')}`, seed {ma.get('seed')}. "
           f"Giống hệt (mọi bản nháp, loại lỗi Critic, bản cuối): **{same_all}/{len(ids)}** câu.", ""]
    if rows:
        out += ["| Câu | Lệch đầu tiên ở | stop_reason | Kết quả |", "|---|---|---|---|", *rows, ""]
    return out


def gate_section(off: str, on: str, run_rows: dict[str, list[dict]], run_results: dict[str, dict]) -> list[str]:
    """So cùng bộ câu hỏi khi tắt (off) và bật (on) cổng "trả lời được không"."""
    a = {r["id"]: r for r in run_rows[off]}
    b = {r["id"]: r for r in run_rows[on]}
    res_a, res_b = run_results[off]["results"], run_results[on]["results"]
    ids = [i for i in a if i in b]
    mean = lambda rows, k: statistics.mean(float(r[k]) for r in rows) if rows else 0.0  # noqa: E731
    out = [f"## Cổng \"trả lời được không\": `{off}` (tắt) so với `{on}` (bật)", "",
           f"{len(ids)} câu chung. Latency TB {mean([a[i] for i in ids], 'latency_s'):.1f} → "
           f"{mean([b[i] for i in ids], 'latency_s'):.1f} s/câu; lời gọi LLM TB "
           f"{mean([a[i] for i in ids], 'llm_calls'):.2f} → {mean([b[i] for i in ids], 'llm_calls'):.2f}.", "",
           "| Kỳ vọng | n | Từ chối (tắt → bật) | Đúng hướng (tắt → bật) | Cổng chạy | Cổng chặn |",
           "|---|---:|---:|---:|---:|---:|"]
    for exp, label in (("refuse", "từ chối (không trả lời được)"), ("answer", "trả lời (gold có trong ngữ cảnh)"),
                       ("?", "không tính (gold không được truy xuất)")):
        sel = [i for i in ids if a[i]["expected"] == exp]
        if not sel:
            continue
        ra, rb = [a[i] for i in sel], [b[i] for i in sel]
        ran = [i for i in sel if b[i]["answerability"]]
        out.append(f"| {label} | {len(sel)} | {frac(ra, 'refused')} → {frac(rb, 'refused')} | "
                   f"{frac(ra, 'behavior_ok')} → {frac(rb, 'behavior_ok')} | {len(ran)} | "
                   f"{sum(1 for i in ran if b[i]['answerability'] == 'refuse')} |")
    out += ["", "Theo nhóm:", "", "| Nhóm | n | Đúng hướng (tắt → bật) | Cổng chạy | Cổng chặn | Cổng không đọc được |",
            "|---|---:|---:|---:|---:|---:|"]
    by_group: dict[str, list[str]] = defaultdict(list)
    for i in ids:
        by_group[group_of(a[i])].append(i)
    for g, sel in by_group.items():
        ran = [i for i in sel if b[i]["answerability"]]
        out.append(f"| {g} | {len(sel)} | {frac([a[i] for i in sel], 'behavior_ok')} → "
                   f"{frac([b[i] for i in sel], 'behavior_ok')} | {len(ran)} | "
                   f"{sum(1 for i in ran if b[i]['answerability'] == 'refuse')} | "
                   f"{sum(1 for i in ran if b[i]['answerability'] == 'unknown')} |")
    gates = [res_b[i].answerability for i in ids if res_b[i].answerability]
    unverified = sum(1 for g in gates if g.answer_found and g.evidence_passage is None)
    out += ["", f"Cổng chạy {len(gates)} lần (chỉ khi bản nháp Writer là câu trả lời); model nói có câu trả lời nhưng "
            f"đoạn trích không khớp nguyên văn (vẫn cho qua): {unverified}.", ""]
    flips, same, n_same = [], 0, 0
    for i in ids:
        x, y = res_a[i], res_b[i]
        gate = y.answerability.decision if y.answerability else "–"
        if gate != "refuse":  # cổng không can thiệp → phần còn lại phải giống hệt (tái lập)
            n_same += 1
            same += ([d.text for d in x.drafts] == [d.text for d in y.drafts]
                     and [[t.type for t in c.issues] for c in x.critiques] == [[t.type for t in c.issues] for c in y.critiques]
                     and (x.final.text if x.final else None) == (y.final.text if y.final else None))
        if a[i]["refused"] != b[i]["refused"]:
            cause = "cổng chặn" if gate == "refuse" else "lệch không do cổng"
            ok = lambda r: {True: " ✓", False: " ✗"}.get(r["behavior_ok"], "")  # noqa: E731
            flips.append(f"| {i} | {group_of(a[i])} | {a[i]['expected']} | "
                         f"{'từ chối' if a[i]['refused'] else 'trả lời'}{ok(a[i])} → "
                         f"{'từ chối' if b[i]['refused'] else 'trả lời'}{ok(b[i])} | {cause} | "
                         f"{short(x.drafts[0].text if x.drafts else '', 90).replace('|', chr(92) + '|')} |")
    out += [f"Câu cổng không chặn: giống hệt nhau giữa hai lần chạy (bản nháp, loại lỗi Critic, bản cuối) "
            f"**{same}/{n_same}** (tái lập ở temperature 0).", ""]
    if flips:
        out += ["Câu đổi kết quả:", "", "| Câu | Nhóm | Kỳ vọng | Tắt → bật | Nguyên nhân | Bản nháp Writer (rút gọn) |",
                "|---|---|---|---|---|---|", *flips, ""]
    return out


def summarize(run_rows: dict[str, list[dict]], run_results: dict[str, dict], m3: dict, title: str,
              questions: Path, out_csv: Path) -> str:
    desc = json.loads(questions.read_text(encoding="utf-8")).get("description", "")
    out = [f"# {title}", "",
           f"Sinh bởi `scripts/summarize_m4.py` từ `outputs/runs/<run>/results.jsonl` (chi tiết từng câu: "
           f"`{out_csv.name}`). Câu hỏi: `{questions.name}` ({desc.rstrip('.')}; seed 42). "
           "Model `qwen2.5:3b-instruct-q4_K_M` qua Ollama, RTX 3050 4 GB; retriever GreenNode dense trên CPU.", "",
           "\"Đúng hướng\" chỉ là kiểm tra tự động trả lời/từ chối so với kỳ vọng, **không phải chấm điểm** (M6). "
           "Kỳ vọng với retriever thật: câu không trả lời được → từ chối; câu trả lời được và gold có trong ngữ "
           "cảnh → trả lời; gold không được truy xuất → không tính.", ""]
    for run, rows in run_rows.items():
        manifest = run_results[run]["manifest"] or {}
        sessions = manifest.get("sessions", [])
        ctx = rows[0]["context"] if rows else "?"
        out += [f"## Run `{run}` (ngữ cảnh: {ctx})", "",
                f"{len(rows)} câu, config `{manifest.get('config_sha1')}`, {len(sessions)} phiên chạy "
                f"(run_id: {', '.join(s.get('run_id') or '?' for s in sessions)}).", ""]
        out += ["| Chỉ số | Giá trị |", "|---|---|",
                f"| status | {counts(rows, 'status')} |",
                f"| stop_reason | {counts(rows, 'stop_reason')} |",
                f"| Latency end-to-end TB / trung vị / max (s) | {stat([r['latency_s'] for r in rows])} |",
                f"| Lần gọi LLM mỗi câu TB / trung vị / max | {stat([r['llm_calls'] for r in rows])} |",
                f"| Prompt token mỗi câu TB / trung vị / max | {stat([r['prompt_tokens'] for r in rows], 0)} |",
                f"| Output token mỗi câu TB / trung vị / max | {stat([r['output_tokens'] for r in rows], 0)} |",
                f"| Số vòng Critic (num_rounds) | {counts(rows, 'num_rounds')} |",
                f"| Số bản sửa của Editor | {counts(rows, 'n_edits')} |",
                f"| Bản cuối được Critic chấp nhận | {frac(rows, 'final_checked')} |",
                f"| Lần sửa vẫn giữ câu bị gắn lỗi (tổng) | {sum(r['edits_keep_flagged'] for r in rows)} "
                f"trên {sum(r['n_edits'] for r in rows)} bản sửa |",
                f"| Từ chối | {frac(rows, 'refused')} |",
                f"| Đúng hướng (trả lời/từ chối) | {frac(rows, 'behavior_ok')} |",
                f"| Gold có trong ngữ cảnh (câu có gold) | {frac(rows, 'gold_in_context')} |",
                f"| Câu trả lời (không từ chối) có trích dẫn | "
                f"{sum(1 for r in rows if r['refused'] is False and r['n_cited'] > 0)}/"
                f"{sum(1 for r in rows if r['refused'] is False)} |",
                f"| Trích dẫn có gold (trả lời, có trích dẫn, có gold) | {frac(rows, 'cited_gold')} |",
                f"| Planner tách > 1 truy vấn | "
                f"{sum(1 for r in rows if (r['n_sub_queries'] or 0) > 1)}/{sum(1 for r in rows if r['n_sub_queries'])} |",
                f"| Cảnh báo | {', '.join(f'{k} {v}' for k, v in Counter(w for r in rows for w in r['warnings'].split()).most_common()) or '–'} |",
                ""]
        out += ["Latency theo bước, tính trên các câu có chạy bước đó (TB / trung vị / max, giây; Critic/Editor cộng "
                "mọi vòng của một câu):", "", "| Bước | Số câu | Latency |", "|---|---:|---:|"]
        for s in STEPS:
            vals = [r[f"{s}_s"] for r in rows if r[f"{s}_s"] is not None]
            if vals:
                out.append(f"| {s} | {len(vals)} | {stat(vals, 2)} |")
        out += ["", "Theo nhóm:", "",
                "| Nhóm | n | Từ chối | Đúng hướng | Gold trong ngữ cảnh | Trích gold | Vòng TB | Latency TB (s) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        by_group: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_group[group_of(r)].append(r)
        for g, rs in by_group.items():
            out.append(f"| {g} | {len(rs)} | {frac(rs, 'refused')} | {frac(rs, 'behavior_ok')} | "
                       f"{frac(rs, 'gold_in_context')} | {frac(rs, 'cited_gold')} | "
                       f"{statistics.mean(r['num_rounds'] or 0 for r in rs):.1f} | "
                       f"{statistics.mean(r['latency_s'] for r in rs):.1f} |")
        if ctx == "given":
            out += ["", "### So với lần chạy riêng từng agent ở M3 (cùng prompt, cùng passages, cùng seed)", ""]
            out += m3_regression(rows, run_results[run]["results"], m3)
        out += ["", "Từng câu:", "",
                "| Câu | Nhóm | Kỳ vọng | Kết quả | stop_reason | Vòng / sửa | Gold @ | Trích | Latency (s) | Câu trả lời (rút gọn) |",
                "|---|---|---|---|---|---|---|---|---:|---|"]
        for r in rows:
            res_ = "từ chối" if r["refused"] else ("trả lời" if r["refused"] is False else r["status"])
            ok = {True: " ✓", False: " ✗"}.get(r["behavior_ok"], "")
            answer = short(r["answer"] or "", 110).replace("|", "\\|")
            out.append(f"| {r['id']} | {group_of(r)} | {r['expected']} | {res_}{ok} | {r['stop_reason']} | "
                       f"{r['num_rounds']} / {r['n_edits']} | {r['gold_rank'] or '–'} | {r['n_cited']} | "
                       f"{r['latency_s']:.1f} | {answer} |")
        out.append("")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="thư mục kết quả của scripts/run_pipeline.py")
    ap.add_argument("--repro", nargs=2, type=Path, metavar=("RUN_A", "RUN_B"),
                    help="so hai lần chạy cùng input và config (tính tái lập)")
    ap.add_argument("--gate", nargs=2, type=Path, metavar=("RUN_OFF", "RUN_ON"),
                    help="so cùng bộ câu khi tắt/bật cổng 'trả lời được không' (hai thư mục phải có trong runs)")
    ap.add_argument("--questions", type=Path, default=QUESTIONS, help="file câu hỏi + nhóm (select_m4_questions.py)")
    ap.add_argument("--prefix", default="m4", help="tên file ra: docs/results/<prefix>_runs.csv, <prefix>_summary.md")
    ap.add_argument("--title", default="M4 — Chạy thử pipeline end-to-end")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    out_csv, out_md = RESULTS / f"{args.prefix}_runs.csv", RESULTS / f"{args.prefix}_summary.md"
    cfg = load_config()
    records, groups, m3 = labels(cfg, args.questions)
    all_rows, run_rows, run_results = [], {}, {}
    for d in args.runs:
        results = read_results(d / "results.jsonl")
        rows = [row(d.name, res, records, groups, m3) for res in results.values()]
        run_rows[d.name] = rows
        run_results[d.name] = {"results": results, "manifest": load_manifest(d)}
        all_rows += rows
        print(f"{d.name}: {len(rows)} câu")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(all_rows)
    notes = ""
    if out_md.exists():
        old = out_md.read_text(encoding="utf-8")
        if NOTES_MARKER in old:
            notes = old[old.index(NOTES_MARKER):]
    md = summarize(run_rows, run_results, m3, args.title, args.questions, out_csv)
    if args.gate:
        md += "\n".join(gate_section(args.gate[0].name, args.gate[1].name, run_rows, run_results)) + "\n"
    if args.repro:
        md += "\n".join(repro_section(*args.repro)) + "\n"
    out_md.write_text(md + (("\n" + notes) if notes else ""), encoding="utf-8")
    print(f"→ {out_csv}\n→ {out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
