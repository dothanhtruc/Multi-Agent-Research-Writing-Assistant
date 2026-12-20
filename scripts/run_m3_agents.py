"""Chạy từng agent của M3 riêng lẻ trên các ví dụ tay (docs/results/m3_examples.json) với LLM thật.

Mỗi lần gọi agent = một input → một output, ghi một bản ghi log. Không phải pipeline M4: không có
retrieve, không có vòng lặp Critic–Editor, không retry.
    Planner : câu hỏi                                  → Plan
    Writer  : câu hỏi + passages của dữ liệu (đã xáo theo seed, không qua retrieve) → Draft
    Critic  : bản nháp của Writer và các bản nháp thử (probe_drafts)               → Critique
    Editor  : từng cặp (bản nháp, Critique) ở trên                                → Draft

Kết quả:
    outputs/logs/<run_id>.jsonl          log đầy đủ của từng lần gọi (prompt, output thô, meta)
    docs/results/m3_runs.csv             mỗi dòng một lần gọi: input/output rút gọn, latency, token, lỗi parse
    docs/results/m3_summary.md           thống kê theo agent + kiểm tra hành vi kỳ vọng (không phải chấm điểm)

    python scripts/run_m3_agents.py                  # cần Ollama đang chạy
    python scripts/run_m3_agents.py --agents planner writer
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from datetime import datetime
from typing import Any

from agents import Critic, Editor, Planner, Writer, is_refusal
from core import AgentLogger, Draft, Passage, get_llm, load_config, set_seed
from core.config import PROJECT_ROOT
from data import load_vietnamese_rag

EXAMPLES = PROJECT_ROOT / "docs" / "results" / "m3_examples.json"
OUT_CSV = PROJECT_ROOT / "docs" / "results" / "m3_runs.csv"
OUT_MD = PROJECT_ROOT / "docs" / "results" / "m3_summary.md"
AGENTS = ("planner", "writer", "critic", "editor")
FIELDS = ["example", "group", "agent", "draft_kind", "input", "output", "expected", "as_expected",
          "latency_s", "prompt_tokens", "prompt_tokens_est", "output_tokens", "parse_error", "fallback", "notes"]


def short(text: str, n: int = 160) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def load_inputs(doc: dict) -> tuple[dict, dict]:
    records = load_vietnamese_rag(doc["split"])
    by_id = {r.id: r for r in records}
    texts = {p.id: (p.text, r.source) for r in records for p in r.passages}
    return by_id, texts


def row(ex: dict, agent: str, meta: dict, **kw: Any) -> dict:
    llm = meta.get("llm") or {}
    budget = meta.get("budget") or {}
    return {
        "example": ex["id"], "group": ex["group"], "agent": agent,
        "latency_s": llm.get("latency_s"), "prompt_tokens": llm.get("prompt_tokens"),
        "prompt_tokens_est": budget.get("prompt_tokens_est"), "output_tokens": llm.get("output_tokens"),
        "parse_error": meta.get("parse_error"), "fallback": meta.get("fallback"),
        **kw,
    }


def run(args: argparse.Namespace) -> tuple[list[dict], str]:
    cfg = load_config()
    set_seed(cfg.seed)
    doc = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    by_id, texts = load_inputs(doc)
    llm = get_llm(cfg)
    logger = AgentLogger(cfg.paths.logs, run_id=f"m3-{datetime.now():%Y%m%d-%H%M%S}")
    print(f"model {llm.model} | seed {cfg.seed} | log {logger.path}")
    llm.generate("Xin chào", max_tokens=1)  # nạp model trước để latency không tính thời gian nạp
    planner, writer = Planner(llm, logger, cfg), Writer(llm, logger, cfg)
    critic, editor = Critic(llm, logger, cfg), Editor(llm, logger, cfg)
    rows: list[dict] = []

    for ex in doc["examples"]:
        rec = by_id[ex["record_id"]]
        query = rec.to_query()
        passages = [Passage(id=i, text=texts[i][0], source=texts[i][1]) for i in ex["passage_ids"]]
        print(f"\n== {ex['id']} ({ex['group']}) {short(query.text, 100)}")

        if "planner" in args.agents:
            plan = planner.run(query)
            m = planner.last_meta
            subs = " | ".join(f"{sq.id}{'←' + ','.join(sq.depends_on) if sq.depends_on else ''}: {sq.text}"
                              for sq in plan.sub_queries)
            rows.append(row(ex, "planner", m, input=short(query.text), output=short(subs, 300),
                            expected="", as_expected="", notes=f"n_sub_queries={len(plan.sub_queries)}"))
            print(f"  planner: {len(plan.sub_queries)} truy vấn ({m['llm']['latency_s']} s)")

        drafts: list[tuple[str, Draft, str | None]] = []
        if "writer" in args.agents:
            draft = writer.run(query, passages)
            m = writer.last_meta
            refused = is_refusal(draft.text)
            expected = ex["expected_writer"]
            notes = f"cited={m.get('cited')}" if not refused else ""
            if m.get("no_citation"):
                notes += " no_citation"
            rows.append(row(ex, "writer", m, input=short(query.text), output=short(draft.text, 300),
                            expected=expected, as_expected=(refused == (expected == "refuse")), notes=notes.strip()))
            print(f"  writer : {'TỪ CHỐI' if refused else 'trả lời'} (kỳ vọng {expected}) {short(draft.text, 100)}")
            drafts.append(("writer", draft, None))
        for probe in ex["probe_drafts"]:
            drafts.append((probe["kind"], Draft(query_id=query.id, text=probe["text"]), probe["expected_issue"]))

        if "critic" not in args.agents:
            continue
        for kind, draft, expected_issue in drafts:
            critique = critic.run(query, passages, draft)
            m = critic.last_meta
            types = [i.type for i in critique.issues]
            if kind == "writer":
                expected, ok = "", ""
            else:
                expected = expected_issue or "không lỗi"
                ok = (expected_issue in types) if expected_issue else not critique.needs_revision
            rows.append(row(ex, "critic", m, draft_kind=kind, input=short(draft.text),
                            output=short("; ".join(f"{i.type}/{i.severity}: {i.description}" for i in critique.issues)
                                         or "(không lỗi)", 300),
                            expected=expected, as_expected=ok,
                            notes=f"mode={m['mode']} needs_revision={critique.needs_revision}"))
            print(f"  critic [{kind}]: {types or 'không lỗi'} (kỳ vọng {expected or '-'})")

            if "editor" not in args.agents:
                continue
            new = editor.run(query, passages, draft, critique)
            m = editor.last_meta
            if m.get("skipped"):
                notes = "skipped"
            else:
                notes = f"rule={m.get('rule')}" if m.get("rule") else f"cited={m.get('cited')}"
            final_refused = is_refusal(new.text)
            if kind == "writer":
                expected_final = ex["expected_writer"]
            elif kind == "forced_refusal":
                expected_final = "answer"
            else:
                expected_final = "refuse"
            rows.append(row(ex, "editor", m, draft_kind=kind, input=short(draft.text), output=short(new.text, 300),
                            expected=expected_final,
                            as_expected=(final_refused == (expected_final == "refuse")), notes=notes))
            print(f"  editor [{kind}]: {'giữ nguyên' if m.get('skipped') else short(new.text, 90)}")
    return rows, logger.run_id


# ---------------------------------------------------------------- tóm tắt


def _stat(values: list, digits: int = 0) -> str:
    """"trung bình / max" của các giá trị khác None."""
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return "–"
    return f"{statistics.mean(vals):.{digits}f} / {max(vals):.{digits}f}"


def summarize(rows: list[dict], run_id: str) -> str:
    lines = [
        "# M3 — Chạy từng agent trên ví dụ tay",
        "",
        f"Sinh bởi `scripts/run_m3_agents.py` (log `outputs/logs/{run_id}.jsonl`, chi tiết từng lần gọi ở "
        "`m3_runs.csv`). Ví dụ: `m3_examples.json` (9 câu train, seed 42). Model `qwen2.5:3b-instruct-q4_K_M`, "
        "Ollama, RTX 3050 4 GB; latency đo sau một lần gọi làm nóng.",
        "",
        "Cột \"đúng kỳ vọng\" là kiểm tra tự động hành vi (từ chối hay không, có báo đúng loại lỗi không), "
        "**không phải chấm điểm chất lượng** (việc của M6).",
        "",
        "## Độ trễ và token theo agent",
        "",
        "| Agent | Số lần gọi LLM | Latency TB / max (s) | Prompt token TB / max | Ước lượng / thực tế | Output token TB / max | Lỗi parse | Fallback | Đúng kỳ vọng |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for agent in AGENTS:
        rs = [r for r in rows if r["agent"] == agent]
        if not rs:
            continue
        called = [r for r in rs if r["latency_s"] is not None]
        ratio = [r["prompt_tokens_est"] / r["prompt_tokens"] for r in called
                 if r["prompt_tokens"] and r["prompt_tokens_est"]]
        checked = [r for r in rs if r["as_expected"] != ""]
        ok = sum(1 for r in checked if r["as_expected"] is True)
        lines.append(
            f"| {agent} | {len(called)}/{len(rs)} | {_stat([r['latency_s'] for r in called], 1)} | "
            f"{_stat([r['prompt_tokens'] for r in called])} | "
            f"{(f'{min(ratio):.2f}–{max(ratio):.2f}' if ratio else '–')} | "
            f"{_stat([r['output_tokens'] for r in called])} | "
            f"{sum(1 for r in rs if r['parse_error'])} | {sum(1 for r in rs if r['fallback'])} | "
            f"{f'{ok}/{len(checked)}' if checked else '–'} |"
        )
    lines += ["", "## Từng lần gọi", "",
              "| Ví dụ | Nhóm | Agent | Bản nháp | Output (rút gọn) | Kỳ vọng | Đúng | Latency (s) | Token vào/ra |",
              "|---|---|---|---|---|---|---|---:|---|"]
    for r in rows:
        out = short(r["output"], 120).replace("|", "\\|")
        ok = {True: "✓", False: "✗", "": ""}[r["as_expected"]]
        tok = f"{r['prompt_tokens']}/{r['output_tokens']}" if r["prompt_tokens"] else "–"
        lines.append(f"| {r['example']} | {r['group']} | {r['agent']} | {r.get('draft_kind') or ''} | {out} | "
                     f"{r['expected']} | {ok} | {r['latency_s'] if r['latency_s'] is not None else '–'} | {tok} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agents", nargs="+", choices=AGENTS, default=list(AGENTS))
    ap.add_argument("--no-save", action="store_true", help="không ghi docs/results (chỉ log)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if "editor" in args.agents and "critic" not in args.agents:
        ap.error("editor cần critic")

    rows, run_id = run(args)
    if args.no_save:
        return 0
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    OUT_MD.write_text(summarize(rows, run_id), encoding="utf-8")
    print(f"\n→ {OUT_CSV}\n→ {OUT_MD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
