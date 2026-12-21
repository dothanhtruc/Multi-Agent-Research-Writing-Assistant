"""Chạy pipeline M4 (Planner → Retriever → Writer → Critic → Editor): một câu hoặc batch.

Một câu (in trace ra màn hình, log ở outputs/logs/<run_id>.jsonl):
    python scripts/run_pipeline.py --question "Sông Hồng chảy qua những tỉnh nào?"
    python scripts/run_pipeline.py --split val --id viQuAD-00123

Batch (kết quả ở outputs/runs/<tên>/: results.jsonl, results.csv, manifest.json):
    python scripts/run_pipeline.py --input questions.jsonl
    python scripts/run_pipeline.py --split val --subsets viQuAD BKAI_RAG --sample 20
    python scripts/run_pipeline.py --examples m3 --context given      # 9 câu của M3, passages của dữ liệu
    python scripts/run_pipeline.py --examples m3 --context retrieved  # 9 câu của M3, retriever thật

Chạy tiếp sau khi bị ngắt: chạy lại đúng lệnh cũ. Tên thư mục mặc định = <nguồn input>-<sha1 config>, nên cùng
lệnh + cùng config → cùng thư mục (bỏ qua câu đã xong), còn đổi config (--set) → thư mục mới.

Ablation không sửa code (docs/design-decisions.md mục 8):
    --set pipeline.use_planner=false   --set pipeline.max_rounds=0   --set retriever.method=hybrid

Chỉ cho split train/val: test của Vietnamese_RAG để dành cho M6.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from core import AgentLogger, Passage, Query, load_config, set_seed
from core.config import PROJECT_ROOT, Config
from core.llm import LLMError
from pipeline import ConfigMismatch, Pipeline, PipelineInput, PipelineResult, read_inputs, run_batch
from pipeline.result import config_fingerprint

M3_EXAMPLES = PROJECT_ROOT / "docs" / "results" / "m3_examples.json"
SPLITS = ("train", "val")  # không cho test


def parse_overrides(items: list[str] | None) -> dict[str, Any]:
    """["pipeline.max_rounds=0", "retriever.top_k=8"] → {"pipeline": {"max_rounds": 0}, ...} (giá trị đọc bằng YAML)."""
    out: dict[str, Any] = {}
    for item in items or []:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--set cần dạng khoá.con=giá_trị, nhận {item!r}")
        node = out
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return out


# ---------------------------------------------------------------- input


def _records(split: str, cfg: Config):
    from data import load_vietnamese_rag

    return load_vietnamese_rag(split, cfg=cfg)


def _query(rec, **meta: Any) -> Query:
    q = rec.to_query()  # không mang đáp án/gold: agent không thấy nhãn
    q.metadata.update(meta)
    return q


def m3_inputs(context: str, cfg: Config) -> list[PipelineInput]:
    """9 ví dụ tay của M3 (train). context = "given": đúng passages (đã xáo) M3 dùng; "retrieved": truy xuất."""
    doc = json.loads(M3_EXAMPLES.read_text(encoding="utf-8"))
    all_records = _records(doc["split"], cfg)
    records = {r.id: r for r in all_records}
    # tra text trong cả split (như scripts/run_m3_agents.py): integrate-noise lấy claim nhiễu của câu khác
    texts = {p.id: (p.text, r.source) for r in all_records for p in r.passages}
    items = []
    for ex in doc["examples"]:
        rec = records[ex["record_id"]]
        query = _query(rec, split=doc["split"], example=ex["id"], group=ex["group"])
        passages = None
        if context == "given":
            passages = [Passage(id=i, text=texts[i][0], source=texts[i][1]) for i in ex["passage_ids"]]
        items.append(PipelineInput(query=query, passages=passages))
    return items


def build_inputs(args: argparse.Namespace, cfg: Config) -> tuple[list[PipelineInput], dict[str, Any], str]:
    """(input, mô tả nguồn cho manifest, tên nguồn cho thư mục kết quả)."""
    if args.question:
        q = Query(id=args.qid or f"cli-{uuid.uuid4().hex[:8]}", text=args.question.strip())
        return [PipelineInput(query=q)], {"kind": "question"}, q.id
    if args.input:
        path = Path(args.input)
        return read_inputs(path), {"kind": "input", "path": str(path)}, f"input-{path.stem}"
    if args.examples:
        return m3_inputs(args.context, cfg), {"kind": "examples", "examples": "m3", "context": args.context}, \
            f"m3-{args.context}"
    records = _records(args.split, cfg)
    if args.subsets:
        records = [r for r in records if r.subset in set(args.subsets)]
    if args.ids:
        by_id = {r.id: r for r in records}
        missing = [i for i in args.ids if i not in by_id]
        if missing:
            raise SystemExit(f"không có trong split {args.split}: {missing}")
        records = [by_id[i] for i in args.ids]
    elif args.sample:
        records = random.Random(cfg.seed).sample(records, min(args.sample, len(records)))
    if args.limit:
        records = records[: args.limit]
    items = [PipelineInput(query=_query(r, split=args.split)) for r in records]
    source = {"kind": "split", "split": args.split, "subsets": args.subsets, "ids": args.ids,
              "sample": args.sample, "limit": args.limit, "seed": cfg.seed}
    name = "-".join([args.split, *(args.subsets or []),
                     *([f"ids{len(args.ids)}"] if args.ids else []),
                     *([f"sample{args.sample}"] if args.sample and not args.ids else []),
                     *([f"limit{args.limit}"] if args.limit else [])])
    return items, source, name


# ---------------------------------------------------------------- in kết quả


def short(text: str, n: int = 140) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def print_trace(res: PipelineResult) -> None:
    print(f"\n== {res.query.id}: {res.query.text}")
    if res.plan is not None:
        subs = " | ".join(f"{sq.id}{'←' + ','.join(sq.depends_on) if sq.depends_on else ''}: {sq.text}"
                          for sq in res.plan.sub_queries)
        print(f"planner : {short(subs, 300)}")
    if res.context is not None:
        ctx = res.context
        label = f"{len(res.passages)} passage cho sẵn" if ctx.source == "given" else \
            f"{len(res.passages)} chunk từ {len(ctx.queries)} truy vấn (k={ctx.k}, {ctx.latency_s * 1000:.0f} ms)"
        print(f"context : {label}" + (f", cắt {ctx.truncated}" if ctx.truncated else "")
              + (f", bỏ {ctx.dropped}" if ctx.dropped else ""))
        for k, (p, h) in enumerate(zip(res.passages, ctx.hits), start=1):
            score = f"{h['score']:.3f}" if isinstance(h.get("score"), float) else "-"
            print(f"  [{k}] {p.id} ({p.source.split('/')[-1]}, {score}, {h.get('query') or '-'}) {short(p.text, 90)}")
    # Critique.round là vòng của BẢN NHÁP được chấm (bản Writer = 0), còn StepRecord.round là vòng Critic (1..);
    # mỗi lần Critic chạy thành công thêm đúng một critique → vòng r ứng với critiques[r - 1].
    crit = dict(enumerate(res.critiques, start=1))
    for s in res.steps:
        if s.step in ("planner", "retriever", "context"):
            continue
        head = f"{s.step:<7} r{s.round if s.round is not None else '-'}" + (f" thử {s.attempt}" if s.attempt > 1 else "")
        if not s.ok:
            print(f"{head}: LỖI {s.error}")
            continue
        lat = s.info.get("latency_s")
        lat = f" ({lat:.1f} s)" if isinstance(lat, (int, float)) else ""
        if s.step == "answerability":
            gate = res.answerability
            verdict = {"refuse": "KHÔNG có câu trả lời → từ chối", "answer": "có câu trả lời → kiểm tra tiếp",
                       "unknown": "không đọc được → bỏ qua cổng"}[gate.decision] if gate else "?"
            where = f" (trích [{gate.evidence_passage}])" if gate and gate.evidence_passage else ""
            print(f"{head}{lat}: {verdict}{where}")
        elif s.step == "critic":
            c = crit.get(s.round)
            issues = "; ".join(f"{i.type}/{i.severity}" for i in c.issues) if c and c.issues else "không lỗi"
            print(f"{head}{lat}: {s.info.get('mode')} → {issues}" + (" [cần sửa]" if s.info.get("needs_revision") else ""))
        elif s.step in ("writer", "editor"):
            draft = next((d for d in res.drafts if d.round == (s.round or 0)), None)
            note = f" rule={s.info['rule']}" if s.info.get("rule") else ""
            print(f"{head}{lat}{note}: {short(draft.text, 200) if draft else '(giữ bản cũ)'}")
    if res.final is not None:
        print(f"→ FINAL ({'từ chối' if res.final.refused else 'trả lời'}): {res.final.text}")
        print(f"  trích dẫn: {res.final.passage_ids}")
    print(f"status {res.status} | stop {res.stop_reason} | vòng {res.final.num_rounds if res.final else '-'} | "
          f"{res.latency_s:.1f} s | {res.llm_calls} lần gọi LLM | token {res.prompt_tokens}/{res.output_tokens}"
          + (f" | cảnh báo {res.warnings}" if res.warnings else "") + (f"\nLỖI: {res.error}" if res.error else ""))


# ---------------------------------------------------------------- main


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_argument_group("input (chọn một)")
    src.add_argument("--question", help="một câu hỏi tự do")
    src.add_argument("--qid", help="id cho --question (mặc định cli-<ngẫu nhiên>)")
    src.add_argument("--input", help="JSONL: mỗi dòng một Query hoặc {query, passages}")
    src.add_argument("--examples", choices=["m3"], help="ví dụ tay của M3 (docs/results/m3_examples.json)")
    src.add_argument("--context", choices=["given", "retrieved"], default="retrieved",
                     help="với --examples: passages của dữ liệu (given) hay retriever (retrieved)")
    src.add_argument("--split", choices=SPLITS, help="câu hỏi của Vietnamese_RAG (chỉ train/val)")
    src.add_argument("--id", dest="ids", nargs="+", metavar="ID", help="với --split: các id cụ thể")
    src.add_argument("--subsets", nargs="+", choices=["expert", "viQuAD", "LegalRAG", "BKAI_RAG"])
    src.add_argument("--sample", type=int, help="với --split: chọn ngẫu nhiên N câu theo seed")
    src.add_argument("--limit", type=int, help="chỉ lấy N câu đầu")
    out = ap.add_argument_group("batch")
    out.add_argument("--out", help="thư mục kết quả (mặc định outputs/runs/<nguồn>-<sha1 config>)")
    out.add_argument("--name", help="tên thư mục trong outputs/runs thay cho tên mặc định")
    out.add_argument("--retry-errors", action="store_true", help="chạy lại các câu có status error")
    out.add_argument("--force", action="store_true", help="cho chạy tiếp dù config khác manifest")
    out.add_argument("--max-consecutive-errors", type=int, default=3, help="dừng sau N câu lỗi liên tiếp (0 = không)")
    cfg = ap.add_argument_group("cấu hình")
    cfg.add_argument("--config", help="file YAML thay cho configs/default.yaml")
    cfg.add_argument("--set", action="append", metavar="KHOÁ=GIÁ_TRỊ", help="ghi đè config, vd. pipeline.max_rounds=0")
    cfg.add_argument("--no-warmup", action="store_true", help="không gọi LLM làm nóng trước khi chạy")
    cfg.add_argument("--json", action="store_true", help="một câu: in PipelineResult dạng JSON")
    args = ap.parse_args(argv)
    chosen = [n for n in ("question", "input", "examples", "split") if getattr(args, n)]
    if len(chosen) != 1:
        ap.error("chọn đúng một nguồn input: --question, --input, --examples hoặc --split")
    if args.ids and not args.split:
        ap.error("--id cần --split")
    return args


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    cfg = load_config(args.config, overrides=parse_overrides(args.set))
    set_seed(cfg.seed)
    items, source, source_name = build_inputs(args, cfg)
    if not items:
        print("không có câu hỏi nào")
        return 1
    single = len(items) == 1 and (args.question or args.ids) and not (args.out or args.name)

    logger = AgentLogger(cfg.paths.logs, run_id=f"m4-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}")
    need_retriever = any(it.passages is None for it in items)
    t0 = time.perf_counter()
    pipe = Pipeline.from_config(cfg, logger, with_retriever=need_retriever)
    print(f"model {pipe.llm.model} | config {pipe.config_sha1} | {len(items)} câu | log {logger.path}"
          + (f" | nạp retriever {time.perf_counter() - t0:.1f} s" if need_retriever else ""))
    if not args.no_warmup and cfg.llm.backend != "fake":
        try:  # nạp model trước để latency không tính thời gian nạp; Ollama tắt thì dừng luôn
            pipe.llm.generate("Xin chào", max_tokens=1)
        except LLMError as e:
            print(f"LLM không chạy được: {e}")
            return 2

    if single:
        res = pipe.run(items[0].query, items[0].passages)
        print(res.model_dump_json(indent=2) if args.json else "", end="")
        print_trace(res)
        print(f"log: {logger.path}")
        return 0 if res.status != "error" else 1

    out_dir = Path(args.out) if args.out else \
        cfg.paths.outputs / "runs" / (args.name or f"{source_name}-{config_fingerprint(cfg)[:6]}")

    def progress(res: PipelineResult, i: int, n: int) -> None:
        final = res.final
        print(f"[{i}/{n}] {res.query.id:<16} {res.status:<8} {str(res.stop_reason):<15} "
              f"{'từ chối' if final and final.refused else 'trả lời' if final else '-':<7} "
              f"{res.latency_s:5.1f} s  {short(final.text, 70) if final else res.error}", flush=True)

    try:
        summary = run_batch(pipe, items, out_dir, retry_errors=args.retry_errors,
                            max_consecutive_errors=args.max_consecutive_errors, force=args.force,
                            source=source, on_result=progress)
    except ConfigMismatch as e:
        print(f"LỖI: {e}")
        return 2
    except KeyboardInterrupt:
        print(f"\nĐã ngắt. Câu đang chạy không được ghi; chạy lại đúng lệnh này để chạy tiếp ({out_dir}).")
        return 130
    print(f"\n{summary.n_run} câu đã chạy, {summary.n_skipped} câu bỏ qua (đã có kết quả) | {summary.counts}"
          + (" | DỪNG SỚM vì nhiều câu lỗi liên tiếp" if summary.stopped_early else ""))
    print(f"→ {out_dir / 'results.jsonl'}\n→ {out_dir / 'results.csv'}\n→ log {logger.path}")
    return 0 if not summary.stopped_early else 1


if __name__ == "__main__":
    sys.exit(main())
