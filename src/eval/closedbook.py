"""Baseline không tài liệu (closed-book): model trả lời bằng kiến thức của nó, không Planner, không retriever,
không Critic. Prompt: src/eval/prompts/closedbook.txt (tham số sinh như Writer: temperature 0, max_tokens 512).

ClosedBookRunner có cùng "mặt" với Pipeline mà pipeline.run_batch cần (run_id, config_sha1, cfg, llm,
run(query, passages)) và trả PipelineResult, nên dùng lại nguyên run_batch: chạy tiếp được, fsync từng câu,
manifest, ngắt mạch khi lỗi liên tiếp. Chỉ có ý nghĩa với nhóm chống nhiễu và tích hợp (với nhóm từ chối, câu hỏi
không có tài liệu thì từ chối là đương nhiên).

    python scripts/m6_closedbook.py --input outputs/m6/inputs/closedbook.jsonl --name m6-closedbook-r1
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from agents.common import normalize_for_match
from agents.prompts import PromptTemplate
from core.config import Config, load_config
from core.llm import LLM, LLMError, get_llm
from core.logger import AgentLogger
from core.schemas import Draft, FinalAnswer, Passage, Query
from pipeline.batch import ConfigMismatch, read_inputs, run_batch
from pipeline.result import PipelineResult, StepRecord, config_fingerprint

PROMPTS_DIR = Path(__file__).parent / "prompts"
CLOSEDBOOK_REFUSAL = "Tôi không biết câu trả lời cho câu hỏi này."
_REFUSAL_CORE = normalize_for_match(CLOSEDBOOK_REFUSAL).removeprefix("tôi ")


def is_closedbook_refusal(text: str) -> bool:
    """True nếu text bắt đầu bằng câu từ chối cố định của closed-book (bỏ qua hoa/thường, dấu câu, chữ "Tôi")."""
    return normalize_for_match(text).removeprefix("tôi ").startswith(_REFUSAL_CORE)


class ClosedBookRunner:
    name = "closedbook"

    def __init__(self, cfg: Config, llm: LLM | None = None, logger: AgentLogger | None = None):
        self.cfg = cfg
        self.llm = llm if llm is not None else get_llm(cfg)
        self.logger = logger
        self.run_id = logger.run_id if logger else None
        self.template = PromptTemplate.load("closedbook", PROMPTS_DIR)
        w = cfg.agents.writer
        self.params: dict[str, Any] = {"temperature": w.temperature, "max_tokens": w.max_tokens,
                                       "num_ctx": cfg.llm.generation.num_ctx, "seed": cfg.seed}
        # config + prompt: sửa prompt → sha1 khác → run_batch báo ConfigMismatch thay vì trộn kết quả
        raw = f"{config_fingerprint(cfg)}:{self.template.sha1}"
        self.config_sha1 = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]

    def _generate(self, query: Query) -> tuple[str, dict[str, Any]]:
        prompt = self.template.render(question=query.text.strip(), refusal=CLOSEDBOOK_REFUSAL)
        meta: dict[str, Any] = {"template": self.template.info, "params": self.params}
        if self.logger is None:
            text = self.llm.generate(prompt.user, system=prompt.system, **self.params)
            return text, {**meta, "llm": getattr(self.llm, "last_meta", {})}
        with self.logger.step(self.name, input={"question": query.text}, query_id=query.id) as step:
            step.meta = meta
            meta.update(prompt={"system": prompt.system, "user": prompt.user})
            text = self.llm.generate(prompt.user, system=prompt.system, **self.params)
            meta["llm"] = getattr(self.llm, "last_meta", {})
            step.output = text
        return text, meta

    def run(self, query: Query, passages: list[Passage] | None = None) -> PipelineResult:
        if passages is not None:
            raise ValueError("closed-book không nhận ngữ cảnh cho sẵn")
        t0 = time.perf_counter()
        res = PipelineResult(run_id=self.run_id, query=query, status="error", config_sha1=self.config_sha1)
        attempts = 1 + max(0, self.cfg.pipeline.llm_retries)
        for attempt in range(1, attempts + 1):
            s0 = time.perf_counter()
            try:
                raw, meta = self._generate(query)
            except LLMError as e:
                res.llm_calls += 1
                res.steps.append(StepRecord(step="writer", round=0, attempt=attempt, ok=False,
                                            latency_s=round(time.perf_counter() - s0, 3), error=str(e),
                                            info={"mode": "closedbook"}))
                res.error = f"LLMError: {e}"
                if attempt < attempts:
                    time.sleep(self.cfg.pipeline.retry_backoff_s)
                continue
            llm_meta = meta.get("llm") or {}
            res.llm_calls += 1
            res.prompt_tokens += llm_meta.get("prompt_tokens") or 0
            res.output_tokens += llm_meta.get("output_tokens") or 0
            text = raw.strip()
            refused = is_closedbook_refusal(text)
            res.steps.append(StepRecord(step="writer", round=0, attempt=attempt,
                                        latency_s=round(time.perf_counter() - s0, 3),
                                        info={"mode": "closedbook", "template": self.template.info,
                                              "refused": refused, "done_reason": llm_meta.get("done_reason")}))
            if attempt > 1:
                res.warnings.append("llm_retry")
            res.drafts = [Draft(query_id=query.id, text=text, round=0)]
            res.final = FinalAnswer(query_id=query.id, text=text, refused=refused, num_rounds=0)
            res.status, res.stop_reason, res.error = "ok", "disabled", None
            break
        else:
            res.stop_reason = "error"
        res.latency_s = round(time.perf_counter() - t0, 3)
        return res


# ---------------------------------------------------------------- CLI (scripts/m6_closedbook.py)


def main(argv: list[str] | None = None) -> int:
    from eval.matrix import parse_set

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="JSONL: mỗi dòng một Query (không passages)")
    ap.add_argument("--name", required=True, help="tên thư mục trong outputs/runs")
    ap.add_argument("--config")
    ap.add_argument("--set", action="append", metavar="KHOÁ=GIÁ_TRỊ")
    ap.add_argument("--retry-errors", action="store_true")
    ap.add_argument("--max-consecutive-errors", type=int, default=3)
    args = ap.parse_args(argv)

    cfg = load_config(args.config, overrides=parse_set(args.set))
    items = read_inputs(args.input)
    if any(it.passages is not None for it in items):
        print("LỖI: input closed-book không được có passages")
        return 2
    logger = AgentLogger(cfg.paths.logs, run_id=f"m6cb-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}")
    runner = ClosedBookRunner(cfg, logger=logger)
    print(f"closed-book | model {runner.llm.model} | config {runner.config_sha1} | {len(items)} câu | log {logger.path}")
    if cfg.llm.backend != "fake":
        try:
            runner.llm.generate("Xin chào", max_tokens=1)
        except LLMError as e:
            print(f"LLM không chạy được: {e}")
            return 2
    out_dir = cfg.paths.outputs / "runs" / args.name

    def progress(res: PipelineResult, i: int, n: int) -> None:
        final = res.final
        text = " ".join(final.text.split())[:70] if final else res.error
        print(f"[{i}/{n}] {res.query.id:<16} {res.status:<8} "
              f"{'từ chối' if final and final.refused else 'trả lời' if final else '-':<7} {res.latency_s:5.1f} s  "
              f"{text}", flush=True)

    try:
        summary = run_batch(runner, items, out_dir, retry_errors=args.retry_errors,  # type: ignore[arg-type]
                            max_consecutive_errors=args.max_consecutive_errors,
                            source={"kind": "input", "path": str(args.input), "runner": "closedbook"},
                            on_result=progress)
    except ConfigMismatch as e:
        print(f"LỖI: {e}")
        return 2
    except KeyboardInterrupt:
        print(f"\nĐã ngắt; chạy lại đúng lệnh này để chạy tiếp ({out_dir}).")
        return 130
    print(f"\n{summary.n_run} câu đã chạy, {summary.n_skipped} câu bỏ qua | {summary.counts}"
          + (" | DỪNG SỚM vì nhiều câu lỗi liên tiếp" if summary.stopped_early else ""))
    print(f"→ {out_dir / 'results.jsonl'}")
    return 0 if not summary.stopped_early else 1
