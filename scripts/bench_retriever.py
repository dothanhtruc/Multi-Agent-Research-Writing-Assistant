"""Đo độ trễ và bộ nhớ của retriever khi Ollama đang giữ LLM trên GPU (M2, bước 3).

Chạy (mỗi tiến trình một device, vì RAM/VRAM đỉnh tính cho cả tiến trình):
    python scripts/bench_retriever.py --device cpu  --out docs/results/m2_latency.csv
    python scripts/bench_retriever.py --device cuda --out docs/results/m2_latency.csv --append
    python scripts/bench_retriever.py --no-llm ...   # không gọi Ollama

Trình tự: gọi LLM một lần để Ollama nạp model → nạp retriever (dense + BM25) → đo từng câu hỏi
riêng lẻ (không theo lô, đúng như lúc chạy pipeline) cho từng phương pháp → gọi LLM với top-k
chunk làm ngữ cảnh, để kiểm tra LLM vẫn chạy bình thường khi retriever đã nạp và đếm số token
ngữ cảnh thật theo tokenizer của Qwen.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
from pathlib import Path

import requests

from core.config import load_config, set_seed
from data import load_vietnamese_rag
from retriever.profiling import cuda_peak_mb, gpu_used_mb, peak_rss_mb
from retriever.retriever import METHODS, Retriever


def _ollama_ps(base_url: str) -> list[dict]:
    try:
        models = requests.get(base_url.rstrip("/") + "/api/ps", timeout=5).json().get("models", [])
        return [{"name": m.get("name"), "size_vram_mb": round(m.get("size_vram", 0) / 2**20)} for m in models]
    except Exception:
        return []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--device", help="device encode câu hỏi (mặc định: retriever.device)")
    ap.add_argument("--index", help="tên index (mặc định theo config)")
    ap.add_argument("--n", type=int, default=100, help="số câu hỏi val (lấy mẫu theo seed)")
    ap.add_argument("--k", type=int, help="mặc định: retriever.top_k")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_config()
    set_seed(cfg.seed)
    device = args.device or cfg.retriever.device
    k = args.k or cfg.retriever.top_k
    records = [r for r in load_vietnamese_rag("val", cfg=cfg) if r.gold_passage_ids]
    questions = [r.question for r in random.Random(cfg.seed).sample(records, min(args.n, len(records)))]

    llm = None
    info: dict = {"device": device, "k": k, "n_queries": len(questions)}
    if not args.no_llm:
        from core.llm import get_llm

        llm = get_llm(cfg)
        llm.generate("Xin chào", max_tokens=8)  # Ollama nạp model lên GPU
        info["llm_warm_s"] = llm.last_meta.get("latency_s")
    info["ollama_models"] = _ollama_ps(cfg.llm.base_url)
    info["gpu_used_before_mb"] = gpu_used_mb()

    need_dense = any(m in ("dense", "hybrid") for m in args.methods)
    need_bm25 = any(m in ("bm25", "hybrid") for m in args.methods)
    load_method = "hybrid" if need_dense and need_bm25 else ("dense" if need_dense else "bm25")
    t0 = time.perf_counter()
    base = Retriever.from_config(cfg, method=load_method, device=device, index_name=args.index)
    info["load_s"] = round(time.perf_counter() - t0, 2)
    info["index"] = base.dense.meta.get("model") if base.dense else "bm25-only"
    info["n_chunks"] = len(base.chunks)
    info["gpu_used_after_load_mb"] = gpu_used_mb()

    rows = []
    for method in args.methods:
        r = Retriever(base.chunks, method=method, dense=base.dense, embedder=base.embedder, bm25=base.bm25,
                      rrf_k=base.rrf_k, hybrid_candidates=base.hybrid_candidates, default_k=k)
        for q in questions[:3]:  # làm nóng
            r.retrieve(q, k)
        lat = []
        for q in questions:
            t = time.perf_counter()
            r.retrieve(q, k)
            lat.append(1000 * (time.perf_counter() - t))
        lat.sort()
        rows.append({
            "method": method,
            "device": device if method != "bm25" else "cpu",
            "n": len(lat),
            "mean_ms": round(statistics.fmean(lat), 1),
            "p50_ms": round(lat[len(lat) // 2], 1),
            "p95_ms": round(lat[int(0.95 * (len(lat) - 1))], 1),
        })
        print(f"{method:7s} device={rows[-1]['device']:5s} mean={rows[-1]['mean_ms']} ms  "
              f"p50={rows[-1]['p50_ms']} ms  p95={rows[-1]['p95_ms']} ms")

    if llm is not None:
        ctx = base.retrieve(questions[0], k)
        prompt = ("Dựa vào ngữ cảnh, trả lời ngắn gọn bằng tiếng Việt.\n\n"
                  + "\n\n".join(f"[{i + 1}] {p.text}" for i, p in enumerate(ctx))
                  + f"\n\nCâu hỏi: {questions[0]}\nTrả lời:")
        llm.generate(prompt, max_tokens=64)
        info["llm_with_context"] = {"latency_s": llm.last_meta.get("latency_s"),
                                    "prompt_tokens": llm.last_meta.get("prompt_tokens"),
                                    "context_chunks": len(ctx)}
        info["ollama_models_after"] = _ollama_ps(cfg.llm.base_url)
    info["gpu_used_end_mb"] = gpu_used_mb()
    info["peak_rss_mb"] = round(peak_rss_mb() or 0, 1)
    info["cuda_peak_mb"] = cuda_peak_mb()
    print(json.dumps(info, ensure_ascii=False, indent=2))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        flat = [{**row,
                 "load_s": info["load_s"],
                 "peak_rss_mb": info["peak_rss_mb"],
                 "torch_cuda_peak_mb": (info["cuda_peak_mb"] or {}).get("allocated", 0),
                 "gpu_used_before_mb": info["gpu_used_before_mb"],
                 "gpu_used_end_mb": info["gpu_used_end_mb"],
                 "ollama_vram_mb": sum(m["size_vram_mb"] for m in info["ollama_models"]),
                 "llm_ctx_latency_s": (info.get("llm_with_context") or {}).get("latency_s"),
                 "llm_ctx_prompt_tokens": (info.get("llm_with_context") or {}).get("prompt_tokens")}
                for row in rows]
        mode = "a" if args.append and args.out.exists() else "w"
        with open(args.out, mode, encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(flat[0]))
            if mode == "w":
                w.writeheader()
            w.writerows(flat)
        print(f"Đã ghi → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
