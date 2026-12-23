"""M5: so latency, token/s và VRAM của các model Ollama trên cùng prompt, gọi qua wrapper M0 (core.llm).

    python scripts/m5_smoke_compare.py --models qwen2.5:3b-instruct-q4_K_M qwen2.5-3b-vialpaca:q4_K_M
    → docs/results/m5_local_smoke.csv (mỗi lời gọi một dòng) + m5_local_smoke.md (bảng tóm tắt)

Chỉ là smoke test để chứng minh model chạy được và đo tài nguyên, không chấm chất lượng (M6). Với mỗi model:
unload mọi model trong danh sách → một lời gọi làm nóng (đo thời gian nạp) → mỗi prompt `--repeats` lần,
temperature 0, seed 42 → VRAM từ `/api/ps` (size_vram) và `nvidia-smi` (nếu có). Không chạy tác vụ GPU khác song song.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import requests

from core.config import PROJECT_ROOT, load_config, set_seed
from core.llm import LLMError, OllamaLLM

OUT = PROJECT_ROOT / "docs" / "results" / "m5_local_smoke"
SYSTEM = "Bạn là một trợ lý AI hữu ích. Hãy trả lời bằng tiếng Việt."
PROMPTS: dict[str, dict[str, Any]] = {
    "rag_definition": {"prompt": "Giải thích ngắn gọn trong 2 câu: RAG (Retrieval-Augmented Generation) là gì?"},
    "instruction": {"prompt": "Viết ba gợi ý ngắn để tiết kiệm điện trong gia đình."},
    "json": {
        "prompt": "Viết 2 truy vấn tìm kiếm ngắn để tìm tài liệu trả lời câu hỏi: Sông Hồng chảy qua những tỉnh nào? "
                  "Trả về JSON có khoá queries.",
        "format": {"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
                   "required": ["queries"]},
    },
}


def unload(base_url: str, model: str) -> None:
    requests.post(f"{base_url}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)


def vram(base_url: str, model: str) -> dict[str, Any]:
    ps = requests.get(f"{base_url}/api/ps", timeout=30).json().get("models", [])
    entry = next((m for m in ps if m.get("name") == model or m.get("model") == model), {})
    out: dict[str, Any] = {
        "ollama_size_gb": round(entry.get("size", 0) / 2**30, 2) if entry else None,
        "ollama_size_vram_gb": round(entry.get("size_vram", 0) / 2**30, 2) if entry else None,
        "nvidia_smi_used_mb": None,
    }
    if shutil.which("nvidia-smi"):
        res = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True)
        if res.returncode == 0 and res.stdout.strip():
            out["nvidia_smi_used_mb"] = int(res.stdout.split()[0])
    return out


def run_model(cfg, model: str, all_models: list[str], repeats: int, max_tokens: int) -> list[dict[str, Any]]:
    base_url = cfg.llm.base_url.rstrip("/")
    for m in all_models:
        unload(base_url, m)
    time.sleep(2)
    llm = OllamaLLM(cfg.llm.model_copy(update={"model": model}), seed=cfg.seed)
    params = {"system": SYSTEM, "temperature": 0.0, "max_tokens": max_tokens}
    rows: list[dict[str, Any]] = []

    llm.generate("Xin chào.", **params)  # làm nóng: gồm thời gian nạp model
    load = {"model": model, "prompt": "warmup", "repeat": 0, **_meta(llm)}
    load.update(vram(base_url, model))
    rows.append(load)
    for name, spec in PROMPTS.items():
        for r in range(1, repeats + 1):
            extra = {"format": spec["format"]} if "format" in spec else {}
            text = llm.generate(spec["prompt"], **params, **extra)
            row = {"model": model, "prompt": name, "repeat": r, **_meta(llm), "output": text[:300]}
            if "format" in spec:
                try:
                    row["json_ok"] = isinstance(json.loads(text).get("queries"), list)
                except (ValueError, AttributeError):
                    row["json_ok"] = False
            rows.append(row)
    rows[-1].update(vram(base_url, model))
    return rows


def _meta(llm) -> dict[str, Any]:
    m = llm.last_meta
    lat, out_tok = m.get("latency_s"), m.get("output_tokens")
    return {
        "latency_s": lat,
        "prompt_tokens": m.get("prompt_tokens"),
        "output_tokens": out_tok,
        "tokens_per_s": round(out_tok / lat, 1) if lat and out_tok else None,
        "done_reason": m.get("done_reason"),
    }


def summarize(rows: list[dict[str, Any]], models: list[str]) -> str:
    lines = [
        f"# M5 — smoke test local ({datetime.now():%Y-%m-%d %H:%M})",
        "",
        "Gọi qua wrapper M0 (`core.llm.OllamaLLM`), system tiếng Việt, temperature 0, seed 42. Latency gồm cả xử lý prompt;",
        "token/s = token output / latency. Không chấm chất lượng (M6).",
        "",
        "| Model | Nạp + lời gọi đầu (s) | Latency TB (s) | Token output TB | Token/s TB | JSON parse được | VRAM Ollama (GB) | nvidia-smi (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in models:
        mine = [r for r in rows if r["model"] == model]
        warm = next(r for r in mine if r["prompt"] == "warmup")
        calls = [r for r in mine if r["prompt"] != "warmup"]
        js = [r["json_ok"] for r in calls if "json_ok" in r]
        last = calls[-1]
        lines.append(
            f"| `{model}` | {warm['latency_s']:.1f} | {mean(r['latency_s'] for r in calls):.2f} | "
            f"{mean(r['output_tokens'] or 0 for r in calls):.0f} | {mean(r['tokens_per_s'] or 0 for r in calls):.1f} | "
            f"{sum(js)}/{len(js)} | {last.get('ollama_size_vram_gb')} | {last.get('nvidia_smi_used_mb')} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--out", type=Path, default=OUT, help="tiền tố file kết quả (.csv, .md)")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_config()
    set_seed(cfg.seed)
    rows: list[dict[str, Any]] = []
    try:
        for model in args.models:
            print(f"== {model}")
            rows += run_model(cfg, model, args.models, args.repeats, args.max_tokens)
    except LLMError as e:
        print(f"LỖI: {e}", file=sys.stderr)
        return 1
    finally:
        base_url = cfg.llm.base_url.rstrip("/")
        for m in args.models:
            try:
                unload(base_url, m)
            except requests.RequestException:
                pass

    fields = ["model", "prompt", "repeat", "latency_s", "prompt_tokens", "output_tokens", "tokens_per_s", "done_reason",
              "json_ok", "ollama_size_gb", "ollama_size_vram_gb", "nvidia_smi_used_mb", "output"]
    with open(args.out.with_suffix(".csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows, args.models)
    args.out.with_suffix(".md").write_text(summary, encoding="utf-8", newline="\n")
    print(summary)
    print(f"→ {args.out.with_suffix('.csv')}, {args.out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
