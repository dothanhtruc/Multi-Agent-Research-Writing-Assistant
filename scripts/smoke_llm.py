"""Kiểm tra M0: gọi model local qua wrapper và ghi log ra outputs/logs/.

    python scripts/smoke_llm.py                  # dùng backend trong config (mặc định ollama)
    python scripts/smoke_llm.py --backend fake   # không cần model
    python scripts/smoke_llm.py --model qwen2.5:1.5b-instruct-q4_K_M --prompt "..."
"""

from __future__ import annotations

import argparse
import sys

from core import AgentLogger, LLMError, get_llm, load_config, set_seed

DEFAULT_PROMPT = "Giải thích ngắn gọn trong 2 câu: RAG (Retrieval-Augmented Generation) là gì?"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["ollama", "fake"])
    parser.add_argument("--model")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    args = parser.parse_args()

    llm_overrides = {k: v for k, v in {"backend": args.backend, "model": args.model}.items() if v}
    cfg = load_config(overrides={"llm": llm_overrides} if llm_overrides else None)
    set_seed(cfg.seed)

    llm = get_llm(cfg)
    logger = AgentLogger(cfg.paths.logs, run_id=None)
    print(f"Backend: {cfg.llm.backend} | model: {llm.model} | seed: {cfg.seed}")
    print(f"Prompt : {args.prompt}\n")

    try:
        with logger.step("smoke", input={"prompt": args.prompt}) as step:
            step.output = llm.generate(args.prompt)
            step.meta = getattr(llm, "last_meta", {})
    except LLMError as e:
        print(f"LỖI: {e}", file=sys.stderr)
        print(f"(đã ghi lỗi vào {logger.path})", file=sys.stderr)
        return 1

    print(f"Output : {step.output}\n")
    print(f"Meta   : {step.meta}")
    print(f"Log    : {logger.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
