"""Baseline không tài liệu của M6 (closed-book): xem src/eval/closedbook.py.

    python scripts/m6_closedbook.py --input outputs/m6/inputs/closedbook.jsonl --name m6-closedbook-r1 \
        --set llm.model=qwen2.5:3b-instruct-q4_K_M

Thường được gọi từ scripts/m6_generate.py, không cần chạy tay.
"""

import sys

from eval.closedbook import main

if __name__ == "__main__":
    sys.exit(main())
