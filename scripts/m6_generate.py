"""Giai đoạn 1 của M6: sinh câu trả lời cho ma trận cấu hình (src/eval/matrix.py), không chấm điểm.

    python scripts/m6_generate.py --eval val --dry-run          # xem kế hoạch + trạng thái
    python scripts/m6_generate.py --eval val --reps 1           # chạy thử đường đi trên bộ val nhỏ
    python scripts/m6_generate.py --eval test --priority 1      # P1 trên 100 câu test (2 lượt)
    python scripts/m6_generate.py --eval test --runs full --reps 1

Chạy tiếp sau khi bị ngắt: chạy lại đúng lệnh. Chi tiết: src/eval/generate.py.
"""

import sys

from eval.generate import main

if __name__ == "__main__":
    sys.exit(main())
