"""Chia train/val/test cố định theo seed, theo nhóm.

Các phần tử cùng nhóm (vd. các câu hỏi cùng một đoạn gold) luôn vào cùng một split,
để câu gần trùng không lọt từ train sang test. Chia theo dòng là trường hợp riêng:
mỗi phần tử một nhóm.

Thuật toán (đơn giản, dễ giải thích):
1. Gom phần tử theo khoá nhóm, sắp xếp khoá rồi xáo bằng random.Random(seed).
2. Duyệt lần lượt từng nhóm: đổ vào test đến khi đủ n_test, rồi val đến khi đủ n_val,
   phần còn lại vào train. Nhóm lớn có thể làm test/val vượt mục tiêu vài phần tử.
3. Trong mỗi split, giữ thứ tự gốc của phần tử.
Không phụ thuộc hash() của Python (vốn ngẫu nhiên theo tiến trình) → tái lập được.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")

SPLITS: tuple[str, ...] = ("train", "val", "test")


def ratio_sizes(n: int, val_frac: float = 0.1, test_frac: float = 0.1) -> tuple[int, int]:
    """Số phần tử mục tiêu (n_val, n_test) theo tỉ lệ."""
    return round(n * val_frac), round(n * test_frac)


def split_by_group(
    items: Sequence[T],
    group_key: Callable[[T], str],
    n_val: int,
    n_test: int,
    seed: int,
) -> dict[str, list[T]]:
    """Chia items thành {"train", "val", "test"}; xem docstring module."""
    groups: dict[str, list[int]] = {}
    for i, item in enumerate(items):
        groups.setdefault(group_key(item), []).append(i)

    keys = sorted(groups)
    random.Random(seed).shuffle(keys)

    assigned: dict[str, list[int]] = {s: [] for s in SPLITS}
    for key in keys:
        if len(assigned["test"]) < n_test:
            target = "test"
        elif len(assigned["val"]) < n_val:
            target = "val"
        else:
            target = "train"
        assigned[target].extend(groups[key])

    return {s: [items[i] for i in sorted(assigned[s])] for s in SPLITS}
