"""Đo tài nguyên cho báo cáo: RAM đỉnh của tiến trình, VRAM do torch cấp phát, VRAM toàn GPU.

Không thêm thư viện: Windows dùng GetProcessMemoryInfo (ctypes), Linux/macOS dùng resource.
"""

from __future__ import annotations

import subprocess
import sys
import time
from contextlib import contextmanager
from collections.abc import Iterator


def peak_rss_mb() -> float | None:
    """RAM đỉnh (peak working set / max RSS) của tiến trình hiện tại, MB."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            psapi = ctypes.WinDLL("psapi")
            kernel32 = ctypes.WinDLL("kernel32")
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
            return pmc.PeakWorkingSetSize / 2**20 if ok else None
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 2**20 if sys.platform == "darwin" else peak / 2**10
    except Exception:
        return None


def cuda_reset_peak() -> None:
    """Reset bộ đếm VRAM đỉnh. Chỉ khi CUDA đã khởi tạo: gọi lúc chạy CPU sẽ tạo CUDA context (~300 MB VRAM)."""
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def cuda_peak_mb() -> dict[str, float] | None:
    """VRAM đỉnh do torch cấp phát (allocated) và giữ (reserved), MB. None nếu không dùng CUDA."""
    try:
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_initialized():
            return None
        return {
            "allocated": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "reserved": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        }
    except ImportError:
        return None


def gpu_used_mb() -> float | None:
    """VRAM đang dùng của cả GPU theo nvidia-smi (gồm mọi tiến trình, vd. Ollama), MB."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
        return float(out.strip().splitlines()[0])
    except Exception:
        return None


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    """with timer() as t: ...  → t["s"] = số giây."""
    t: dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield t
    finally:
        t["s"] = time.perf_counter() - start
