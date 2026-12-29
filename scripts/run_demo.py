"""Mở demo trên trình duyệt (M7). Chỉ nghe ở 127.0.0.1.

    python scripts/run_demo.py
    python scripts/run_demo.py --port 8600 --no-browser

Cần: Ollama đang chạy và đã có model, index đã dựng (README.vi.md, phần Cài đặt). Thiếu gì thì trang demo báo lệnh cần chạy.
Không chạy cùng lúc với batch eval hay dựng index: GPU 4 GB không đủ chỗ. Dừng bằng Ctrl+C.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys

from core.config import PROJECT_ROOT

UI = PROJECT_ROOT / "src" / "app" / "ui.py"
HOST = "127.0.0.1"


def command(port: int, browser: bool = True) -> list[str]:
    return [
        sys.executable, "-m", "streamlit", "run", str(UI),
        "--server.address", HOST,
        "--server.port", str(port),
        "--server.headless", "false" if browser else "true",
        "--server.showEmailPrompt", "false",
        "--server.fileWatcherType", "none",   # không quét torch/transformers, không tự chạy lại giữa chừng
        "--browser.gatherUsageStats", "false",
        "--client.toolbarMode", "viewer",
        "--client.showErrorDetails", "none",  # lỗi lập trình hiện ở cửa sổ lệnh, không hiện traceback trên trang
        "--theme.base", "light",
    ]


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--no-browser", action="store_true", help="không tự mở trình duyệt")
    args = ap.parse_args(argv)
    if importlib.util.find_spec("streamlit") is None:
        print('Chưa cài giao diện. Chạy: pip install -e ".[retriever,demo]"')
        return 2
    print(f"Demo: http://{HOST}:{args.port}  (dừng bằng Ctrl+C)", flush=True)
    try:
        return subprocess.call(command(args.port, not args.no_browser), cwd=PROJECT_ROOT,
                               env={**os.environ, "PYTHONUTF8": "1"})
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
