"""M5: tạo model Ollama từ file GGUF tải về từ Colab, cùng TEMPLATE/SYSTEM/LICENSE với model gốc.

    python scripts/m5_create_ollama_model.py --gguf outputs/m5/gguf/qwen2.5-3b-vialpaca-Q4_K_M.gguf
    python scripts/m5_create_ollama_model.py --gguf outputs/m5/gguf/qwen2.5-3b-instruct-llamacpp-Q4_K_M.gguf
    python scripts/m5_create_ollama_model.py --gguf ... --dry-run    # chỉ kiểm tra + viết Modelfile, không create

Các bước:
1. Đọc `<file>.gguf.json` (notebook ghi kèm): sha256 phải khớp file đã tải; tên model Ollama lấy từ đây.
2. Kho model của Ollama (thư mục blobs của model gốc) phải nằm ngoài ổ C và còn đủ chỗ (`--allow-c-drive` để bỏ qua).
3. Modelfile = `FROM <gguf>` + mọi lệnh khác của model gốc (`ollama show --modelfile`), ghi cạnh file GGUF.
4. `ollama create`, rồi so `/api/show` của model mới với model gốc: template, system, license, tham số, nguồn
   template (go_template), capabilities, metadata kiến trúc/tokenizer phải trùng.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import requests

from core.config import PROJECT_ROOT, load_config
from training.bundle import sha256_file
from training.modelfile import build_modelfile, compare_show


def api_show(base_url: str, model: str) -> dict:
    resp = requests.post(f"{base_url}/api/show", json={"model": model, "verbose": True}, timeout=60)
    if resp.status_code != 200:
        raise SystemExit(f"/api/show {model}: HTTP {resp.status_code} {resp.text[:200]}")
    return resp.json()


def model_exists(base_url: str, model: str) -> bool:
    tags = requests.get(f"{base_url}/api/tags", timeout=30).json().get("models", [])
    return any(m.get("name") == model or m.get("model") == model for m in tags)


def blobs_dir(base_modelfile: str) -> Path:
    m = re.search(r"^FROM (.+)$", base_modelfile, re.M)
    if not m:
        raise SystemExit("không tìm thấy FROM trong Modelfile gốc")
    return Path(m.group(1).strip()).parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gguf", type=Path, required=True, help="file .gguf đã tải về (trong project, ổ D)")
    parser.add_argument("--name", help="tên model trong Ollama (mặc định: ollama_name trong <gguf>.json)")
    parser.add_argument("--base", help="model gốc để chép TEMPLATE/SYSTEM/LICENSE (mặc định: llm.model trong config)")
    parser.add_argument("--force", action="store_true", help="tạo lại nếu tên model đã tồn tại")
    parser.add_argument("--allow-c-drive", action="store_true", help="cho phép kho model Ollama nằm ở ổ C")
    parser.add_argument("--dry-run", action="store_true", help="chỉ kiểm tra và viết Modelfile")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_config()
    base_url = cfg.llm.base_url.rstrip("/")
    base = args.base or cfg.llm.model
    gguf = (args.gguf if args.gguf.is_absolute() else PROJECT_ROOT / args.gguf).resolve()
    if not gguf.is_file():
        raise SystemExit(f"không có file {gguf}")
    if gguf.drive.upper() == "C:" and not args.allow_c_drive:
        raise SystemExit(f"{gguf} nằm ở ổ C; để file tải về trong project trên ổ D (outputs/m5/gguf/)")

    # 1. sha256 + tên model
    info_path = gguf.with_name(gguf.name + ".json")
    if not info_path.is_file():
        raise SystemExit(f"thiếu {info_path.name} (notebook ghi kèm mỗi file GGUF): tải cả file này về")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    print(f"kiểm tra sha256 {gguf.name} ({gguf.stat().st_size / 2**30:.2f} GB)…")
    digest = sha256_file(gguf)
    if digest != info["sha256"]:
        raise SystemExit(f"sha256 khác {info_path.name}: {digest} ≠ {info['sha256']} (tải lại file)")
    name = args.name or info["ollama_name"]
    print(f"sha256 khớp. Model: {name} ({info['kind']}, base {info['base_model']}@{info['base_revision'][:7]})")

    # 2. kho model của Ollama
    base_modelfile = subprocess.run(["ollama", "show", "--modelfile", base], check=True, capture_output=True,
                                    text=True, encoding="utf-8").stdout
    store = blobs_dir(base_modelfile)
    free_gb = shutil.disk_usage(store).free / 2**30
    print(f"kho model Ollama: {store} (ổ {store.drive}, trống {free_gb:.1f} GB)")
    if store.drive.upper() == "C:" and not args.allow_c_drive:
        raise SystemExit("kho model Ollama đang ở ổ C: chuyển OLLAMA_MODELS sang ổ D trước (hoặc --allow-c-drive)")
    if free_gb < gguf.stat().st_size / 2**30 + 1:
        raise SystemExit("không đủ chỗ trống cho model mới (+1 GB dự phòng)")
    if model_exists(base_url, name) and not args.force:
        raise SystemExit(f"đã có model {name} trong Ollama (dùng --force để tạo lại)")

    # 3. Modelfile
    modelfile = gguf.with_name(f"Modelfile.{re.sub(r'[^A-Za-z0-9._-]', '_', name)}")
    modelfile.write_text(build_modelfile(base_modelfile, gguf), encoding="utf-8", newline="\n")
    print(f"Modelfile → {modelfile}")
    if args.dry_run:
        print("--dry-run: dừng trước ollama create")
        return 0

    # 4. create + so với model gốc
    subprocess.run(["ollama", "create", name, "-f", str(modelfile)], check=True)
    errors, warnings = compare_show(api_show(base_url, base), api_show(base_url, name))
    for w in warnings:
        print(f"cảnh báo: {w}")
    if errors:
        print(f"KHÁC {base} (model {name} đã được tạo; xem xét trước khi dùng):\n  " + "\n  ".join(errors))
        return 1
    print(f"OK: {name} trùng {base} ở template, system, license, tham số, nguồn template, capabilities, "
          f"metadata kiến trúc/tokenizer")
    print(f"Chạy thử: python scripts/smoke_llm.py --model {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
