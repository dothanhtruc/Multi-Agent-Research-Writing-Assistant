"""M5 — bundle đưa lên Google Drive: code `training/`, dữ liệu train/val, kết quả đối chiếu, kèm manifest sha256.

Bố cục trong zip (thư mục gốc `m5_bundle/`):

    manifest.json                         commit git, cờ dirty, sha256 + kích thước từng file, code_sha256
    training/*.py                         module này và các module khác của src/training
    data/vi_alpaca/{train,val}.jsonl      split M1 (không có test: test không lên Colab)
    data/vi_alpaca/meta.json
    results/m5_data_fingerprint.json      để notebook đối chiếu split
    results/m5_token_stats.json           để notebook đối chiếu tokenize + tập con

Chỉ dùng thư viện chuẩn. Dựng bằng `python scripts/m5_make_bundle.py`; notebook kiểm tra bằng `verify_manifest`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

BUNDLE_ROOT = "m5_bundle"
MANIFEST_FILE = "manifest.json"
CODE_DIR = "training/"
FORMAT_VERSION = 1


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def code_sha256(files: Mapping[str, Mapping[str, Any]]) -> str:
    """sha256 gộp của các file code (`training/*`): đổi code thì đổi, đổi dữ liệu thì không."""
    h = hashlib.sha256()
    for rel in sorted(files):
        if rel.startswith(CODE_DIR):
            h.update(f"{rel}:{files[rel]['sha256']}\n".encode("utf-8"))
    return h.hexdigest()


def build_manifest(sources: Mapping[str, str | Path], **meta: Any) -> dict[str, Any]:
    """sources: đường dẫn trong bundle → file nguồn. meta: commit git, thời điểm tạo..."""
    files = {
        rel: {"sha256": sha256_file(src), "bytes": Path(src).stat().st_size}
        for rel, src in sorted(sources.items())
    }
    return {"format": FORMAT_VERSION, **meta, "code_sha256": code_sha256(files), "files": files}


def _listed(root: Path) -> Iterable[str]:
    for p in sorted(root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            yield p.relative_to(root).as_posix()


def verify_manifest(root: str | Path, manifest: Mapping[str, Any]) -> list[str]:
    """Danh sách lỗi (rỗng = khớp): thiếu file, sai kích thước/sha256, file thừa không có trong manifest."""
    root = Path(root)
    files: Mapping[str, Mapping[str, Any]] = manifest["files"]
    errors: list[str] = []
    for rel, info in files.items():
        path = root / rel
        if not path.is_file():
            errors.append(f"thiếu {rel}")
        elif path.stat().st_size != info["bytes"]:
            errors.append(f"sai kích thước {rel}: {path.stat().st_size} ≠ {info['bytes']}")
        elif sha256_file(path) != info["sha256"]:
            errors.append(f"sai sha256 {rel}")
    for rel in _listed(root):
        if rel != MANIFEST_FILE and rel not in files:
            errors.append(f"thừa {rel}")
    if manifest.get("code_sha256") != code_sha256(files):
        errors.append("code_sha256 không khớp danh sách file")
    return errors
