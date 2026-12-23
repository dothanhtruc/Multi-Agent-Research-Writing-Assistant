"""M5: đóng gói bundle để tải lên Google Drive cho notebook Colab (src/training/m5_sft_lora.ipynb).

    python scripts/m5_make_bundle.py                 # → outputs/m5/m5_bundle.zip (+ m5_bundle.manifest.json)
    python scripts/m5_make_bundle.py --allow-dirty   # cho phép code/kết quả M5 chưa commit (chỉ để thử)

Bundle gồm code src/training, split train/val của vi-alpaca (không có test), meta.json và hai file đối chiếu
docs/results/m5_data_fingerprint.json, m5_token_stats.json. Manifest ghi commit git và sha256 từng file;
notebook kiểm tra manifest trước khi dùng và ghi commit vào m5_train_config.json.

Trước khi đóng gói, script đối chiếu dữ liệu với m5_data_fingerprint.json; lệch thì dừng
(chạy lại scripts/m5_data_stats.py nếu dữ liệu M1 được dựng lại có chủ đích).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

from core.config import PROJECT_ROOT, load_config
from data.store import META_FILE, dataset_dir
from training import bundle, runlog, sft_data

OUT_DIR = PROJECT_ROOT / "outputs" / "m5"
RESULTS = PROJECT_ROOT / "docs" / "results"
RESULT_FILES = ("m5_data_fingerprint.json", "m5_token_stats.json")
TRACKED = ("src/training", *(f"docs/results/{f}" for f in RESULT_FILES))


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=PROJECT_ROOT, check=True, capture_output=True, text=True).stdout.strip()


def collect_sources() -> dict[str, Path]:
    """Đường dẫn trong bundle → file nguồn."""
    sources: dict[str, Path] = {}
    for py in sorted((PROJECT_ROOT / "src" / "training").glob("*.py")):
        sources[f"{bundle.CODE_DIR}{py.name}"] = py
    data_dir = dataset_dir("vi_alpaca", load_config())
    for name in ("train.jsonl", "val.jsonl", META_FILE):
        sources[f"data/vi_alpaca/{name}"] = data_dir / name
    for name in RESULT_FILES:
        sources[f"results/{name}"] = RESULTS / name
    missing = [str(p) for p in sources.values() if not p.is_file()]
    if missing:
        raise SystemExit(f"thiếu file: {missing}")
    return sources


def check_data(sources: dict[str, Path]) -> None:
    fp = json.loads(sources["results/m5_data_fingerprint.json"].read_text(encoding="utf-8"))
    meta = json.loads(sources["data/vi_alpaca/meta.json"].read_text(encoding="utf-8"))
    for split in ("train", "val"):
        recs = sft_data.read_jsonl(sources[f"data/vi_alpaca/{split}.jsonl"])
        got = {
            "count": len(recs),
            "ids_sha256": sft_data.ids_sha256(r["id"] for r in recs),
            "records_sha256": sft_data.records_sha256(recs),
        }
        want = {k: fp["splits"][split][k] for k in got}
        if got != want or got["count"] != meta["counts"][split]:
            raise SystemExit(f"{split}: dữ liệu khác m5_data_fingerprint.json/meta.json\n  có {got}\n  cần {want}")
        print(f"{split}: {got['count']} dòng, khớp fingerprint")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--allow-dirty", action="store_true", help="cho phép code/kết quả M5 chưa commit")
    parser.add_argument("--out", type=Path, default=OUT_DIR / "m5_bundle.zip")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    commit = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--", *TRACKED)
    if dirty and not args.allow_dirty:
        raise SystemExit(f"Có thay đổi chưa commit trong code/kết quả M5:\n{dirty}\nCommit trước (hoặc --allow-dirty).")

    sources = collect_sources()
    check_data(sources)
    manifest = bundle.build_manifest(
        sources,
        git_commit=commit,
        git_branch=git("rev-parse", "--abbrev-ref", "HEAD"),
        git_dirty=bool(dirty),
        created=runlog.now_iso(),
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for rel, src in sources.items():
            z.write(src, f"{bundle.BUNDLE_ROOT}/{rel}")
        z.writestr(f"{bundle.BUNDLE_ROOT}/{bundle.MANIFEST_FILE}", json.dumps(manifest, ensure_ascii=False, indent=2))
    tmp.replace(args.out)
    manifest_copy = args.out.with_name(args.out.stem + ".manifest.json")
    manifest_copy.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    size_mb = args.out.stat().st_size / 2**20
    print(f"→ {args.out} ({size_mb:.1f} MB, sha256 {bundle.sha256_file(args.out)[:16]}…)")
    print(f"  commit {commit[:12]}{' (dirty)' if dirty else ''}, code_sha256 {manifest['code_sha256'][:12]}, {len(sources)} file")
    print("Tải file này lên Google Drive: MyDrive/multiagent_m5/m5_bundle.zip (ghi đè bản cũ).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
