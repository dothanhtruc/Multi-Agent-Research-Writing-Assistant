"""M6c: đóng gói bundle để tải lên Google Drive cho notebook Colab (src/training/m6c_rag_sft.ipynb).

    python scripts/m6c_make_bundle.py                 # → outputs/m6c/m6c_bundle.zip (+ m6c_bundle.manifest.json)
    python scripts/m6c_make_bundle.py --version 2     # bản dữ liệu 2 → outputs/m6c/m6c_v2_bundle.zip
    python scripts/m6c_make_bundle.py --allow-dirty   # cho phép code/kết quả chưa commit (chỉ để thử)

Như bundle M5 (training/bundle.py: manifest ghi commit git + sha256 từng file, notebook kiểm trước khi dùng), khác ở dữ
liệu: data/rag_sft/{train,holdout}.jsonl + meta.json. Không đưa lên Colab: câu hỏi/ngữ cảnh của bộ dev/test, và code
dựng dữ liệu (rag_sft/build, targets, review), vì phần đó cần các module chỉ có ở máy local.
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
from training.rag_sft.config import BUNDLE_ROOT, DATA_SUBDIR, FINGERPRINT_FILE, SPLITS, TOKEN_STATS_FILE, VERSIONS

OUT_DIR = PROJECT_ROOT / "outputs" / "m6c"
RESULTS = PROJECT_ROOT / "docs" / "results"
COLAB_MODULES = ("__init__.py", "config.py")
TRACKED = ("src/training", "scripts/m6c_build_data.py", "scripts/m6c_make_bundle.py",
           "docs/results/m6c_v2_expert_answers.jsonl",
           *(f"docs/results/{f}" for v in VERSIONS.values() for f in (v.fingerprint, v.token_stats)))


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=PROJECT_ROOT, check=True, capture_output=True, text=True,
                          encoding="utf-8").stdout.strip()


def collect_sources(version: int = 1) -> dict[str, Path]:
    """Đường dẫn trong bundle → file nguồn."""
    files = VERSIONS[version]
    code = PROJECT_ROOT / "src" / "training"
    sources = {f"{bundle.CODE_DIR}{py.name}": py for py in sorted(code.glob("*.py"))}
    sources |= {f"{bundle.CODE_DIR}rag_sft/{name}": code / "rag_sft" / name for name in COLAB_MODULES}
    data_dir = dataset_dir(files.dataset, load_config())
    sources |= {f"{DATA_SUBDIR}/{name}": data_dir / name for name in (*(f"{s}.jsonl" for s in SPLITS), META_FILE)}
    sources |= {f"results/{FINGERPRINT_FILE}": RESULTS / files.fingerprint,
                f"results/{TOKEN_STATS_FILE}": RESULTS / files.token_stats}
    missing = [str(p) for p in sources.values() if not p.is_file()]
    if missing:
        raise SystemExit(f"thiếu file: {missing}\nDựng dữ liệu bằng scripts/m6c_build_data.py")
    return sources


def check_data(sources: dict[str, Path]) -> None:
    fp = json.loads(sources[f"results/{FINGERPRINT_FILE}"].read_text(encoding="utf-8"))
    meta = json.loads(sources[f"{DATA_SUBDIR}/{META_FILE}"].read_text(encoding="utf-8"))
    if {k: v for k, v in fp.items() if k != "splits"} != meta:
        raise SystemExit(f"meta.json khác {FINGERPRINT_FILE}")
    for split in SPLITS:
        recs = sft_data.read_jsonl(sources[f"{DATA_SUBDIR}/{split}.jsonl"])
        got = {"count": len(recs), "ids_sha256": sft_data.ids_sha256(r["id"] for r in recs),
               "records_sha256": sft_data.records_sha256(recs)}
        if got != fp["splits"][split]:
            raise SystemExit(f"{split}: dữ liệu khác {FINGERPRINT_FILE}\n  có {got}\n  cần {fp['splits'][split]}")
        print(f"{split}: {got['count']} mẫu, khớp fingerprint")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--allow-dirty", action="store_true", help="cho phép code/kết quả chưa commit")
    parser.add_argument("--version", type=int, choices=sorted(VERSIONS), default=1, help="bản dữ liệu (mặc định 1)")
    parser.add_argument("--out", type=Path, default=None, help="mặc định outputs/m6c/<tên bundle của bản>")
    args = parser.parse_args()
    args.out = args.out or OUT_DIR / VERSIONS[args.version].bundle
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    commit = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--", *TRACKED)
    if dirty and not args.allow_dirty:
        raise SystemExit(f"Có thay đổi chưa commit:\n{dirty}\nCommit trước (hoặc --allow-dirty để thử).")

    sources = collect_sources(args.version)
    check_data(sources)
    manifest = bundle.build_manifest(sources, git_commit=commit, git_branch=git("rev-parse", "--abbrev-ref", "HEAD"),
                                     git_dirty=bool(dirty), created=runlog.now_iso())
    text = json.dumps(manifest, ensure_ascii=False, indent=2)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for rel, src in sources.items():
            z.write(src, f"{BUNDLE_ROOT}/{rel}")
        z.writestr(f"{BUNDLE_ROOT}/{bundle.MANIFEST_FILE}", text)
    tmp.replace(args.out)
    args.out.with_name(args.out.stem + ".manifest.json").write_text(text, encoding="utf-8")

    print(f"→ {args.out} ({args.out.stat().st_size / 2**20:.1f} MB, sha256 {bundle.sha256_file(args.out)[:16]}…)")
    print(f"  commit {commit[:12]}{' (dirty)' if dirty else ''}, code_sha256 {manifest['code_sha256'][:12]}, {len(sources)} file")
    print(f"Tải file này lên Google Drive: MyDrive/multiagent_m6c/{VERSIONS[args.version].bundle} (ghi đè bản cũ).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
