"""Bundle M5: manifest sha256, phát hiện file thiếu/sửa/thừa; script đóng gói trên dữ liệu thật (nếu có)."""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile

import pytest

from core.config import PROJECT_ROOT, load_config
from data.store import dataset_dir
from training import bundle


def _make_tree(root, files: dict[str, str]):
    sources = {}
    for rel, text in files.items():
        p = root / "src" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        sources[rel] = p
    return sources


def _copy_to_bundle(sources, dest):
    for rel, src in sources.items():
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(src.read_bytes())


FILES = {"training/a.py": "x = 1\n", "data/vi_alpaca/train.jsonl": '{"id": "a"}\n', "results/r.json": "{}"}


def test_manifest_roundtrip(tmp_path):
    sources = _make_tree(tmp_path, FILES)
    m = bundle.build_manifest(sources, git_commit="abc")
    assert m["git_commit"] == "abc" and set(m["files"]) == set(FILES)
    dest = tmp_path / "bundle"
    _copy_to_bundle(sources, dest)
    (dest / bundle.MANIFEST_FILE).write_text(json.dumps(m), encoding="utf-8")
    (dest / "training" / "__pycache__").mkdir()
    (dest / "training" / "__pycache__" / "a.pyc").write_bytes(b"x")  # bỏ qua __pycache__
    assert bundle.verify_manifest(dest, m) == []


def test_verify_detects_changed_missing_extra(tmp_path):
    sources = _make_tree(tmp_path, FILES)
    m = bundle.build_manifest(sources)
    dest = tmp_path / "bundle"
    _copy_to_bundle(sources, dest)
    (dest / "training" / "a.py").write_text("x = 2\n", encoding="utf-8")  # cùng kích thước, khác nội dung
    (dest / "results" / "r.json").unlink()
    (dest / "data" / "vi_alpaca" / "test.jsonl").write_text("{}", encoding="utf-8")
    errors = bundle.verify_manifest(dest, m)
    assert any("sha256 training/a.py" in e for e in errors)
    assert any("thiếu results/r.json" in e for e in errors)
    assert any("thừa data/vi_alpaca/test.jsonl" in e for e in errors)


def test_code_sha256_ignores_data(tmp_path):
    a = bundle.build_manifest(_make_tree(tmp_path / "a", FILES))
    b = bundle.build_manifest(_make_tree(tmp_path / "b", {**FILES, "data/vi_alpaca/train.jsonl": "khác\n"}))
    c = bundle.build_manifest(_make_tree(tmp_path / "c", {**FILES, "training/a.py": "x = 3\n"}))
    assert a["code_sha256"] == b["code_sha256"] != c["code_sha256"]


# ---------------------------------------------------------------- script trên dữ liệu thật


@pytest.mark.data
def test_make_bundle_script(tmp_path, monkeypatch):
    if not (dataset_dir("vi_alpaca", load_config()) / "train.jsonl").exists():
        pytest.skip("chưa có data/processed/vi_alpaca")
    spec = importlib.util.spec_from_file_location("m5_make_bundle", PROJECT_ROOT / "scripts" / "m5_make_bundle.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "m5_bundle.zip"
    monkeypatch.setattr(sys, "argv", ["m5_make_bundle.py", "--allow-dirty", "--out", str(out)])
    assert mod.main() == 0

    with zipfile.ZipFile(out) as z:
        names = set(z.namelist())
        z.extractall(tmp_path / "x")
    root = tmp_path / "x" / bundle.BUNDLE_ROOT
    manifest = json.loads((root / bundle.MANIFEST_FILE).read_text(encoding="utf-8"))
    assert bundle.verify_manifest(root, manifest) == []
    assert f"{bundle.BUNDLE_ROOT}/data/vi_alpaca/train.jsonl" in names
    assert not any("test.jsonl" in n for n in names)  # test không lên Colab
    assert {"training/sft_data.py", "training/train_config.py", "training/bundle.py"} <= set(manifest["files"])
    assert len(manifest["git_commit"]) == 40
