"""Kiểm tra tensor khi merge (M5): đọc header safetensors, so tên/shape với base."""

from __future__ import annotations

import json
import struct

import pytest

from training import export


def _write_safetensors(path, tensors: dict[str, tuple[str, list[int]]]):
    """File safetensors tối thiểu: header JSON + dữ liệu 0 (chỉ cần header cho test)."""
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    sizes = {"F16": 2, "BF16": 2, "F32": 4}
    for name, (dtype, shape) in tensors.items():
        n = sizes[dtype]
        for d in shape:
            n *= d
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + n]}
        offset += n
    blob = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"\0" * offset)


BASE = {"model.embed_tokens.weight": ("BF16", [8, 4]), "model.layers.0.mlp.up_proj.weight": ("BF16", [6, 4])}


def test_header_and_shapes(tmp_path):
    _write_safetensors(tmp_path / "model.safetensors", BASE)
    assert set(export.safetensors_header(tmp_path / "model.safetensors")) == set(BASE)
    shapes = export.safetensors_shapes(tmp_path)
    assert shapes["model.embed_tokens.weight"] == ("BF16", (8, 4))


def test_compare_ignores_dtype_but_catches_names_and_shapes(tmp_path):
    base, ok, bad = tmp_path / "base", tmp_path / "ok", tmp_path / "bad"
    for d in (base, ok, bad):
        d.mkdir()
    _write_safetensors(base / "model-00001-of-00002.safetensors", {"model.embed_tokens.weight": ("BF16", [8, 4])})
    _write_safetensors(base / "model-00002-of-00002.safetensors", {"model.layers.0.mlp.up_proj.weight": ("BF16", [6, 4])})
    _write_safetensors(ok / "model.safetensors", {k: ("F16", s) for k, (_, s) in BASE.items()})
    _write_safetensors(bad / "model.safetensors", {
        "model.embed_tokens.weight": ("F16", [8, 5]),
        "model.layers.0.mlp.up_proj.lora_A.weight": ("F32", [2, 4]),
    })
    assert export.compare_with_base(ok, base) == []
    errors = export.compare_with_base(bad, base)
    assert any(e.startswith("thiếu model.layers.0.mlp.up_proj.weight") for e in errors)
    assert any(e.startswith("thừa model.layers.0.mlp.up_proj.lora_A.weight") for e in errors)
    assert any(e.startswith("sai shape model.embed_tokens.weight") for e in errors)


def test_duplicate_tensor_across_files(tmp_path):
    _write_safetensors(tmp_path / "a.safetensors", {"w": ("F16", [1])})
    _write_safetensors(tmp_path / "b.safetensors", {"w": ("F16", [1])})
    with pytest.raises(ValueError):
        export.safetensors_shapes(tmp_path)


def test_no_safetensors(tmp_path):
    with pytest.raises(FileNotFoundError):
        export.safetensors_shapes(tmp_path)


def test_real_safetensors_reader_agrees(tmp_path):
    """Đối chiếu với thư viện safetensors (nếu có) để chắc định dạng header đọc đúng."""
    st = pytest.importorskip("safetensors.torch")
    torch = pytest.importorskip("torch")
    st.save_file({"a": torch.zeros(3, 2, dtype=torch.float16), "b": torch.zeros(4, dtype=torch.bfloat16)}, str(tmp_path / "m.safetensors"))
    assert export.safetensors_shapes(tmp_path) == {"a": ("F16", (3, 2)), "b": ("BF16", (4,))}
