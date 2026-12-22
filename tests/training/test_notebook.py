"""Notebook Colab M5: không có output, code biên dịch được, gọi đúng hàm/thuộc tính có trong module training.

Không chạy được notebook ở máy local (cần Colab + T4); test này bắt lỗi cú pháp và lỗi gõ sai tên trước khi
mang lên Colab.
"""

from __future__ import annotations

import ast
import json
import re

import pytest

from core.config import PROJECT_ROOT
from training import bundle, export, runlog, sft_data
from training.train_config import EXPORT_NAMES, SFTConfig

NOTEBOOK = PROJECT_ROOT / "src" / "training" / "m5_sft_lora.ipynb"


@pytest.fixture(scope="module")
def nb():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _code_cells(nb) -> list[str]:
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _python(src: str) -> str:
    """Bỏ dòng lệnh shell/magic của IPython (`!pip ...`, `%cd`) để biên dịch phần Python."""
    return "\n".join("pass" if line.lstrip().startswith(("!", "%")) else line for line in src.splitlines())


def test_no_outputs_committed(nb):
    assert nb["nbformat"] == 4
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None


def test_colab_requests_t4(nb):
    assert nb["metadata"]["accelerator"] == "GPU"
    assert nb["metadata"]["colab"]["gpuType"] == "T4"


def test_code_cells_compile(nb):
    for i, src in enumerate(_code_cells(nb)):
        compile(_python(src), f"<cell {i}>", "exec")


def test_settings_default_to_dry_run(nb):
    settings = _code_cells(nb)[0]
    assert "THIẾT LẬP" in settings
    assert re.search(r"^DRY_RUN = True\b", settings, re.M)


def test_no_secrets(nb):
    text = NOTEBOOK.read_text(encoding="utf-8")
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", text)
    assert "userdata.get" not in text and "notebook_login" not in text and "token=" not in text


# Tên trong notebook → object thật mà nó trỏ tới.
ALIASES = {
    "sft_data": sft_data,
    "runlog": runlog,
    "m5_bundle": bundle,
    "m5_export": export,
    "CFG": SFTConfig(),
    "EXPORT_NAMES": EXPORT_NAMES,
}


def test_module_attributes_exist(nb):
    missing = set()
    for src in _code_cells(nb):
        for node in ast.walk(ast.parse(_python(src))):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in ALIASES:
                if not hasattr(ALIASES[node.value.id], node.attr):
                    missing.add(f"{node.value.id}.{node.attr}")
    assert not missing


def test_imported_names_exist(nb):
    """`from training.x import a, b` trong notebook phải trỏ tới tên có thật."""
    import importlib

    for src in _code_cells(nb):
        for node in ast.walk(ast.parse(_python(src))):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("training"):
                mod = importlib.import_module(node.module)
                for alias in node.names:
                    assert hasattr(mod, alias.name) or importlib.util.find_spec(f"{node.module}.{alias.name}"), \
                        f"{node.module}.{alias.name}"


# NotebookProgressCallback (Trainer tự dùng trên Jupyter/Colab) xoá tại chỗ các key này khỏi dict mà
# trainer.evaluate() trả về; chạy bằng script thường thì không. Đọc chúng từ trainer.state.log_history.
NOTEBOOK_POPPED = ("_runtime", "_samples_per_second", "_steps_per_second", "_model_preparation_time")


def test_evaluate_result_not_read_for_popped_keys(nb):
    bad = []
    for src in _code_cells(nb):
        tree = ast.parse(_python(src))
        names = {t.id for node in ast.walk(tree) if isinstance(node, ast.Assign)
                 and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                 and node.value.func.attr == "evaluate" for t in node.targets if isinstance(t, ast.Name)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in names \
                    and isinstance(node.slice, ast.Constant) and str(node.slice.value).endswith(NOTEBOOK_POPPED):
                bad.append(f"{node.value.id}[{node.slice.value!r}]")
    assert not bad
