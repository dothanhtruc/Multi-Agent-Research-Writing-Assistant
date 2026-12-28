"""Notebook Colab M6c: dùng lại các kiểm tra của notebook M5 (không output, biên dịch được, tên hàm có thật)."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

from core.config import PROJECT_ROOT
from training import bundle, export
from training.rag_sft.config import RAG_EXPORT_NAMES, RagSFTConfig

_spec = importlib.util.spec_from_file_location("m5_notebook_checks", Path(__file__).with_name("test_notebook.py"))
m5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m5)

NOTEBOOK = PROJECT_ROOT / "src" / "training" / "m6c_rag_sft.ipynb"


@pytest.fixture(scope="module")
def nb():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


@pytest.mark.parametrize("check", [
    m5.test_no_outputs_committed, m5.test_colab_requests_t4, m5.test_code_cells_compile,
    m5.test_settings_default_to_dry_run, m5.test_module_attributes_exist, m5.test_imported_names_exist,
    m5.test_evaluate_result_not_read_for_popped_keys], ids=lambda f: f.__name__)
def test_same_checks_as_m5(nb, check, monkeypatch):
    monkeypatch.setattr(m5, "ALIASES", {**m5.ALIASES, "tr_bundle": bundle, "tr_export": export, "CFG": RagSFTConfig(),
                                        "RAG_EXPORT_NAMES": RAG_EXPORT_NAMES})
    check(nb)


def test_no_secrets():
    text = NOTEBOOK.read_text(encoding="utf-8")
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", text) and "notebook_login" not in text and "token=" not in text


def test_does_not_touch_m5_artifacts(nb):
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "multiagent_m6c" in code
    assert not re.search(r"multiagent_m5|m5_bundle|m5_train_config|vi_alpaca|(?<!RAG_)EXPORT_NAMES|EXPORT_BASE", code)


def test_same_libraries_and_training_loop_as_m5(nb):
    """Ô cài thư viện, kiểm GPU và vòng train giống hệt M5 (đã chạy thật trên T4)."""
    old = json.loads(m5.NOTEBOOK.read_text(encoding="utf-8"))
    src = {c["id"].split("-")[1]: "".join(c["source"]) for c in old["cells"]}
    new = {c["id"].split("-")[1]: "".join(c["source"]) for c in nb["cells"]}
    assert all(src[i] == new[i] for i in ("04", "05", "13"))
