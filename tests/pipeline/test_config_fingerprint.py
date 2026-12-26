"""Mã hash config sau khi thêm agents.writer.template (M6b): run cũ giữ nguyên mã, prompt mới có trong mã."""

import hashlib
import json

from agents.prompts import PromptTemplate
from core.config import load_config
from pipeline import result as rs
from pipeline.result import config_fingerprint


def fp(**writer):
    return config_fingerprint(load_config(overrides={"agents": {"writer": writer}, "llm": {"backend": "ollama"}}))


def test_default_template_keeps_old_hash():
    """Đúng cách tính trước M6b: model_dump không có trường template."""
    cfg = load_config()
    data = cfg.model_dump(mode="json", exclude={"paths"})
    assert data["agents"]["writer"].pop("template") == "writer"
    old = hashlib.sha1(json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
    assert config_fingerprint(cfg) == old == fp(template="writer")
    # mã của full (config mặc định) trong docs/results và outputs/runs/m6-full-r1
    assert cfg.model_dump()["agents"]["writer"]["template"] == "writer"  # không sửa cfg gốc


def test_other_template_changes_hash():
    assert len({fp(), fp(template="writer_v5"), fp(template="writer_v6")}) == 3


def test_prompt_content_is_part_of_hash(monkeypatch):
    before = fp(template="writer_v5")
    real = rs.load_template

    def edited(name):
        t = real(name)
        return PromptTemplate(t.name, t.version, t.vars, t.system, t.user, sha1="khac")

    monkeypatch.setattr(rs, "load_template", edited)
    assert fp(template="writer_v5") != before
    assert fp() == config_fingerprint(load_config())  # mặc định: không đụng tới file prompt
