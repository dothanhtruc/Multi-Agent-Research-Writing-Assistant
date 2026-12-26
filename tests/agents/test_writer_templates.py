"""Chọn phiên bản prompt Writer bằng agents.writer.template (M6b, docs mục 11.2)."""

import hashlib

import pytest

from agents.common import REFUSAL_TEXT, normalize_for_match
from agents.prompts import PROMPTS_DIR, TemplateError, load_template
from agents.writer import Writer
from core.config import load_config
from core.llm import FakeLLM

NEW = ("writer_v5", "writer_v6", "writer_v7", "writer_v8")
FEWSHOT_IDS = ("expert-00109", "viQuAD-00918")
# sha1 (12 ký tự) của prompt đã dùng ở M3–M6: sửa nội dung là kết quả cũ không tái lập được nữa.
FROZEN = {"writer": "33ec05517bc1"}


def cfg_with(template: str):
    return load_config(overrides={"agents": {"writer": {"template": template}}})


def test_default_is_writer_v4(query, passages):
    llm = FakeLLM(responses=["Từ thế kỷ 14 [1]."])
    w = Writer(llm, cfg=load_config())
    w.run(query, passages)
    assert w.last_meta["template"] == {"name": "writer", "version": "4", "sha1": FROZEN["writer"]}


@pytest.mark.parametrize("name", NEW)
def test_new_template_is_used(name, query, passages):
    llm = FakeLLM(responses=["Từ thế kỷ 14 [1]."])
    w = Writer(llm, cfg=cfg_with(name))
    draft = w.run(query, passages)
    assert draft.passage_ids == ["p-a"]
    assert w.last_meta["template"]["name"] == name
    system = llm.calls[0][1]["system"]
    assert system.startswith("Bạn là trợ lý nghiên cứu.") and REFUSAL_TEXT in system
    # phần user giống v4: chỉ khác hướng dẫn, cách đưa tài liệu và câu hỏi không đổi
    assert load_template(name).user == load_template("writer").user


def test_bad_template_fails_at_construction():
    with pytest.raises(TemplateError, match="khong_co"):
        Writer(FakeLLM(), cfg=cfg_with("khong_co"))
    with pytest.raises(TemplateError, match="biến"):
        Writer(FakeLLM(), cfg=cfg_with("planner"))


def test_v7_combines_v5_and_v6():
    lines = {n: set(load_template(n).system.splitlines()) for n in ("writer", *NEW)}
    added = (lines["writer_v5"] | lines["writer_v6"]) - lines["writer"]
    assert added <= lines["writer_v7"] <= lines["writer_v8"]


def test_old_writer_prompt_unchanged():
    text = (PROMPTS_DIR / "writer.txt").read_text(encoding="utf-8")
    assert hashlib.sha1(text.encode("utf-8")).hexdigest()[:12] == FROZEN["writer"]


@pytest.mark.data
def test_fewshot_examples_come_from_train_and_do_not_leak():
    """Ví dụ của writer_v8 là nguyên văn passages của train và không đoạn nào có trong ngữ cảnh dev/test."""
    from data import load_vietnamese_rag
    from data.store import dataset_dir
    from eval.eval_set import load_eval_set
    from eval.layout import layout

    cfg = load_config()
    if not (dataset_dir("vietnamese_rag", cfg) / "train.jsonl").is_file():
        pytest.skip("chưa có data/processed/vietnamese_rag")
    system = load_template("writer_v8").system
    recs = {r.id: r for r in load_vietnamese_rag("train", cfg=cfg) if r.id in FEWSHOT_IDS}
    assert set(recs) == set(FEWSHOT_IDS)
    used = []
    for r in recs.values():
        assert f"Câu hỏi: {r.question}" in system
        used += [p.text.strip() for p in r.passages if p.text.strip() in system]
    assert len(used) == 4  # 3 claim của expert + đoạn về kiến
    texts = {normalize_for_match(t) for t in used}
    for split, name in (("val", "dev"), ("test", "test")):
        ids = {i for it in load_eval_set(layout(name, cfg).eval_set)[1] for i in it.passage_ids}
        ctx = {normalize_for_match(p.text) for r in load_vietnamese_rag(split, cfg=cfg) for p in r.passages
               if p.id in ids}
        assert ctx and not texts & ctx
