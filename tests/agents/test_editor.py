import pytest

from agents.common import REFUSAL_TEXT
from agents.editor import Editor, all_sentences_unsupported, format_issues
from core.llm import FakeLLM
from core.schemas import Critique, CritiqueIssue, Draft, Query

META_KEYS = ("skipped", "template", "prompt", "params", "llm", "raw_output", "budget", "refused", "fallback",
             "changed", "lost_citations", "rule")

DRAFT = Draft(query_id="q1", text="Đồng hồ cát có từ thế kỷ 14 [1]. Nó được phát minh ở Ai Cập [2].",
              passage_ids=["p-a", "p-b"], round=0)
BAD = CritiqueIssue(type="unsupported_claim", description="Câu (2) nêu thông tin không có trong tài liệu.",
                    severity="high", span="Nó được phát minh ở Ai Cập [2].")
MISSING = CritiqueIssue(type="missing_info", severity="medium",
                        description="Bản nháp bỏ sót thông tin ở tài liệu [3]: «Nhật ký tàu châu Âu ghi lại...»")


def _critique(*issues, needs_revision=True):
    return Critique(query_id="q1", round=0, issues=list(issues), needs_revision=needs_revision)


def test_no_revision_returns_same_draft_without_llm(cfg, query, passages, logger, logged):
    llm = FakeLLM()
    out = Editor(llm, logger=logger, cfg=cfg).run(query, passages, DRAFT, _critique())
    assert out is DRAFT and llm.calls == []
    rec = logged(logger, "editor", "skipped")
    assert rec["meta"]["skipped"] is True
    assert rec["output"] == DRAFT.model_dump(mode="json")


def test_low_issue_only_is_not_revised(cfg, query, passages):
    low = CritiqueIssue(type="language", description="lỗi nhỏ", severity="low", span="Đồng hồ cát có từ thế kỷ 14 [1].")
    llm = FakeLLM()
    out = Editor(llm, cfg=cfg).run(query, passages, DRAFT, _critique(low, needs_revision=False))
    assert out is DRAFT and llm.calls == []


def test_prompt_contains_draft_issues_and_passages(cfg, query, passages):
    llm = FakeLLM(responses=["Đồng hồ cát có từ thế kỷ 14 [1]. Nó dùng để đo tốc độ tàu [3]."])
    Editor(llm, cfg=cfg).run(query, passages, DRAFT, _critique(BAD, MISSING))
    prompt, params = llm.calls[0]
    assert f"Bản nháp:\n{DRAFT.text}" in prompt
    assert "1. unsupported_claim (mức high): Câu (2) nêu thông tin không có trong tài liệu." in prompt
    assert "   Câu bị lỗi: «Nó được phát minh ở Ai Cập [2].»" in prompt
    assert "2. missing_info (mức medium): Bản nháp bỏ sót thông tin ở tài liệu [3]" in prompt
    assert prompt.index("[1] Việc sử dụng") < prompt.index("[3] Nhật ký")
    assert REFUSAL_TEXT in params["system"]
    assert params["temperature"] == 0.2 and params["max_tokens"] == 512 and "format" not in params


def test_revision_increments_round_and_maps_citations(cfg, query, passages, logger, logged):
    raw = "Đồng hồ cát có từ thế kỷ 14 [1]. Nó dùng để đo tốc độ tàu [3][9]."
    out = Editor(FakeLLM(responses=[raw]), logger=logger, cfg=cfg).run(query, passages, DRAFT, _critique(BAD, MISSING))
    assert out.round == 1 and out.query_id == "q1"
    assert out.text == "Đồng hồ cát có từ thế kỷ 14 [1]. Nó dùng để đo tốc độ tàu [3]."
    assert out.passage_ids == ["p-a", "p-c"]
    rec = logged(logger, "editor", *META_KEYS, "invalid_citations")
    assert rec["meta"]["skipped"] is False and rec["meta"]["changed"] is True
    assert rec["meta"]["invalid_citations"] == [9]
    assert rec["meta"]["template"]["name"] == "editor"
    assert rec["input"]["critique"]["issues"][0]["type"] == "unsupported_claim"


def test_over_refusal_fixed(cfg, query, passages):
    draft = Draft(query_id="q1", text=REFUSAL_TEXT)
    issue = CritiqueIssue(type="over_refusal", severity="high", span=REFUSAL_TEXT,
                          description="Tài liệu [1] có thông tin trả lời câu hỏi: «...»")
    out = Editor(FakeLLM(responses=["Đồng hồ cát được dùng trên biển từ thế kỷ 14 [1]."]), cfg=cfg).run(
        query, passages, draft, _critique(issue))
    assert out.passage_ids == ["p-a"] and out.round == 1


def test_editor_refusal_normalized(cfg, query, passages, logger, logged):
    out = Editor(FakeLLM(responses=["Không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này [2]."]),
                 logger=logger, cfg=cfg).run(query, passages, DRAFT, _critique(BAD))
    assert out.text == REFUSAL_TEXT and out.passage_ids == []
    assert logged(logger, "editor")["meta"]["refused"] is True


def test_all_sentences_unsupported_becomes_refusal_without_llm(cfg, query, passages, logger, logged):
    draft = Draft(query_id="q1", text="Nó được phát minh ở Ai Cập [2].", passage_ids=["p-b"])
    llm = FakeLLM()
    out = Editor(llm, logger=logger, cfg=cfg).run(query, passages, draft, _critique(BAD))
    assert llm.calls == []
    assert out == Draft(query_id="q1", text=REFUSAL_TEXT, passage_ids=[], round=1)
    meta = logged(logger, "editor", "rule", "refused")["meta"]
    assert meta["rule"] == "all_sentences_unsupported" and meta["refused"] is True


def test_all_sentences_unsupported_helper():
    assert not all_sentences_unsupported(DRAFT, _critique(BAD))  # câu 1 không bị gắn lỗi
    one = Draft(query_id="q1", text="Nó được phát minh ở Ai Cập [2].")
    assert all_sentences_unsupported(one, _critique(BAD))
    assert not all_sentences_unsupported(one, _critique(MISSING))
    assert not all_sentences_unsupported(Draft(query_id="q1", text=REFUSAL_TEXT), _critique(BAD))


@pytest.mark.parametrize("raw", ["", "  [1] "])
def test_empty_output_keeps_old_text(cfg, query, passages, logger, logged, raw):
    out = Editor(FakeLLM(responses=[raw]), logger=logger, cfg=cfg).run(query, passages, DRAFT, _critique(BAD))
    assert out.text == DRAFT.text and out.passage_ids == DRAFT.passage_ids and out.round == 1
    meta = logged(logger, "editor", *META_KEYS)["meta"]
    assert meta["fallback"] == "keep_draft" and meta["changed"] is False and meta["refused"] is False


def test_lost_citations_flagged(cfg, query, passages):
    e = Editor(FakeLLM(responses=["Đồng hồ cát có từ thế kỷ 14."]), cfg=cfg)
    out = e.run(query, passages, DRAFT, _critique(BAD))
    assert out.passage_ids == [] and e.last_meta["lost_citations"] is True


def test_query_id_mismatch_raises(cfg, query, passages):
    with pytest.raises(ValueError, match="query_id"):
        Editor(FakeLLM(), cfg=cfg).run(query, passages, DRAFT.model_copy(update={"query_id": "khác"}), _critique(BAD))


def test_format_issues_without_span():
    assert format_issues([MISSING]) == f"1. missing_info (mức medium): {MISSING.description}"


@pytest.mark.ollama
def test_editor_real_ollama(cfg, ollama_llm, passages, logger, logged):
    q = Query(id="q1", text="Đồng hồ cát được dùng trên biển từ thế kỷ nào?")
    out = Editor(ollama_llm, logger=logger, cfg=cfg).run(q, passages, DRAFT, _critique(BAD))
    meta = logged(logger, "editor", *META_KEYS)["meta"]
    assert out.round == 1 and out.text.strip()
    assert set(out.passage_ids) <= {p.id for p in passages}
    assert meta["llm"]["prompt_tokens"] <= meta["budget"]["prompt_tokens_est"]
