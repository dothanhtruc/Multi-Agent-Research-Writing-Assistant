import json

import pytest

from agents.common import REFUSAL_TEXT
from agents.critic import REFUSAL_SCHEMA, Critic, answer_schema
from core.llm import FakeLLM
from core.schemas import ISSUE_TYPE_DESCRIPTIONS, Critique, Draft, Query

META_KEYS = ("mode", "template", "prompt", "params", "llm", "raw_output", "budget",
             "parse_error", "fallback", "n_issues", "needs_revision")

DRAFT_2 = Draft(query_id="q1", text="Việc sử dụng đồng hồ cát ở biển được thấy từ thế kỷ 14 [1]. Nó được phát minh ở Ai Cập [2].", round=1)


def _answer(*verdicts, missing=()):
    return json.dumps({
        "sentences": [{"id": i, "evidence": ev, "verdict": v} for i, (v, ev) in enumerate(verdicts, start=1)],
        "missing": [{"evidence": m} for m in missing],
    }, ensure_ascii=False)


def _refusal(found, evidence="", passage=0):
    return json.dumps({"evidence": evidence, "passage": passage, "answer_found": found}, ensure_ascii=False)


EV_A = "Việc sử dụng đồng hồ cát ở biển được thấy từ thế kỷ 14."
EV_C = "Nhật ký tàu châu Âu ghi lại việc dùng đồng hồ cát để đo tốc độ tàu."


# ---------------------------------------------------------------- chế độ answer


def test_answer_mode_prompt_and_schema(cfg, query, passages):
    llm = FakeLLM(responses=[_answer(("supported", EV_A), ("supported", ""))])
    Critic(llm, cfg=cfg).run(query, passages, DRAFT_2)
    prompt, params = llm.calls[0]
    assert "(1) Việc sử dụng đồng hồ cát ở biển được thấy từ thế kỷ 14 [1]." in prompt
    assert "(2) Nó được phát minh ở Ai Cập [2]." in prompt
    assert "[3] Nhật ký tàu" in prompt
    for t in ("unsupported_claim", "contradiction", "irrelevant", "language"):
        assert f"- {t}: {ISSUE_TYPE_DESCRIPTIONS[t]}" in params["system"]
    assert ISSUE_TYPE_DESCRIPTIONS["missing_info"] in params["system"]
    assert "over_refusal" not in params["system"]
    assert params["format"] == answer_schema(2)
    assert params["format"]["properties"]["sentences"]["minItems"] == 2
    assert params["temperature"] == 0.0 and params["max_tokens"] == 768


def test_all_supported_no_issues(cfg, query, passages, logger, logged):
    raw = _answer(("supported", EV_A), ("supported", "[2] Đồng hồ mặt trời là dụng cụ đo thời gian cổ nhất."))
    c = Critic(FakeLLM(responses=[raw]), logger=logger, cfg=cfg).run(query, passages, DRAFT_2)
    assert c == Critique(query_id="q1", round=1, issues=[], needs_revision=False)
    rec = logged(logger, "critic", *META_KEYS, "verdicts", "dropped")
    assert rec["meta"]["mode"] == "answer" and rec["meta"]["template"]["name"] == "critic"
    assert rec["meta"]["verdicts"] == [{"sentence": 1, "verdict": "supported", "evidence_passage": 1},
                                       {"sentence": 2, "verdict": "supported", "evidence_passage": 2}]
    assert rec["input"]["draft"]["text"] == DRAFT_2.text


def test_unsupported_claim_span_is_draft_sentence(cfg, query, passages):
    raw = _answer(("supported", EV_A), ("unsupported_claim", ""))
    c = Critic(FakeLLM(responses=[raw]), cfg=cfg).run(query, passages, DRAFT_2)
    (issue,) = c.issues
    assert issue.type == "unsupported_claim" and issue.severity == "high"
    assert issue.span == "Nó được phát minh ở Ai Cập [2]."
    assert issue.description.startswith("Câu (2) nêu thông tin không có trong tài liệu.")
    assert c.needs_revision is True and c.round == 1


def test_unsupported_claim_with_evidence_quotes_passage(cfg, query, passages):
    raw = _answer(("supported", EV_A), ("unsupported_claim", "[3] " + EV_C))
    (issue,) = Critic(FakeLLM(responses=[raw]), cfg=cfg).run(query, passages, DRAFT_2).issues
    assert f"Tài liệu [3] chỉ nói: «{EV_C}»" in issue.description  # bỏ tiền tố "[3] " model chép theo


def test_contradiction_needs_real_evidence(cfg, query, passages, logger):
    critic = Critic(FakeLLM(responses=[
        _answer(("contradiction", "Đồng hồ cát được phát minh ở Hy Lạp."), ("supported", "")),  # evidence bịa
        _answer(("contradiction", EV_A), ("supported", "")),                                     # câu trùng evidence
        _answer(("supported", EV_A), ("contradiction", EV_C)),
    ]), logger=logger, cfg=cfg)
    assert critic.run(query, passages, DRAFT_2).issues == []
    assert "thiếu evidence" in critic.last_meta["dropped"][0]["reason"]
    assert critic.run(query, passages, DRAFT_2).issues == []
    assert "không mâu thuẫn" in critic.last_meta["dropped"][0]["reason"]
    (issue,) = critic.run(query, passages, DRAFT_2).issues
    assert issue.type == "contradiction" and "tài liệu [3]" in issue.description


def test_missing_info_rules(cfg, query, passages):
    critic = Critic(FakeLLM(responses=[
        _answer(("supported", EV_A), ("supported", ""), missing=[EV_C]),
        _answer(("supported", EV_A), ("supported", ""), missing=[EV_A]),                # đã có trong bản nháp
        _answer(("supported", EV_A), ("supported", ""), missing=["Đồng hồ cát rất đẹp và quý."]),  # không có thật
    ]), cfg=cfg)
    (issue,) = critic.run(query, passages, DRAFT_2).issues
    assert issue.type == "missing_info" and issue.severity == "medium" and issue.span is None
    assert critic.run(query, passages, DRAFT_2).issues == []
    assert critic.last_meta["dropped"][0]["reason"] == "thông tin của evidence đã có trong bản nháp"
    assert critic.run(query, passages, DRAFT_2).issues == []
    assert critic.last_meta["dropped"][0]["reason"] == "evidence không có thật trong tài liệu"


def test_low_severity_only_does_not_need_revision(cfg, query, passages):
    raw = _answer(("supported", EV_A), ("language", ""))
    c = Critic(FakeLLM(responses=[raw]), cfg=cfg).run(query, passages, DRAFT_2)
    assert [i.severity for i in c.issues] == ["low"] and c.needs_revision is False


def test_issues_sorted_and_capped(cfg, query, passages):
    from core.config import load_config

    cfg2 = load_config(overrides={"agents": {"critic": {"max_issues": 2}}})
    draft = Draft(query_id="q1", text="Câu một sai ngữ pháp. Câu hai lạc đề hẳn. Câu ba bịa hoàn toàn.")
    raw = _answer(("language", ""), ("irrelevant", ""), ("unsupported_claim", ""))
    critic = Critic(FakeLLM(responses=[raw]), cfg=cfg2)
    c = critic.run(query, passages, draft)
    assert [i.type for i in c.issues] == ["unsupported_claim", "irrelevant"]
    assert critic.last_meta["dropped"][-1]["reason"] == "quá max_issues"


def test_invalid_verdict_item_dropped(cfg, query, passages):
    raw = json.dumps({"sentences": [{"id": 1, "evidence": "", "verdict": "bịa"}, "x"], "missing": []})
    critic = Critic(FakeLLM(responses=[raw]), cfg=cfg)
    assert critic.run(query, passages, DRAFT_2).issues == []
    assert [d["reason"] for d in critic.last_meta["dropped"]] == ["kết luận không hợp lệ"] * 2


@pytest.mark.parametrize("raw", ['{"sentences": [{"id": 1, "evid', "[]", '{"issues": []}', '{"sentences": [], "missing": 3}'])
def test_answer_parse_error_accepts_draft(cfg, query, passages, logger, logged, raw):
    c = Critic(FakeLLM(responses=[raw]), logger=logger, cfg=cfg).run(query, passages, DRAFT_2)
    assert c.issues == [] and c.needs_revision is False
    meta = logged(logger, "critic", *META_KEYS)["meta"]
    assert meta["fallback"] == "accept_draft" and meta["parse_error"]
    assert meta["raw_output"] == raw


def test_sentence_count_mismatch_logged(cfg, query, passages):
    critic = Critic(FakeLLM(responses=[_answer(("unsupported_claim", ""))]), cfg=cfg)
    c = critic.run(query, passages, DRAFT_2)
    assert len(c.issues) == 1 and critic.last_meta["sentence_count_mismatch"] == [1, 2]


# ---------------------------------------------------------------- chế độ refusal


REFUSAL_DRAFT = Draft(query_id="q1", text=REFUSAL_TEXT)


def test_refusal_mode_prompt_and_schema(cfg, query, passages):
    llm = FakeLLM(responses=[_refusal(False)])
    Critic(llm, cfg=cfg).run(query, passages, REFUSAL_DRAFT)
    prompt, params = llm.calls[0]
    assert params["format"] == REFUSAL_SCHEMA
    assert ISSUE_TYPE_DESCRIPTIONS["over_refusal"] in params["system"]
    assert prompt.startswith("Tài liệu:\n[1] ") and prompt.endswith(f"Câu hỏi: {query.text}")
    assert REFUSAL_TEXT not in prompt  # không cần đưa bản nháp: đã biết là câu từ chối


def test_refusal_found_with_real_evidence_is_over_refusal(cfg, query, passages, logger, logged):
    raw = _refusal(True, EV_A, 1)
    c = Critic(FakeLLM(responses=[raw]), logger=logger, cfg=cfg).run(query, passages, REFUSAL_DRAFT)
    (issue,) = c.issues
    assert issue.type == "over_refusal" and issue.severity == "high" and issue.span == REFUSAL_TEXT
    assert issue.description == f"Tài liệu [1] có thông tin trả lời câu hỏi: «{EV_A}»"
    assert c.needs_revision is True
    meta = logged(logger, "critic", *META_KEYS, "answer_found", "evidence_verified_passage")["meta"]
    assert meta["mode"] == "refusal" and meta["template"]["name"] == "critic_refusal"
    assert meta["evidence_verified_passage"] == 1


def test_refusal_with_stray_citation_still_refusal_mode(cfg, query, passages):
    critic = Critic(FakeLLM(responses=[_refusal(False)]), cfg=cfg)
    critic.run(query, passages, Draft(query_id="q1", text=REFUSAL_TEXT + " [2]"))
    assert critic.last_meta["mode"] == "refusal"


def test_refusal_fabricated_evidence_rejected(cfg, query, passages):
    critic = Critic(FakeLLM(responses=[_refusal(True, "Đồng hồ cát xuất hiện ở Trung Quốc từ năm 1200.", 2)]), cfg=cfg)
    c = critic.run(query, passages, REFUSAL_DRAFT)
    assert c.issues == [] and c.needs_revision is False
    assert critic.last_meta["evidence_rejected"]


def test_refusal_correct(cfg, query, passages):
    c = Critic(FakeLLM(responses=[_refusal(False)]), cfg=cfg).run(query, passages, REFUSAL_DRAFT)
    assert c.issues == [] and c.needs_revision is False


@pytest.mark.parametrize("raw", ["không phải json", "[1]", '{"evidence": 3, "answer_found": true}', '{"answer_found": "có"}'])
def test_refusal_parse_error_accepts_draft(cfg, query, passages, raw):
    critic = Critic(FakeLLM(responses=[raw]), cfg=cfg)
    c = critic.run(query, passages, REFUSAL_DRAFT)
    assert c.issues == [] and critic.last_meta["fallback"] == "accept_draft"


# ---------------------------------------------------------------- Ollama thật


@pytest.mark.ollama
@pytest.mark.parametrize("text", [REFUSAL_TEXT, "Đồng hồ cát được dùng trên biển từ thế kỷ 14 [1]."])
def test_critic_real_ollama(cfg, ollama_llm, passages, logger, logged, text):
    q = Query(id="ollama-critic", text="Đồng hồ cát được dùng trên biển từ thế kỷ nào?")
    c = Critic(ollama_llm, logger=logger, cfg=cfg).run(q, passages, Draft(query_id=q.id, text=text))
    meta = logged(logger, "critic", *META_KEYS)["meta"]
    assert meta["parse_error"] is None and meta["fallback"] is None
    assert isinstance(c, Critique) and c.query_id == q.id
