import pytest

from agents.common import REFUSAL_TEXT, parse_citations
from agents.writer import Writer
from core.llm import FakeLLM
from core.schemas import Draft, Passage, Query

META_KEYS = ("template", "prompt", "params", "llm", "raw_output", "budget", "refused", "fallback")


def test_prompt_numbers_passages_in_input_order(cfg, query, passages):
    llm = FakeLLM(responses=["Từ thế kỷ 14 [1]."])
    Writer(llm, cfg=cfg).run(query, passages)
    prompt, params = llm.calls[0]
    assert prompt.startswith("Tài liệu:\n[1] Việc sử dụng đồng hồ cát")
    assert prompt.index("[1] ") < prompt.index("[2] Đồng hồ mặt trời") < prompt.index("[3] Nhật ký")
    assert f"Câu hỏi: {query.text}" in prompt
    assert REFUSAL_TEXT in params["system"]
    assert params["temperature"] == 0.2 and params["max_tokens"] == 512
    assert "format" not in params


def test_answer_with_citations(cfg, query, passages, logger, logged):
    raw = "Đồng hồ cát được dùng trên biển từ thế kỷ 14 [1]. Nó dùng để đo tốc độ tàu [3][1]."
    draft = Writer(FakeLLM(responses=[raw]), logger=logger, cfg=cfg).run(query, passages)
    assert isinstance(draft, Draft)
    assert draft == Draft(query_id="q1", text=raw, passage_ids=["p-a", "p-c"], round=0)
    rec = logged(logger, "writer", *META_KEYS, "cited", "invalid_citations", "vi_ratio")
    assert rec["meta"]["cited"] == [1, 3] and rec["meta"]["refused"] is False
    assert rec["meta"]["fallback"] is None
    assert rec["meta"]["template"]["name"] == "writer"
    assert rec["input"]["passage_ids"] == ["p-a", "p-b", "p-c"]
    assert rec["output"]["passage_ids"] == ["p-a", "p-c"]


def test_invalid_citation_removed(cfg, query, passages, logger, logged):
    draft = Writer(FakeLLM(responses=["Thế kỷ 14 [1][7]. Không rõ [9]."]), logger=logger, cfg=cfg).run(query, passages)
    assert draft.text == "Thế kỷ 14 [1]. Không rõ."
    assert draft.passage_ids == ["p-a"]
    assert logged(logger, "writer")["meta"]["invalid_citations"] == [7, 9]


@pytest.mark.parametrize(
    "raw, fallback",
    [
        (REFUSAL_TEXT, None),
        (REFUSAL_TEXT + " [2]", None),   # [k] thừa sau câu từ chối
        ("", "empty_output"),
        ("[1]", "citation_only_output"),  # model 3B đôi khi chỉ trả về số trích dẫn
    ],
)
def test_refusal_and_empty_output(cfg, query, passages, logger, logged, raw, fallback):
    draft = Writer(FakeLLM(responses=[raw]), logger=logger, cfg=cfg).run(query, passages)
    assert draft.text == REFUSAL_TEXT and draft.passage_ids == []
    meta = logged(logger, "writer", *META_KEYS)["meta"]
    assert meta["refused"] is True and meta["fallback"] == fallback


def test_no_citation_flagged(cfg, query, passages):
    w = Writer(FakeLLM(responses=["Đồng hồ cát có từ thế kỷ 14."]), cfg=cfg)
    draft = w.run(query, passages)
    assert draft.passage_ids == [] and w.last_meta["no_citation"] is True


def test_long_passages_cut_to_fit_and_citation_to_dropped_is_invalid(cfg, query):
    long = "Đây là một câu khá dài trong tài liệu dùng để thử ngân sách token. " * 60  # ~1.400 token ước lượng
    ps = [Passage(id=f"p{i}", text=long, source="t") for i in range(1, 4)]
    w = Writer(FakeLLM(responses=["Ý một [1]. Ý hai [3]."]), cfg=cfg)
    draft = w.run(query, ps)
    b = w.last_meta["budget"]
    assert b["n_passages_shown"] == 2 and b["truncated"] == ["p2"] and b["dropped"] == ["p3"]
    assert b["over_budget"] is False
    assert b["passage_budget_est"] == cfg.agents.max_passage_tokens
    assert draft.passage_ids == ["p1"] and w.last_meta["invalid_citations"] == [3]
    assert "[3]" not in w.last_meta["prompt"]["user"]


def test_empty_passages_still_runs(cfg, query):
    draft = Writer(FakeLLM(responses=[REFUSAL_TEXT]), cfg=cfg).run(query, [])
    assert draft.text == REFUSAL_TEXT


@pytest.mark.ollama
def test_writer_real_ollama(cfg, ollama_llm, passages, logger, logged):
    q = Query(id="ollama-writer", text="Đồng hồ cát được dùng trên biển từ thế kỷ nào?")
    draft = Writer(ollama_llm, logger=logger, cfg=cfg).run(q, passages)
    meta = logged(logger, "writer", *META_KEYS)["meta"]
    assert draft.text.strip()
    assert parse_citations(draft.text, len(passages)).invalid == []
    assert set(draft.passage_ids) <= {p.id for p in passages}
    if not meta["refused"]:
        assert meta["vi_ratio"] > 0.3  # trả lời bằng tiếng Việt
    assert meta["llm"]["prompt_tokens"] <= meta["budget"]["prompt_tokens_est"]  # ước lượng luôn dư
