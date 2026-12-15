import json
from typing import get_args

import pytest
from pydantic import ValidationError

from core.schemas import (
    ISSUE_TYPE_DESCRIPTIONS,
    Critique,
    CritiqueIssue,
    Draft,
    FinalAnswer,
    IssueType,
    Passage,
    Plan,
    Query,
    SubQuery,
)

Q = Query(id="q1", text="Ai là tác giả Truyện Kiều và ông sinh ở tỉnh nào?")


def _plan(*subs):
    return Plan(query_id="q1", sub_queries=[SubQuery(**s) for s in subs])


# ---------------------------------------------------------------- chung


def test_roundtrip_json():
    objs = [
        Q,
        _plan({"id": "s1", "text": "tác giả Truyện Kiều"},
              {"id": "s2", "text": "quê của tác giả", "depends_on": ["s1"]}),
        Passage(id="p1", text="...", source="Vietnamese_RAG/LegalRAG", score=0.8),
        Draft(query_id="q1", text="Bản nháp", passage_ids=["p1"]),
        Critique(
            query_id="q1",
            issues=[CritiqueIssue(type="missing_info", description="Thiếu quê quán", span="Nguyễn Du")],
            needs_revision=True,
        ),
        FinalAnswer(query_id="q1", text="Câu trả lời", passage_ids=["p1"], num_rounds=1),
    ]
    for obj in objs:
        assert type(obj).model_validate_json(obj.model_dump_json()) == obj


# ---------------------------------------------------------------- Plan


def test_subquery_depends_on_defaults_empty():
    assert SubQuery(id="s1", text="x").depends_on == []


def test_plan_execution_order_respects_dependencies():
    plan = _plan(
        {"id": "s3", "text": "c", "depends_on": ["s1", "s2"]},
        {"id": "s1", "text": "a"},
        {"id": "s2", "text": "b", "depends_on": ["s1"]},
    )
    assert [sq.id for sq in plan.execution_order()] == ["s1", "s2", "s3"]


@pytest.mark.parametrize(
    "subs, msg",
    [
        ([{"id": "s1", "text": "a"}, {"id": "s1", "text": "b"}], "trùng"),
        ([{"id": "s1", "text": "a", "depends_on": ["s9"]}], "không tồn tại"),
        ([{"id": "s1", "text": "a", "depends_on": ["s1"]}], "tự phụ thuộc"),
        ([{"id": "s1", "text": "a", "depends_on": ["s2"]},
          {"id": "s2", "text": "b", "depends_on": ["s1"]}], "vòng"),
    ],
)
def test_plan_invalid_graph_rejected(subs, msg):
    with pytest.raises(ValidationError, match=msg):
        _plan(*subs)


def test_plan_requires_at_least_one_subquery():
    with pytest.raises(ValidationError):
        Plan(query_id="q1", sub_queries=[])


def test_parse_or_fallback_valid_json_string():
    raw = json.dumps({"sub_queries": [
        {"id": "s1", "text": "tác giả Truyện Kiều"},
        {"id": "s2", "text": "quê Nguyễn Du", "depends_on": ["s1"]},
    ]}, ensure_ascii=False)
    plan, err = Plan.parse_or_fallback(raw, Q)
    assert err is None
    assert plan.query_id == "q1"
    assert plan.sub_queries[1].depends_on == ["s1"]


def test_parse_or_fallback_ignores_model_query_id():
    plan, _ = Plan.parse_or_fallback({"query_id": "bịa", "sub_queries": [{"id": "s1", "text": "a"}]}, Q)
    assert plan.query_id == "q1"


@pytest.mark.parametrize(
    "bad",
    [
        "không phải JSON",
        "[1, 2]",
        {"sub_queries": ["tác giả", "quê"]},  # model trả list[str]
        {"sub_queries": [{"id": "s1", "text": "a", "depends_on": ["s1"]}]},
        {"sub_queries": []},
    ],
)
def test_parse_or_fallback_bad_output_returns_original_question(bad):
    plan, err = Plan.parse_or_fallback(bad, Q)
    assert err is not None
    assert len(plan.sub_queries) == 1
    assert plan.sub_queries[0].text == Q.text
    assert plan.sub_queries[0].depends_on == []


# ---------------------------------------------------------------- Critique


def test_issue_types_all_have_descriptions():
    assert set(get_args(IssueType)) == set(ISSUE_TYPE_DESCRIPTIONS)
    assert "over_refusal" in ISSUE_TYPE_DESCRIPTIONS


def test_critique_rejects_unknown_issue_type():
    with pytest.raises(ValidationError):
        CritiqueIssue(type="spelling", description="x")


def test_issue_span_optional():
    assert CritiqueIssue(type="other", description="x").span is None


def test_critique_no_issues_forces_no_revision():
    c = Critique(query_id="q1", issues=[], needs_revision=True)
    assert c.needs_revision is False


def test_critique_issues_without_revision_allowed():
    c = Critique(
        query_id="q1",
        issues=[CritiqueIssue(type="language", description="câu hơi dài", severity="low")],
        needs_revision=False,
    )
    assert c.needs_revision is False and len(c.issues) == 1


def test_critique_needs_revision_required():
    with pytest.raises(ValidationError):
        Critique(query_id="q1", issues=[])


def test_critique_json_schema_usable_for_structured_output():
    # Schema này sẽ được truyền vào generate(..., format=schema) cho Critic
    schema = Critique.model_json_schema()
    assert "issues" in schema["properties"]
    assert "needs_revision" in schema["required"]
    issue_schema = schema["$defs"]["CritiqueIssue"]
    assert "over_refusal" in issue_schema["properties"]["type"]["enum"]


def test_final_answer_defaults():
    fa = FinalAnswer(query_id="q1", text="Không đủ thông tin", refused=True)
    assert fa.refused and fa.num_rounds == 0 and fa.passage_ids == []
