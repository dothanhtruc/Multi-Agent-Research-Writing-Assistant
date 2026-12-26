"""Chấm M6: khoá câu trả lời, quy tắc từ chối, xuất gói ẩn danh tăng dần, nhập và kiểm điểm trả về."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from eval_testkit import INTEGRATION, ITEMS, NOISE, REFUSAL, make_layout, result, write_run  # noqa: E402

from agents.common import REFUSAL_TEXT  # noqa: E402
from eval import grading as gr  # noqa: E402
from eval.closedbook import CLOSEDBOOK_REFUSAL  # noqa: E402

FP = "f" * 64


@pytest.fixture
def lay(tmp_path):
    return make_layout(tmp_path)


def test_answer_key_ignores_citations_case_punctuation():
    a = gr.answer_key("q", "Huế là kinh đô từ 1802 [1][2].")
    assert a == gr.answer_key("q", "huế LÀ kinh đô từ 1802")
    assert a != gr.answer_key("q2", "Huế là kinh đô từ 1802")
    assert gr.display_text("Huế là kinh đô [1], từ 1802 [2-3].") == "Huế là kinh đô, từ 1802."


@pytest.mark.parametrize("text, pure", [
    (REFUSAL_TEXT, True),
    (REFUSAL_TEXT.removeprefix("Tôi "), True),
    (REFUSAL_TEXT + " [1]", True),
    (CLOSEDBOOK_REFUSAL, True),
    (REFUSAL_TEXT + " Tuy nhiên, có thể là năm 1802.", False),
    ("Năm 1802.", False),
])
def test_is_pure_refusal(text, pure):
    assert gr.is_pure_refusal(text) == pure


def test_score_of():
    assert gr.score_of("noise", "partial") == 0.5
    assert gr.score_of("refusal", "hedged") == 0.5
    assert gr.score_of("integration", "answered", [1, 3], 3) == pytest.approx(2 / 3)
    assert gr.score_of("integration", "refused", [], 3) == 0.0
    assert gr.score_of("noise", gr.NO_ANSWER) == 0.0


def test_discover_runs_filters_prefix_and_unknown(lay):
    write_run(lay, "full", 1, [result(NOISE.id, "a")])
    write_run(lay, "rounds1-given", 2, [result(NOISE.id, "a")])
    (lay.runs_root / "m6val-full-r1").mkdir(parents=True)
    (lay.runs_root / "m6val-full-r1" / "results.jsonl").write_text("", encoding="utf-8")
    (lay.runs_root / "m6-khongco-r1").mkdir()
    (lay.runs_root / "m6-khongco-r1" / "results.jsonl").write_text("", encoding="utf-8")
    runs = gr.discover_runs(lay)
    assert [(r.run, r.rep) for r in runs] == [("full", 1), ("rounds1-given", 2)]


def test_collect_dedups_and_keeps_differing_drafts(lay):
    write_run(lay, "full", 1, [result(NOISE.id, "Từ 1802 đến 1945 [2].", draft="Huế là kinh đô."),
                               result(REFUSAL.id, REFUSAL_TEXT)])
    write_run(lay, "rag1", 1, [result(NOISE.id, "Huế là kinh đô [1]."), result(REFUSAL.id, None)])
    answers, refs = gr.collect(gr.discover_runs(lay), ITEMS)
    # "Huế là kinh đô." là bản nháp của full và bản cuối của rag1 → một khoá
    assert len(answers) == 3
    draft_key = gr.answer_key(NOISE.id, "Huế là kinh đô.")
    assert sorted(answers[draft_key].sources) == ["m6-full-r1:draft", "m6-rag1-r1:final"]
    by = {(r.run, r.qid): r for r in refs}
    assert by[("full", NOISE.id)].draft_key == draft_key
    assert by[("rag1", NOISE.id)].draft_key is None
    assert by[("rag1", REFUSAL.id)].final_key is None


def _seed_runs(lay):
    write_run(lay, "full", 1, [
        result(NOISE.id, "Từ 1802 đến 1945 [2]."),
        result(REFUSAL.id, REFUSAL_TEXT),
        result(INTEGRATION.id, "Không nên dùng omeprazole [1] vì nó ức chế CYP2C19 [2]."),
    ])
    write_run(lay, "rag1", 1, [
        result(NOISE.id, REFUSAL_TEXT),
        result(REFUSAL.id, "Nhà Lê lập kinh đô ở Huế năm 1802 [1]."),
        result(INTEGRATION.id, "Nên tránh omeprazole [1]."),
    ])


def test_export_rule_grades_and_anonymous_packets(lay):
    _seed_runs(lay)
    res = gr.export_packets(lay, ITEMS, FP, seed=42, repeat_frac=0)
    assert res.n_answers == 6 and res.n_rule == 2 and res.n_new_items == 4
    rule = gr.read_grades(lay.grading_dir / "grades" / "rule.jsonl")
    assert {(g.qid, g.verdict, g.score) for g in rule} == {(REFUSAL.id, "refused", 1.0), (NOISE.id, "refused", 0.0)}

    state = gr.GradingState.load(gr.state_path(lay))
    assert {p["group"] for p in state.packets.values()} == {"noise", "refusal", "integration"}
    all_ids = [i for p in state.packets.values() for i in p["ids"]]
    assert len(all_ids) == len(set(all_ids)) == 4 and state.next_id == 5
    for packet, meta in state.packets.items():
        text = (lay.grading_dir / "packets" / f"{packet}.md").read_text(encoding="utf-8")
        assert all(f"### {i}" in text for i in meta["ids"])
        assert "m6-" not in text and "full" not in text and "qwen" not in text  # không lộ run/model
        assert "[1]" not in text.split("## Các mục")[1]                       # đã bỏ trích dẫn
    integ = next(p for p, m in state.packets.items() if m["group"] == "integration")
    text = (lay.grading_dir / "packets" / f"{integ}.md").read_text(encoding="utf-8")
    assert "1. Omeprazole không nên dùng cùng clopidogrel." in text and '"covered"' in text


def test_export_is_incremental_and_deterministic(lay, tmp_path):
    _seed_runs(lay)
    first = gr.export_packets(lay, ITEMS, FP, seed=42, repeat_frac=0)
    again = gr.export_packets(lay, ITEMS, FP, seed=42, repeat_frac=0)
    assert again.new_packets == [] and again.n_already == first.n_new_items
    write_run(lay, "full", 2, [result(NOISE.id, "Từ 1802 đến 1945 [1]."),          # trùng khoá với lượt 1
                               result(INTEGRATION.id, "Omeprazole và pantoprazole.")])
    third = gr.export_packets(lay, ITEMS, FP, seed=42, repeat_frac=0)
    assert third.n_new_items == 1 and third.new_packets == ["p004"]
    state = gr.GradingState.load(gr.state_path(lay))
    assert state.packets["p004"]["ids"] == ["i0005"]

    other = make_layout(tmp_path / "copy")
    _seed_runs(other)
    gr.export_packets(other, ITEMS, FP, seed=42, repeat_frac=0)
    s1 = gr.GradingState.load(gr.state_path(other))
    s0 = json.loads(gr.state_path(lay).read_text(encoding="utf-8"))
    assert {k: v["akey"] for k, v in s1.items.items()} == {k: s0["items"][k]["akey"] for k in s1.items}


def test_export_refuses_other_eval_fingerprint(lay):
    _seed_runs(lay)
    gr.export_packets(lay, ITEMS, FP, seed=42)
    with pytest.raises(ValueError, match="không trộn"):
        gr.export_packets(lay, ITEMS, "0" * 64, seed=42)


def test_export_repeats_point_to_originals(lay):
    write_run(lay, "full", 1, [result(NOISE.id, "Đáp án đầu tiên.")])
    for rep in (1, 2):
        write_run(lay, "rag1", rep, [result(NOISE.id, f"Câu trả lời lượt {rep}.")])
    for k in range(20):
        write_run(lay, "full-given", k + 1, [result(NOISE.id, f"Câu trả lời khác nhau số {k}.")])
    res = gr.export_packets(lay, ITEMS, FP, seed=42, max_items=8, repeat_frac=0.1)
    state = gr.GradingState.load(gr.state_path(lay))
    reps = {i: v for i, v in state.items.items() if v["repeat_of"]}
    assert res.n_repeats == len(reps) == round(res.n_new_items * 0.1) >= 2
    for gid, v in reps.items():
        orig = state.items[v["repeat_of"]]
        assert orig["akey"] == v["akey"] and orig["repeat_of"] is None and orig["packet"] != v["packet"]


def test_chunk_limits():
    entries = [(f"k{i}", 100) for i in range(10)]
    assert [len(c) for c in gr._chunk(entries, 4, 10_000)] == [4, 4, 2]
    assert [len(c) for c in gr._chunk(entries, 30, 250)] == [2, 2, 2, 2, 2]
    assert [len(c) for c in gr._chunk([("big", 999)], 30, 250)] == [1]


# ---------------------------------------------------------------- import


def test_parse_returned_accepts_fences_and_arrays():
    text = 'Đây là kết quả:\n```jsonl\n{"id": "i0001", "verdict": "correct", "reason": "đúng"}\n```\n'
    with pytest.raises(ValueError, match="dòng 1"):
        gr.parse_returned(text)
    assert gr.parse_returned(text.split("\n", 1)[1]) == [{"id": "i0001", "verdict": "correct", "reason": "đúng"}]
    assert len(gr.parse_returned('[{"id": "i0001"}, {"id": "i0002"}]')) == 2


def _exported(lay):
    _seed_runs(lay)
    gr.export_packets(lay, ITEMS, FP, seed=42, repeat_frac=0)
    state = gr.GradingState.load(gr.state_path(lay))
    return state, {m["group"]: p for p, m in state.packets.items()}


def _lines(records):
    return "```jsonl\n" + "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n```\n"


def test_import_valid_packet_scores(lay):
    state, packets = _exported(lay)
    ids = state.packets[packets["integration"]]["ids"]
    recs = [{"id": i, "verdict": "answered", "covered": [2, 1], "error": False, "reason": "nêu ý 1, 2"} for i in ids]
    packet, grades = gr.import_returned(lay, ITEMS, _lines(recs), "ChatGPT")
    assert packet == packets["integration"]
    assert all(g.score == pytest.approx(2 / 3) and g.covered == [1, 2] and g.grader == "ChatGPT" for g in grades)
    book = gr.load_gradebook(lay)
    assert {g.akey for g in grades} <= set(book.primary) and book.graders["ChatGPT"] == len(ids)
    assert book.graders["rule"] == 2


@pytest.mark.parametrize("mutate, message", [
    (lambda rs: rs[:-1] if len(rs) > 1 else [], "thiếu"),
    (lambda rs: [{**rs[0], "verdict": "correct"}] + rs[1:], "verdict"),
    (lambda rs: [{**rs[0], "covered": [1, 4]}] + rs[1:], "ngoài 1..3"),
    (lambda rs: [{**rs[0], "covered": [1, 1]}] + rs[1:], "lặp"),
    (lambda rs: [{**rs[0], "verdict": "refused", "covered": [1]}] + rs[1:], "rỗng"),
    (lambda rs: [{**rs[0], "error": "no"}] + rs[1:], "true/false"),
    (lambda rs: [{**rs[0], "reason": " "}] + rs[1:], "reason"),
    (lambda rs: rs + [rs[0]], "lặp"),
])
def test_import_rejects_invalid(lay, mutate, message):
    state, packets = _exported(lay)
    ids = state.packets[packets["integration"]]["ids"]
    recs = [{"id": i, "verdict": "answered", "covered": [1], "error": False, "reason": "ok"} for i in ids]
    recs = mutate(recs)
    if not recs:
        pytest.skip("gói chỉ có một mục")
    with pytest.raises(ValueError, match=message):
        gr.import_returned(lay, ITEMS, _lines(recs), "ChatGPT")
    assert not (lay.grading_dir / "grades" / f"{packets['integration']}.jsonl").exists()


def test_import_rejects_mixed_packets_and_reimport(lay):
    state, packets = _exported(lay)
    noise = [{"id": i, "verdict": "correct", "reason": "ok"} for i in state.packets[packets["noise"]]["ids"]]
    refusal = [{"id": i, "verdict": "answered", "reason": "ok"} for i in state.packets[packets["refusal"]]["ids"]]
    with pytest.raises(ValueError, match="mỗi file chỉ một gói"):
        gr.import_returned(lay, ITEMS, _lines(noise + refusal), "ChatGPT")
    gr.import_returned(lay, ITEMS, _lines(noise), "ChatGPT")
    with pytest.raises(ValueError, match="--replace"):
        gr.import_returned(lay, ITEMS, _lines(noise), "ChatGPT")
    _, grades = gr.import_returned(lay, ITEMS, _lines([{**r, "verdict": "partial"} for r in noise]), "Claude",
                                   replace=True)
    assert grades[0].score == 0.5 and list((lay.grading_dir / "grades").glob("*.bak-*"))
    with pytest.raises(ValueError, match="grader"):
        gr.import_returned(lay, ITEMS, _lines(noise), " ", replace=True)


def test_gradebook_pairs_repeats(lay):
    write_run(lay, "full", 1, [result(NOISE.id, "Câu đầu tiên.")])
    for k in range(20):
        write_run(lay, "full-given", k + 1, [result(NOISE.id, f"Câu trả lời số {k}.")])
    gr.export_packets(lay, ITEMS, FP, seed=42, max_items=30, repeat_frac=0.1)
    state = gr.GradingState.load(gr.state_path(lay))
    for packet, meta in state.packets.items():
        recs = [{"id": i, "verdict": "correct", "reason": "ok"} for i in meta["ids"]]
        gr.import_returned(lay, ITEMS, _lines(recs), "ChatGPT")
    book = gr.load_gradebook(lay)
    assert len(book.repeats) == 2 and all(a.akey == b.akey and a.id != b.id for a, b in book.repeats)
    assert len(book.primary) == 21
