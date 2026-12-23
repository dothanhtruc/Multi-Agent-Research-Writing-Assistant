"""Bộ eval M6 trên dữ liệu giả: quy tắc lọc từng loại con, ngân sách ngữ cảnh, chọn câu, fingerprint, input."""

from __future__ import annotations

import json

import pytest

from core.config import load_config
from data.schemas import RagPassage, RagRecord
from eval import eval_set as es
from eval.label_review import NOTES_MARKER, label_sample, read_notes, render_label_review

CFG = load_config()


def _p(text: str) -> RagPassage:
    return RagPassage.from_text(text)


def _rec(qid: str, subset: str, question: str, passages: list[str], answer: str = "", *,
         answerable: bool = True, **meta) -> RagRecord:
    ps = [_p(t) for t in passages]
    if not answerable:
        gold = []
    elif subset == "expert":
        gold = [p.id for p in ps]
    else:
        gold = [ps[0].id]
    return RagRecord(id=qid, subset=subset, question=question, answer=answer, answerable=answerable,
                     passages=ps, gold_passage_ids=gold, metadata=meta)


GOLD = "Thành phố Huế là kinh đô của triều Nguyễn từ năm 1802 đến năm 1945, nằm bên bờ sông Hương."
DISTRACTORS = [
    "Đà Nẵng là thành phố cảng lớn ở miền Trung, có bãi biển Mỹ Khê nổi tiếng.",
    "Hội An là đô thị cổ, từng là thương cảng quốc tế sầm uất thế kỷ 17.",
    "Quảng Trị có thành cổ gắn với chiến dịch năm 1972.",
    "Phong Nha – Kẻ Bàng là di sản thiên nhiên thế giới ở Quảng Bình.",
]
CLAIMS = [
    "Omeprazole không nên dùng cùng clopidogrel vì làm giảm hoạt tính kháng tiểu cầu của thuốc này.",
    "Omeprazole ức chế enzyme CYP2C19, enzyme cần để chuyển clopidogrel thành chất có hoạt tính.",
    "Pantoprazole hoặc rabeprazole có thể dùng thay vì ít ức chế CYP2C19 hơn.",
]


def noise_rec(qid="BKAI_RAG-00001", answer="từ năm 1802 đến năm 1945", subset="BKAI_RAG", gold=GOLD,
              distractors=DISTRACTORS):
    return _rec(qid, subset, "Huế là kinh đô trong giai đoạn nào?", [gold, *distractors], answer)


# ---------------------------------------------------------------- quy tắc lọc


def test_noise_accepts_clean_record_and_keeps_gold_first():
    ctx, gold_ids = es._noise(noise_rec(), CFG)
    assert ctx[0].text == GOLD and gold_ids == [ctx[0].id]
    assert 2 <= len(ctx) - 1 <= es.MAX_DISTRACTORS


@pytest.mark.parametrize("rec", [
    noise_rec(distractors=[*DISTRACTORS[:2], "Một nguồn khác ghi Huế là kinh đô từ năm 1802 đến năm 1945."]),
    noise_rec(gold="Huế có nhiều lăng tẩm và chùa cổ, ẩm thực cung đình đặc sắc."),  # gold không chứa đáp án
    noise_rec(distractors=DISTRACTORS[:1]),                                          # chỉ 1 đoạn nhiễu
])
def test_noise_rejects(rec):
    assert es._noise(rec, CFG) is None


def test_noise_rejects_unanswerable():
    rec = _rec("viQuAD-00001", "viQuAD", "Ai xây kinh thành Huế năm 1900?", [GOLD, *DISTRACTORS],
               answerable=False, plausible_answers=["Gia Long"])
    assert es._noise(rec, CFG) is None


def test_missing_drops_gold_and_requires_answer_absent():
    rec = noise_rec(qid="viQuAD-00002", subset="viQuAD")
    ctx, gold_ids = es._missing(rec, CFG)
    assert gold_ids == [] and rec.passages[0].id not in {p.id for p in ctx} and len(ctx) >= es.MIN_DISTRACTORS
    leaky = noise_rec(qid="viQuAD-00003", subset="viQuAD",
                      distractors=[*DISTRACTORS[:2], "Kinh đô đặt ở Huế từ năm 1802 đến năm 1945."])
    assert es._missing(leaky, CFG) is None


def test_adversarial_needs_unanswerable_with_plausible_answer():
    ok = _rec("viQuAD-00004", "viQuAD", "Huế là kinh đô của nhà Lê từ năm nào?", [GOLD, *DISTRACTORS[:3]],
              answerable=False, plausible_answers=["1802"])
    ctx, gold_ids = es._adversarial(ok, CFG)
    assert gold_ids == [] and ctx[0].text == GOLD
    no_plausible = _rec("viQuAD-00005", "viQuAD", "?", [GOLD, *DISTRACTORS[:3]], answerable=False)
    assert es._adversarial(no_plausible, CFG) is None
    assert es._adversarial(noise_rec(qid="viQuAD-00006", subset="viQuAD"), CFG) is None


@pytest.mark.parametrize("claims, ok", [
    (CLAIMS, True),
    (CLAIMS[:2], False),                                     # dưới 3 claim
    ([*CLAIMS, "Ngắn quá."], False),                         # claim < 40 ký tự
    ([*CLAIMS, *[c + " Thêm ý." for c in CLAIMS], CLAIMS[0] + " Ý bảy."], False),  # 7 claim
])
def test_integration_filter(claims, ok):
    rec = _rec("expert-00001", "expert", "PPI nào không nên dùng cùng clopidogrel?", claims, "đáp án")
    built = es._integration(rec, CFG)
    assert (built is not None) == ok
    if ok:
        assert built[1] == [p.id for p in rec.passages]


def test_fill_context_respects_budget():
    small = load_config(overrides={"agents": {"max_passage_tokens": 60}})
    ctx = es.fill_context([_p(GOLD)], [_p(t) for t in DISTRACTORS], small, max_extra=4)
    assert es.context_cost(ctx, small.agents.chars_per_token) <= 60
    assert 1 <= len(ctx) < 1 + len(DISTRACTORS)
    assert es._noise(noise_rec(), small) is None or len(es._noise(noise_rec(), small)[0]) - 1 >= es.MIN_DISTRACTORS


# ---------------------------------------------------------------- make_item


def test_make_item_shuffle_is_seeded_and_gold_tracked():
    rec = noise_rec()
    st = es.SUBTYPE_BY_NAME["noise_bkai"]
    a = es.make_item(st, rec, es._noise(rec, CFG), CFG, seed=42)
    b = es.make_item(st, rec, es._noise(rec, CFG), CFG, seed=42)
    assert a == b
    assert a.reference == rec.answer and a.group == "noise"
    assert [a.passage_ids[k - 1] for k in a.gold_positions] == a.gold_ids == [rec.passages[0].id]
    orders = {tuple(es.make_item(st, rec, es._noise(rec, CFG), CFG, seed=s).passage_ids) for s in range(20)}
    assert len(orders) > 1


def test_make_item_missing_records_hidden_answer():
    rec = noise_rec(qid="viQuAD-00002", subset="viQuAD")
    it = es.make_item(es.SUBTYPE_BY_NAME["refusal_missing"], rec, es._missing(rec, CFG), CFG, seed=42)
    assert it.hidden_answer == rec.answer and it.removed_ids == [rec.passages[0].id]
    assert rec.passages[0].id not in it.passage_ids and it.gold_ids == [] and it.modes == ["given"]


def test_make_item_integration_key_points_keep_dataset_order():
    rec = _rec("expert-00001", "expert", "PPI nào?", CLAIMS, "đáp án")
    it = es.make_item(es.SUBTYPE_BY_NAME["integration_expert"], rec, es._integration(rec, CFG), CFG, seed=42)
    assert [kp.text for kp in it.key_points] == [p.text for p in rec.passages]
    assert sorted(it.gold_positions) == [1, 2, 3]


def test_make_item_refuses_context_over_budget():
    rec = noise_rec()
    small = load_config(overrides={"agents": {"max_passage_tokens": 30}})
    with pytest.raises(AssertionError, match="ngân sách"):
        es.make_item(es.SUBTYPE_BY_NAME["noise_bkai"], rec, ([*rec.passages], [rec.passages[0].id]), small, 42)


# ---------------------------------------------------------------- select_items


def _bkai_pool(n: int) -> list[RagRecord]:
    return [noise_rec(qid=f"BKAI_RAG-{i:05d}", gold=f"{GOLD} Bài số {i}.") for i in range(n)]


def test_select_items_is_deterministic_and_skips_excluded():
    pool = _bkai_pool(8)
    items, stats = es.select_items(pool, CFG, counts={"noise_bkai": 3}, excluded={}, seed=42)
    again, _ = es.select_items(list(reversed(pool)), CFG, counts={"noise_bkai": 3}, excluded={}, seed=42)
    assert [it.id for it in items] == [it.id for it in again] == sorted(it.id for it in items)
    assert stats["noise_bkai"].candidates == 8 and stats["noise_bkai"].excluded_seen == 0

    drop = items[0].id
    items2, stats2 = es.select_items(pool, CFG, counts={"noise_bkai": 3}, excluded={drop: "test"}, seed=42)
    assert drop not in {it.id for it in items2}
    assert {it.id for it in items} - {drop} <= {it.id for it in items2}   # loại tay không đổi các câu khác
    assert stats2["noise_bkai"].excluded_seen == 1


def test_select_items_one_question_per_source_passage():
    # hai câu dùng chung đoạn đầu tiên → cùng nhóm M1 → chỉ chọn được một
    pool = [noise_rec(qid="BKAI_RAG-00001"), noise_rec(qid="BKAI_RAG-00002"), *_bkai_pool(3)[1:]]
    items, stats = es.select_items(pool, CFG, counts={"noise_bkai": 3}, excluded={}, seed=42)
    assert len({it.passage_ids[it.gold_positions[0] - 1] for it in items}) == 3
    assert stats["noise_bkai"].candidates == 4 and stats["noise_bkai"].distinct_groups == 3
    with pytest.raises(ValueError, match="3/4"):  # 4 ứng viên nhưng chỉ 3 đoạn gốc khác nhau
        es.select_items(pool, CFG, counts={"noise_bkai": 4}, excluded={}, seed=42)


def test_select_items_shares_source_passage_across_subtypes():
    # cùng một câu viQuAD vừa hợp refusal_missing vừa hợp noise_viquad: chỉ dùng một lần
    pool = [noise_rec(qid=f"viQuAD-{i:05d}", subset="viQuAD", gold=f"{GOLD} Đoạn {i}.") for i in range(4)]
    items, _ = es.select_items(pool, CFG, counts={"refusal_missing": 2, "noise_viquad": 2}, excluded={}, seed=1)
    assert len({it.id for it in items}) == 4


def test_select_items_raises_when_pool_too_small():
    with pytest.raises(ValueError, match="noise_bkai"):
        es.select_items(_bkai_pool(2), CFG, counts={"noise_bkai": 3}, excluded={}, seed=42)


# ---------------------------------------------------------------- fingerprint, file, input


@pytest.fixture
def small_set():
    pool = [*_bkai_pool(3),
            _rec("expert-00001", "expert", "PPI nào không nên dùng cùng clopidogrel?", CLAIMS, "đáp án"),
            noise_rec(qid="viQuAD-00002", subset="viQuAD")]
    items, stats = es.select_items(pool, CFG, counts={"noise_bkai": 2, "integration_expert": 1,
                                                      "refusal_missing": 1}, excluded={}, seed=42)
    return pool, items, stats


def test_fingerprint_detects_any_change(small_set, tmp_path):
    pool, items, stats = small_set
    doc = es.eval_set_doc(items, stats, split="test", seed=42, cfg=CFG, excluded={}, revision="abc")
    path = tmp_path / "set.json"
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    loaded_doc, loaded = es.load_eval_set(path)
    assert loaded == items and loaded_doc["counts"] == {"noise": 2, "integration": 1, "refusal": 1}

    doc["items"][0]["question"] += " (sửa tay)"
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        es.load_eval_set(path)
    changed = [items[0].model_copy(update={"passage_ids": list(reversed(items[0].passage_ids))}), *items[1:]]
    assert es.fingerprint(changed) != es.fingerprint(items)


def test_build_inputs_per_mode_hide_labels(small_set, tmp_path):
    pool, items, _ = small_set
    records = {r.id: r for r in pool}
    given = es.build_inputs(items, records, "given", "test")
    assert len(given) == len(items)
    for inp, it in zip(given, items):
        assert [p.id for p in inp.passages] == it.passage_ids
        dumped = inp.query.model_dump_json()
        assert records[it.id].answer not in dumped and "gold" not in dumped and it.group not in dumped
        assert inp.query.metadata["split"] == "test" and inp.query.metadata["eval_set"] == "m6"
    retrieved = es.build_inputs(items, records, "retrieved", "test")
    assert all(inp.passages is None for inp in retrieved)
    assert {inp.query.id for inp in retrieved} == {it.id for it in items if "retrieved" in it.modes}

    counts = es.write_mode_inputs(items, records, "test", tmp_path, "fp123")
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert meta["eval_fingerprint"] == "fp123" and meta["counts"] == counts
    assert counts == {"given": 4, "retrieved": 3, "closedbook": 3}


# ---------------------------------------------------------------- file kiểm tay


def test_label_sample_is_seeded_per_group(small_set):
    _, items, _ = small_set
    a = label_sample(items, seed=42, per_group=1)
    assert a == label_sample(list(reversed(items)), seed=42, per_group=1)
    assert sorted(it.group for it in a) == ["integration", "noise", "refusal"]


def test_label_review_keeps_handwritten_notes(small_set, tmp_path):
    pool, items, stats = small_set
    doc = es.eval_set_doc(items, stats, split="test", seed=42, cfg=CFG, excluded={"x-1": "lý do"}, revision="abc")
    records = {r.id: r for r in pool}
    path = tmp_path / "review.md"
    path.write_text(render_label_review(doc, items, records), encoding="utf-8")
    assert read_notes(path) == ""
    path.write_text(path.read_text(encoding="utf-8") + "\nviQuAD-00002: ổn\n", encoding="utf-8")
    text = render_label_review(doc, items, records, notes=read_notes(path))
    assert text.count(NOTES_MARKER) == 1 and text.endswith("viQuAD-00002: ổn\n")
    assert "| x-1 | lý do |" in text and "Đoạn gold đã bỏ" in text
