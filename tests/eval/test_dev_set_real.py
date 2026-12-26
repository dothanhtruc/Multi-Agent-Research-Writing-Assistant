"""Bộ dev của M6a trên dữ liệu thật (docs/design-decisions.md mục 11.1): dựng lại ra đúng file đã commit, cùng cấu
trúc với bộ test, không dùng chung đoạn văn gốc với test; và việc thêm bộ dev không đổi bộ test. Tự skip nếu chưa có
data/processed/vietnamese_rag.

Nếu test fingerprint hỏng: dữ liệu M1, quy tắc chọn, seed hoặc EXCLUDED_DEV đã đổi. Khi đó các mốc đã đo trên dev
không còn so được với bộ mới.
"""

from __future__ import annotations

import pytest

from core.config import load_config
from data import load_vietnamese_rag
from data.store import dataset_dir
from data.vietnamese_rag import group_key
from eval import eval_set as es
from eval.label_review import NOTES_MARKER, read_notes, render_label_review
from eval.layout import EVAL_NAMES, layout
from eval.review import EXCLUDED, EXCLUDED_DEV

pytestmark = pytest.mark.data

CFG = load_config()
TEST_FINGERPRINT = "8794494f0ecdf3a4"


@pytest.fixture(scope="module")
def records():
    if not (dataset_dir("vietnamese_rag", CFG) / "val.jsonl").exists():
        pytest.skip("chưa có data/processed/vietnamese_rag (chạy scripts/prepare_data.py)")
    return {s: {r.id: r for r in load_vietnamese_rag(s, cfg=CFG)} for s in ("val", "test")}


@pytest.fixture(scope="module")
def dev(records):
    return es.select_items(list(records["val"].values()), CFG, excluded=EXCLUDED_DEV)[0]


def test_rebuild_matches_committed_dev_set(dev):
    doc, saved = es.load_eval_set(layout("dev", CFG).eval_set)
    assert es.fingerprint(dev) == doc["fingerprint"]
    assert dev == saved
    assert doc["split"] == "val" and doc["excluded"] == dict(sorted(EXCLUDED_DEV.items()))


def test_same_structure_as_test_set(dev):
    _, test_items = es.load_eval_set(layout("test", CFG).eval_set)
    count = lambda items: {st.name: sum(it.subtype == st.name for it in items) for st in es.SUBTYPES}
    assert len(dev) == 100 and count(dev) == count(test_items)


def test_dev_disjoint_from_test(dev, records):
    keys = [group_key(records["val"][it.id]) for it in dev]
    assert len(set(keys)) == len(keys), "hai câu dev dùng chung một đoạn văn gốc"
    assert not set(keys) & {group_key(r) for r in records["test"].values()}


def test_excluded_dev_ids_are_val(dev, records):
    assert set(EXCLUDED_DEV) <= set(records["val"])
    assert not set(EXCLUDED_DEV) & set(EXCLUDED)
    assert not set(EXCLUDED_DEV) & {it.id for it in dev}


def test_layouts_do_not_share_paths():
    lays = [layout(n, CFG) for n in EVAL_NAMES]
    for attr in ("root", "eval_set", "inputs_dir", "run_prefix", "grading_dir", "report_prefix"):
        assert len({getattr(lay, attr) for lay in lays}) == len(lays), attr


def test_test_set_and_its_review_file_unchanged(records):
    lay = layout("test", CFG)
    doc, items = es.load_eval_set(lay.eval_set)
    assert doc["fingerprint"].startswith(TEST_FINGERPRINT)
    path = lay.report_dir / f"{lay.report_prefix}label_review.md"
    # chỉ so phần do code sinh ra: sau marker là ghi chú viết tay, còn ô "Nhãn đúng" do người dùng tick
    generated = lambda text: text.partition(NOTES_MARKER)[0].replace("- [x] Nhãn đúng", "- [ ] Nhãn đúng")
    rendered = render_label_review(doc, items, records["test"], notes=read_notes(path))
    assert generated(rendered) == generated(path.read_text(encoding="utf-8"))
