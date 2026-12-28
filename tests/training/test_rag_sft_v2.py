"""M6c bản 2: bộ lọc đáp án tự sinh, thành phần dữ liệu, tên file không đè bản 1."""

from __future__ import annotations

import pytest

from core.schemas import Passage
from data.schemas import RagRecord
from training.rag_sft import build, v2
from training.rag_sft.config import VERSIONS, export_names
from training.rag_sft.self_answers import drop_lead_ins, pick_best, score_self_answer

CLAIMS = ["Núi lửa Etna nằm trên đảo Sicilia của nước Ý và cao khoảng ba nghìn ba trăm mét so với mực nước biển.",
          "Các nhà khoa học ghi nhận núi Etna phun trào nhiều lần mỗi năm, tro bụi thường làm đóng cửa sân bay Catania."]
REC = RagRecord(id="expert-1", subset="expert", source="t", question="Núi Etna ở đâu và hoạt động ra sao?", answer="x",
                passages=[{"id": f"p{k}", "text": t} for k, t in enumerate(CLAIMS)], gold_passage_ids=["p0", "p1"],
                answerable=True)
SHOWN = [Passage(id="p1", text=CLAIMS[1], source="t"),
         Passage(id="la", text="Sông Hồng bồi đắp nên đồng bằng Bắc Bộ rộng lớn và màu mỡ.", source="t"),
         Passage(id="p0", text=CLAIMS[0], source="t")]
GOOD = "Núi lửa Etna nằm trên đảo Sicilia của nước Ý. Núi Etna phun trào nhiều lần mỗi năm, tro bụi làm đóng cửa sân bay."


def reason(raw):
    return score_self_answer(REC, raw, SHOWN)[1]


def test_good_answer_gets_citations_from_content():
    s, why = score_self_answer(REC, GOOD, SHOWN)
    assert why == "" and s.key_points == 1.0 and s.copied < 0.6
    assert s.text == "Núi lửa Etna nằm trên đảo Sicilia của nước Ý [3]. Núi Etna phun trào nhiều lần mỗi năm, tro bụi làm đóng cửa sân bay [1]."


@pytest.mark.parametrize("raw, why", [
    ("Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này.", "từ chối"),
    ("Núi lửa Etna nằm trên đảo Sicilia như nêu ở [3] và [1].", "trích dẫn nằm trong câu văn"),
    ("Núi lửa Etna nằm trên đảo Sicilia 的. Núi Etna phun trào nhiều lần mỗi năm.", "câu chữ không dùng được"),
    ("Núi lửa Etna nằm trên đảo Sicilia của nước Ý.", "thiếu ý"),
    (" ".join(CLAIMS), "chép"),
    ("Núi lửa Etna nằm trên đảo Sicilia atau nước Ý. Núi Etna phun trào nhiều lần mỗi năm.", "câu chữ không dùng được"),
    (GOOD + " Đây là điểm du lịch hấp dẫn hàng đầu châu lục.", "có câu không tài liệu nào chứa"),
    (GOOD + " Sông Hồng bồi đắp nên đồng bằng Bắc Bộ.", "dùng đoạn không liên quan"),
])
def test_rejected(raw, why):
    assert reason(raw) == why


@pytest.mark.parametrize("raw, want", [
    ("Có. Theo tài liệu [3], máy bay hết nhiên liệu.", "Có. Máy bay hết nhiên liệu."),
    ("Dựa trên thông tin từ tài liệu [1] và [2], đúng vậy.", "Đúng vậy."),
    ("Dựa vào tài liệu [1], [2], đúng vậy.", "Đúng vậy."),
    ("Điều này theo tài liệu [2], là đúng.", "Điều này theo tài liệu [2], là đúng."),   # giữa câu: để bộ lọc loại
    ("Theo tài liệu của WHO, đúng vậy [1].", "Theo tài liệu của WHO, đúng vậy [1]."),
])
def test_drop_lead_ins(raw, want):
    assert drop_lead_ins(raw) == want


def test_pick_best():
    assert pick_best(REC, ["Núi lửa Etna nằm trên đảo Sicilia của nước Ý.", GOOD], SHOWN).key_points == 1.0
    assert pick_best(REC, [" ".join(CLAIMS)], SHOWN) is None


def test_composition():
    """Như đề xuất đã duyệt, trừ expert: 166 thay vì 380 (không hạ ngưỡng lọc để cho đủ số)."""
    q = v2.QUOTAS
    train = {k: n for k, (n, _) in q.items()}
    refusals = sum(n for (kind, _), n in train.items() if kind in build.REFUSALS)
    assert sum(train.values()) == 2275 - 380 + 166 and refusals == 495
    viquad_refusals = sum(n for (kind, _), n in train.items() if kind in ("missing", "adversarial"))
    assert viquad_refusals == 265 and train["viquad", "given"] + train["viquad", "retrieved"] == 450


def test_versions_do_not_share_files():
    a, b = VERSIONS[1], VERSIONS[2]
    assert (a.dataset, b.dataset) == (build.DATASET, v2.DATASET)
    names = [[v.dataset, v.fingerprint, v.token_stats, v.bundle, *v.exports.gguf.values(), *v.exports.ollama.values()]
             for v in (a, b)]
    assert not set(names[0]) & set(names[1])
    assert export_names({}) == a.exports and export_names({"version": 2}) == b.exports
