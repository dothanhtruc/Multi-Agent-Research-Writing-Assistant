"""M6c: luật gắn trích dẫn, lọc đáp án, chọn mẫu và cấu hình — không cần dữ liệu thật, không cần GPU."""

from __future__ import annotations

import subprocess
import sys

import pytest

from core.config import PROJECT_ROOT
from core.schemas import Passage
from data.schemas import RagRecord
from training.rag_sft import build
from training.rag_sft.build import QUOTAS, REFUSALS, Sample, drop_passages, select
from training.rag_sft.config import RAG_EXPORT_NAMES, RagSFTConfig, rag_config
from training.rag_sft.review import EXCLUDED
from training.rag_sft.targets import cite_answer, cite_viquad, is_truncated, strip_citations, usable_answer, viquad_answer
from training.train_config import EXPORT_NAMES, SFTConfig


def P(pid: str, text: str, **meta) -> Passage:
    return Passage(id=pid, text=text, source="t", metadata=meta)


def viquad(question: str, answer: str, gold: str, n: int = 1) -> RagRecord:
    from data.schemas import RagPassage

    return RagRecord(id=f"viQuAD-{n:05d}", subset="viQuAD", question=question, answer=answer,
                     passages=[RagPassage(id=f"g{n}", text=gold), RagPassage(id=f"x{n}", text="Đoạn nhiễu.")],
                     gold_passage_ids=[f"g{n}"], answerable=bool(answer))


# ---------------------------------------------------------------- trích dẫn


HUE = P("a", "Huế là kinh đô của nhà Nguyễn từ năm 1802 đến năm 1945.")
SONG = P("b", "Sông Hương chảy qua thành phố Huế và đổ ra phá Tam Giang.")


def test_citation_follows_content_not_old_numbers():
    out = cite_answer("Huế là kinh đô của nhà Nguyễn [7]. Sông Hương chảy qua thành phố Huế [1].", [SONG, HUE], 0.4)
    assert out == "Huế là kinh đô của nhà Nguyễn [2]. Sông Hương chảy qua thành phố Huế [1]."


def test_unsupported_sentence_rejects_the_whole_answer():
    assert cite_answer("Huế là kinh đô của nhà Nguyễn. Dân số Paris hơn hai triệu người.", [HUE, SONG], 0.4) is None


def test_ties_and_short_sentences_go_to_gold():
    noise, gold = P("n", "Có. Người lao động được nghỉ 12 ngày."), P("g", "Có. Người lao động được nghỉ 12 ngày.")
    assert cite_answer("Người lao động được nghỉ 12 ngày.", [noise, gold], 0.4, frozenset({"g"})).endswith("[2].")
    assert cite_answer("Có.", [noise, gold], 0.4, frozenset({"g"})) == "Có [2]."


def test_chunk_of_gold_passage_counts_as_gold():
    chunk = P("g#c1", "Người lao động được nghỉ 12 ngày.", passage_id="g")
    noise = P("n#c0", "Người lao động được nghỉ 12 ngày.", passage_id="n")
    assert cite_answer("Người lao động được nghỉ 12 ngày.", [noise, chunk], 0.4, frozenset({"g"})).endswith("[2].")


def test_strip_citations_and_markdown():
    assert strip_citations("**Huế** đẹp [1][2] . Rất * *cổ* * [3, 4].") == "Huế đẹp. Rất cổ."


# ---------------------------------------------------------------- đáp án dùng được


@pytest.mark.parametrize("text", [
    "Theo tài liệu, Huế là kinh đô.", "Ngữ cảnh trên không nêu năm.", "Mức ý nghĩa mong muốn (Î±) là 5%.",
    "Huế là kinh đô. Họ nhấn mạnh rằng hành động này là", "Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này.",
    "từ " * 201 + ".", ""])
def test_bad_answers_rejected(text):
    assert not usable_answer(text)


def test_chatbot_voice_rejected_only_for_expert():
    text = "Là một mô hình ngôn ngữ AI, tôi không có ý kiến cá nhân."
    assert not usable_answer(text, by_chatbot=True)
    assert usable_answer("Triển lãm 'Mẹ tôi' mở cửa hôm nay.")


@pytest.mark.parametrize("text, cut", [
    ("Phạt tiền từ 100.000 đồng đến 200.000 đồng", False), ("Kết quả là", True), ("Câu một. Trước nhà Tần, nhiều", True),
    ("Câu một. Câu hai.", False)])
def test_is_truncated(text, cut):
    assert is_truncated(text) is cut


# ---------------------------------------------------------------- viQuAD


def test_viquad_uses_source_sentence_when_it_stands_alone():
    r = viquad("Huế là kinh đô của triều đại nào?", "nhà Nguyễn", HUE.text)
    assert viquad_answer(r) == HUE.text
    assert cite_viquad(r, [P("x1", "Đoạn nhiễu."), P("g1", HUE.text)]) == HUE.text[:-1] + " [2]."
    assert cite_viquad(r, [P("x1", "Đoạn nhiễu.")]) is None  # đoạn gold không nằm trong ngữ cảnh


def test_viquad_dangling_sentence_falls_back_to_short_answer():
    r = viquad("Ông sinh ra ở thành phố nào?", "thành phố Huế", "Ông sinh ra ở thành phố Huế.")
    assert viquad_answer(r) == "Thành phố Huế"


def test_viquad_broken_answer_dropped():
    assert viquad_answer(viquad("Kinh đô nào?", "đô của nh", HUE.text)) is None


# ---------------------------------------------------------------- rò rỉ + chọn mẫu


def test_drop_passages():
    r = viquad("q?", "nhà Nguyễn", HUE.text)
    assert drop_passages(r, frozenset({"g1"})) is None
    assert [p.id for p in drop_passages(r, frozenset({"x1"})).passages] == ["g1"]
    assert drop_passages(r, frozenset()) is r


def S(kind: str, mode: str, n: int, group: str | None = None) -> Sample:
    return Sample(id=f"{n}-{kind}-{mode}", kind=kind, mode=mode, query_id=str(n), question="q", system="s",
                  instruction="i", output="o", passages=[], group=group or f"g{n}")


def test_select_disjoint_groups_and_single_use():
    pools = {("viquad", "given"): [S("viquad", "given", n, f"g{n // 2}") for n in range(12)],
             ("viquad", "retrieved"): [S("viquad", "retrieved", n, f"g{n // 2}") for n in range(12)]}
    out = select(pools, {("viquad", "given"): (4, 1), ("viquad", "retrieved"): (4, 1)})
    assert [len(out[k]) for k in ("train", "holdout")] == [8, 2]
    assert not {s.group for s in out["train"]} & {s.group for s in out["holdout"]}
    ids = [s.query_id for part in out.values() for s in part]
    assert len(ids) == len(set(ids))


def test_select_reports_shortfall():
    with pytest.raises(ValueError, match="chỉ có 3/5"):
        select({("bkai", "given"): [S("bkai", "given", n) for n in range(3)]}, {("bkai", "given"): (5, 0)})


def test_quotas():
    train, holdout = (sum(v[i] for v in QUOTAS.values()) for i in (0, 1))
    refusals = sum(v[0] for k, v in QUOTAS.items() if k[0] in REFUSALS)
    assert (train, holdout) == (RagSFTConfig().n_train, 150)
    assert 0.25 <= refusals / train <= 0.30


def test_review_has_reason_for_every_excluded_question():
    assert len(EXCLUDED) == 245 and all(r and q.startswith("viQuAD-") for q, r in EXCLUDED.items())


# ---------------------------------------------------------------- cấu hình


def test_config_differs_from_m5_only_where_declared():
    changed = {k for k, v in RagSFTConfig().to_dict().items() if SFTConfig().to_dict()[k] != v}
    assert changed == {"system_prompt", "max_seq_length", "n_train", "per_device_train_batch_size",
                       "per_device_eval_batch_size", "eval_steps", "save_steps", "logging_steps", "dry_run_eval_samples"}
    kw = RagSFTConfig().training_kwargs("out")
    assert set(kw) == set(SFTConfig().training_kwargs("out")) and kw["train_sampling_strategy"] == "random"


def test_rag_config_from_meta():
    cfg = rag_config({"system_prompt": "hệ thống", "counts": {"train": 2600}})
    assert cfg.steps_per_epoch() == 325 and cfg.run_name(True) == "ragsft-r16-n2600-s42-dryrun"
    with pytest.raises(ValueError):
        rag_config({"counts": {"train": 1}})


def test_export_names_do_not_overwrite_m5():
    assert not set(RAG_EXPORT_NAMES.gguf.values()) & set(EXPORT_NAMES.gguf.values())
    assert not set(RAG_EXPORT_NAMES.ollama.values()) & set(EXPORT_NAMES.ollama.values())


def test_config_loads_without_local_only_modules():
    """Trên Colab chỉ có `training/*`: config không được kéo theo agents/data/eval/core."""
    code = ("import sys; import training.rag_sft.config; "
            "print([m for m in ('agents','data','eval','core','retriever') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT / "src", capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_retrieved_missing_removes_gold_and_answer_chunks():
    from core.config import load_config

    r = viquad("Huế là kinh đô của triều đại nào?", "kinh đô của nhà Nguyễn", HUE.text)
    hits = {r.id: [P("g1#0", HUE.text, passage_id="g1"), P("z#0", "Đây là kinh đô của nhà Nguyễn.", passage_id="z")]
            + [P(f"n{i}#0", f"Đoạn nhiễu số {i}.", passage_id=f"n{i}") for i in range(5)]}
    ctx = list(build.retrieved_contexts("missing", [r], hits, frozenset({"n0"}), load_config()))
    assert [p.id for p in ctx[0][1]] == ["n1#0", "n2#0", "n3#0", "n4#0"]
