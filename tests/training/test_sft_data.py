"""Test module dữ liệu SFT (M5) bằng tokenizer giả; phần dùng tokenizer Qwen thật ở test_tokenizer_real.py."""

from __future__ import annotations

import re

import pytest

from data.schemas import AlpacaRecord
from training import sft_data
from training.sft_data import (
    DEFAULT_SYSTEM,
    IGNORE_INDEX,
    SFTCollator,
    build_examples,
    filter_by_length,
    ids_sha256,
    records_sha256,
    render_prompt,
    select_subset,
    to_messages,
    token_summary,
    user_content,
)


class FakeTokenizer:
    """Mỗi ký tự một token (ord + 10); hai token đặc biệt <|im_start|>=1, <|im_end|>=2."""

    SPECIAL = {"<|im_start|>": 1, "<|im_end|>": 2}
    pad_token_id = 0
    _split = re.compile(r"(<\|im_start\|>|<\|im_end\|>)")

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for part in self._split.split(text):
            if part in self.SPECIAL:
                ids.append(self.SPECIAL[part])
            else:
                ids.extend(10 + ord(c) for c in part)
        return ids

    def __call__(self, texts, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": [self.encode(t) for t in texts]}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.SPECIAL.get(token, -1)


REC = {"id": "alpaca-00001", "instruction": "Dịch sang tiếng Anh.", "input": "Xin chào", "output": "Hello"}
REC_NO_INPUT = {"id": "alpaca-00002", "instruction": "Kể tên một loài chim.", "input": "", "output": "Chim sẻ."}


def _records(n: int) -> list[dict]:
    return [{"id": f"alpaca-{i:05d}", "instruction": f"câu {i}", "input": "", "output": "x" * (i % 7 + 1)} for i in range(n)]


# ---------------------------------------------------------------- hội thoại


def test_user_content_joins_input_after_blank_line():
    assert user_content(REC) == "Dịch sang tiếng Anh.\n\nXin chào"
    assert user_content(REC_NO_INPUT) == "Kể tên một loài chim."


def test_record_fields_accepts_alpaca_record_and_dict():
    rec = AlpacaRecord(**REC)
    assert sft_data.record_fields(rec) == sft_data.record_fields(REC)
    assert records_sha256([rec]) == records_sha256([REC])


def test_record_fields_rejects_missing_output():
    with pytest.raises(ValueError, match="output"):
        sft_data.record_fields({"id": "a", "instruction": "x", "output": ""})


def test_to_messages_roles_and_default_system():
    msgs = to_messages(REC)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert msgs[0]["content"] == DEFAULT_SYSTEM
    assert msgs[2]["content"] == "Hello"


def test_render_prompt_is_qwen_chat_format():
    assert render_prompt("S", "U") == "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n"


# ---------------------------------------------------------------- tokenize + mask


def test_build_examples_masks_prompt_and_ends_with_im_end():
    tok = FakeTokenizer()
    (ex,) = build_examples([REC], tok, system="S")
    prompt_ids = tok.encode(render_prompt("S", user_content(REC)))
    output_ids = tok.encode("Hello")
    assert list(ex.input_ids) == prompt_ids + output_ids + [2]
    assert list(ex.labels) == [IGNORE_INDEX] * len(prompt_ids) + output_ids + [2]
    assert ex.n_prompt == len(prompt_ids)
    assert ex.n_completion == len(output_ids) + 1
    assert ex.length == len(ex.input_ids)


def test_build_examples_batches_keep_order():
    recs = _records(25)
    exs = build_examples(recs, FakeTokenizer(), batch_size=4)
    assert [e.id for e in exs] == [r["id"] for r in recs]


def test_build_examples_requires_im_end_token():
    class NoImEnd(FakeTokenizer):
        def convert_tokens_to_ids(self, token):
            return -1

    with pytest.raises(ValueError, match="im_end"):
        build_examples([REC], NoImEnd())


def test_filter_by_length_drops_not_truncates():
    exs = build_examples(_records(10), FakeTokenizer())
    limit = sorted(e.length for e in exs)[5]
    kept, dropped = filter_by_length(exs, limit)
    assert all(e.length <= limit for e in kept)
    assert any(e.length == limit for e in kept)  # đúng bằng giới hạn thì giữ
    assert len(kept) + len(dropped) == 10
    assert dropped == sorted(dropped)
    assert {e.id for e in kept}.isdisjoint(dropped)


# ---------------------------------------------------------------- tập con


def test_select_subset_deterministic_and_order_independent():
    exs = build_examples(_records(50), FakeTokenizer())
    a = select_subset(exs, 12, seed=42)
    b = select_subset(list(reversed(exs)), 12, seed=42)
    assert [e.id for e in a] == [e.id for e in b]
    assert [e.id for e in a] == sorted(e.id for e in a)
    assert len(a) == 12
    assert [e.id for e in select_subset(exs, 12, seed=7)] != [e.id for e in a]


def test_select_subset_all_when_n_large_or_none():
    exs = build_examples(_records(5), FakeTokenizer())
    assert len(select_subset(exs, None, 42)) == 5
    assert len(select_subset(exs, 99, 42)) == 5
    with pytest.raises(ValueError):
        select_subset(exs, 0, 42)


def test_select_subset_rejects_duplicate_ids():
    exs = build_examples([REC, REC], FakeTokenizer())
    with pytest.raises(ValueError, match="trùng"):
        select_subset(exs, 1, 42)


# ---------------------------------------------------------------- fingerprint + thống kê


def test_hashes_depend_on_order_and_content():
    recs = _records(3)
    assert ids_sha256(r["id"] for r in recs) != ids_sha256(r["id"] for r in reversed(recs))
    changed = [dict(recs[0], output="khác")] + recs[1:]
    assert records_sha256(recs) != records_sha256(changed)
    assert ids_sha256(r["id"] for r in recs) == ids_sha256(r["id"] for r in changed)


def test_token_summary_counts():
    exs = build_examples(_records(20), FakeTokenizer())
    s = token_summary(exs, thresholds=(60,))
    assert s["n"] == 20
    assert s["tokens_total"] == sum(e.length for e in exs) == s["tokens_prompt"] + s["tokens_completion"]
    assert s["total"]["max"] == max(e.length for e in exs)
    assert s["over"]["60"] == sum(1 for e in exs if e.length > 60)
    assert s["ids_sha256"] == ids_sha256(e.id for e in exs)


def test_percentile_nearest_rank():
    assert sft_data.percentile([1, 2, 3, 4], 0.5) == 3
    assert sft_data.percentile([1, 2, 3, 4], 0.999) == 4
    with pytest.raises(ValueError):
        sft_data.percentile([], 0.5)


def test_read_jsonl(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
    assert sft_data.read_jsonl(p) == [{"a": 1}, {"a": 2}]


# ---------------------------------------------------------------- collator


def test_collator_pads_right_with_ignore_labels():
    torch = pytest.importorskip("torch")
    col = SFTCollator(pad_token_id=0)
    batch = col([
        {"input_ids": [5, 6, 7], "labels": [IGNORE_INDEX, 6, 7], "length": 3},
        {"input_ids": [8], "labels": [8]},
    ])
    assert batch["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0]]
    assert batch["labels"].tolist() == [[IGNORE_INDEX, 6, 7], [8, IGNORE_INDEX, IGNORE_INDEX]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert batch["input_ids"].dtype == torch.long


def test_collator_rejects_mismatched_lengths():
    pytest.importorskip("torch")
    with pytest.raises(ValueError):
        SFTCollator(0)([{"input_ids": [1, 2], "labels": [1]}])
