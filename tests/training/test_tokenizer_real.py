"""Kiểm tra module SFT với tokenizer Qwen2.5 thật: template trùng HF, mask đúng, decode khớp chuỗi gốc.

Tự skip nếu chưa có tokenizer trong data/raw/hub (xem conftest.py).
"""

from __future__ import annotations

import pytest

from training.sft_data import IGNORE_INDEX, IM_END, build_examples, render_prompt, to_messages, user_content
from training.train_config import SFTConfig

CFG = SFTConfig()

RECORDS = [
    {"id": "alpaca-00001", "instruction": "Dịch câu sau sang tiếng Anh.", "input": "Hôm nay trời đẹp.", "output": "The weather is nice today."},
    {"id": "alpaca-00002", "instruction": "Viết một câu về Hà Nội.", "input": "", "output": "Hà Nội là thủ đô của Việt Nam.\n\n- Có Hồ Gươm."},
    {"id": "alpaca-00003", "instruction": "Tính 2 + 3.", "input": "", "output": "5"},
]


def test_hf_chat_template_matches_render_prompt(qwen_tokenizer):
    for rec in RECORDS:
        msgs = to_messages(rec, CFG.system_prompt)
        hf_prompt = qwen_tokenizer.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True)
        assert hf_prompt == render_prompt(CFG.system_prompt, user_content(rec))
        # cả hội thoại: HF thêm "<|im_end|>\n" sau lượt assistant; mình train đến hết <|im_end|> (không có "\n")
        hf_full = qwen_tokenizer.apply_chat_template(msgs, tokenize=False)
        assert hf_full == render_prompt(CFG.system_prompt, user_content(rec)) + rec["output"] + IM_END + "\n"


def test_examples_decode_to_prompt_plus_output(qwen_tokenizer):
    exs = build_examples(RECORDS, qwen_tokenizer, CFG.system_prompt)
    im_end_id = qwen_tokenizer.convert_tokens_to_ids(IM_END)
    assert im_end_id == 151645
    for rec, ex in zip(RECORDS, exs):
        prompt = render_prompt(CFG.system_prompt, user_content(rec))
        assert qwen_tokenizer.decode(list(ex.input_ids)) == prompt + rec["output"] + IM_END
        n_prompt = len(qwen_tokenizer(prompt, add_special_tokens=False)["input_ids"])
        assert ex.n_prompt == n_prompt
        assert list(ex.labels[:n_prompt]) == [IGNORE_INDEX] * n_prompt
        assert ex.labels[-1] == im_end_id
        completion = [t for t in ex.labels if t != IGNORE_INDEX]
        assert qwen_tokenizer.decode(completion) == rec["output"] + IM_END


def test_special_tokens_parsed_in_prompt(qwen_tokenizer):
    ids = qwen_tokenizer(render_prompt("S", "U"), add_special_tokens=False)["input_ids"]
    start = qwen_tokenizer.convert_tokens_to_ids("<|im_start|>")
    assert ids.count(start) == 3  # system, user, assistant: token đặc biệt, không bị tách thành ký tự
    assert ids.count(qwen_tokenizer.convert_tokens_to_ids(IM_END)) == 2


def test_pad_token_is_not_im_end(qwen_tokenizer):
    assert qwen_tokenizer.pad_token_id is not None
    assert qwen_tokenizer.pad_token_id != qwen_tokenizer.convert_tokens_to_ids(IM_END)


@pytest.mark.parametrize("system", ["Bạn là trợ lý.", CFG.system_prompt])
def test_system_prompt_cost_is_small(qwen_tokenizer, system):
    n = len(qwen_tokenizer(render_prompt(system, ""), add_special_tokens=False)["input_ids"])
    assert n < 40
