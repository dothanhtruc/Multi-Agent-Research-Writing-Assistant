"""M6c trên dữ liệu đã dựng (data/processed/m6c_rag_sft): khớp Writer lúc chạy, không rò rỉ val/test, đúng fingerprint."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import zipfile
from collections import Counter

import pytest

from agents.common import REFUSAL_TEXT
from agents.writer import Writer
from core.config import PROJECT_ROOT, load_config
from core.llm import FakeLLM
from data import load_vietnamese_rag
from data.store import dataset_dir
from data.vietnamese_rag import group_key
from training import bundle, sft_data
from training.rag_sft import build
from training.rag_sft.config import (BUNDLE_ROOT, DATA_SUBDIR, FINGERPRINT_FILE, SPLITS, TOKEN_STATS_FILE, rag_config)
from training.rag_sft.review import EXCLUDED

RESULTS = PROJECT_ROOT / "docs" / "results"
EVAL_SETS = [RESULTS / "m6_eval_set.json", RESULTS / "m6a_dev_set.json"]
CFG = load_config(PROJECT_ROOT / "configs" / "m6b.yaml")
DATA = dataset_dir(build.DATASET, CFG)

pytestmark = [pytest.mark.data,
              pytest.mark.skipif(not (DATA / "meta.json").exists(), reason="chưa chạy scripts/m6c_build_data.py")]


@pytest.fixture(scope="module")
def records() -> dict[str, list[dict]]:
    return {s: sft_data.read_jsonl(DATA / f"{s}.jsonl") for s in SPLITS}


@pytest.fixture(scope="module")
def contexts() -> dict[str, dict]:
    with open(DATA / "contexts.jsonl", encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


@pytest.fixture(scope="module")
def meta() -> dict:
    return json.loads((DATA / "meta.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def train_split():
    return {r.id: r for r in load_vietnamese_rag("train", cfg=CFG)}


def everything(records) -> list[dict]:
    return [r for part in records.values() for r in part]


def test_matches_committed_fingerprint(records, meta):
    fp = json.loads((RESULTS / FINGERPRINT_FILE).read_text(encoding="utf-8"))
    for name in SPLITS:
        assert fp["splits"][name] == {"count": len(records[name]),
                                      "ids_sha256": sft_data.ids_sha256(r["id"] for r in records[name]),
                                      "records_sha256": sft_data.records_sha256(records[name])}
        assert Counter(f"{r['kind']}/{r['mode']}" for r in records[name]) == meta["composition"][name]


def test_training_text_equals_writer_run(records, contexts, meta):
    """Chạy lại Writer.run thật trên từng ngữ cảnh: chuỗi gửi cho LLM phải trùng chuỗi train từng ký tự, và Writer nhận
    câu trả lời mục tiêu nguyên vẹn (không bị hậu xử lý sửa, trích dẫn hợp lệ, từ chối được nhận ra)."""
    assert set(contexts) == {r["id"] for r in everything(records)}
    for r in everything(records):
        query, passages = build.context_query(contexts[r["id"]])
        llm = FakeLLM(responses=[r["output"]])
        draft = Writer(llm, cfg=CFG).run(query, passages)
        prompt, params = llm.calls[0]
        assert (params["system"], prompt) == (meta["system_prompt"], sft_data.user_content(r)), r["id"]
        assert draft.text == r["output"], r["id"]


def test_ollama_and_hf_strings_are_identical(records, meta, qwen_tokenizer):
    for r in records["holdout"]:
        msgs = sft_data.to_messages(r, meta["system_prompt"])[:2]
        assert qwen_tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) == \
            sft_data.render_prompt(meta["system_prompt"], sft_data.user_content(r))


# ---------------------------------------------------------------- không rò rỉ


def test_only_train_questions(records, train_split):
    other = {r.id for s in ("val", "test") for r in load_vietnamese_rag(s, cfg=CFG)}
    used = {r["query_id"] for r in everything(records)}
    assert used <= set(train_split) and not used & other


def test_no_question_text_from_val_or_test(contexts):
    def norm(t):
        return re.sub(r"\W+", " ", t.lower()).strip()

    other = {norm(r.question) for s in ("val", "test") for r in load_vietnamese_rag(s, cfg=CFG)}
    assert not {norm(c["question"]) for c in contexts.values()} & other


def test_no_passage_of_eval_sets(contexts):
    banned = build.eval_passage_ids(EVAL_SETS)
    assert len(banned) == 715
    for c in contexts.values():
        assert not {p["metadata"].get("passage_id", p["id"]) for p in c["passages"]} & banned, c["id"]


def test_holdout_disjoint_from_train(records, train_split):
    groups = {k: {group_key(train_split[r["query_id"]]) for r in v} for k, v in records.items()}
    assert not groups["train"] & groups["holdout"]


# ---------------------------------------------------------------- câu trả lời mục tiêu


def test_targets(records, contexts, train_split):
    for r in everything(records):
        rec, n = train_split[r["query_id"]], len(contexts[r["id"]]["passages"])
        if r["kind"] in build.REFUSALS:
            assert r["output"] == REFUSAL_TEXT
            assert rec.answerable == (r["kind"] == "missing")
            continue
        assert rec.answerable
        ks = [int(k) for k in re.findall(r"\[(\d+)\]", r["output"])]
        assert ks and all(1 <= k <= n for k in ks), r["id"]
        assert "Tôi không tìm thấy" not in r["output"]


def test_missing_context_has_no_gold(records, contexts, train_split):
    for r in everything(records):
        if r["kind"] == "missing":
            gold = train_split[r["query_id"]].passages[0].id
            assert gold not in {p["metadata"].get("passage_id", p["id"]) for p in contexts[r["id"]]["passages"]}


def test_excluded_questions_not_used(records):
    assert not {r["query_id"] for r in everything(records) if r["kind"] == "adversarial"} & set(EXCLUDED)


def test_citations_not_stuck_on_first_passage(records):
    first = Counter(re.search(r"\[(\d+)\]", r["output"]).group(1) for r in records["train"]
                    if r["kind"] not in build.REFUSALS and r["mode"] == "retrieved")
    assert max(first.values()) / sum(first.values()) < 0.3


# ---------------------------------------------------------------- bundle + ô dữ liệu của notebook


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bundle_dir(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("m6c")
    out, argv = tmp / "m6c_bundle.zip", sys.argv
    sys.argv = ["m6c_make_bundle.py", "--allow-dirty", "--out", str(out)]
    try:
        assert _script("m6c_make_bundle").main() == 0
    finally:
        sys.argv = argv
    with zipfile.ZipFile(out) as z:
        z.extractall(tmp / "x")
    return tmp / "x" / BUNDLE_ROOT


def test_bundle_contents(bundle_dir):
    manifest = json.loads((bundle_dir / bundle.MANIFEST_FILE).read_text(encoding="utf-8"))
    assert bundle.verify_manifest(bundle_dir, manifest) == []
    files = set(manifest["files"])
    assert {f for f in files if f.startswith("training/rag_sft/")} == {"training/rag_sft/__init__.py", "training/rag_sft/config.py"}
    assert {f for f in files if f.startswith("data/")} == {f"{DATA_SUBDIR}/{n}" for n in ("train.jsonl", "holdout.jsonl", "meta.json")}


def test_m5_bundle_unchanged_by_m6c():
    assert not any("rag_sft" in f for f in _script("m5_make_bundle").collect_sources())


def test_notebook_data_cells_run(bundle_dir, qwen_tokenizer):
    """Chạy thật ô đối chiếu dữ liệu và ô tokenize của notebook trên bundle (bỏ phần tải model)."""
    nb = json.loads((PROJECT_ROOT / "src" / "training" / "m6c_rag_sft.ipynb").read_text(encoding="utf-8"))
    cells = {c["id"]: "".join(c["source"]) for c in nb["cells"]}
    env = {"json": json, "BUNDLE_DIR": bundle_dir, "tok": qwen_tokenizer}
    exec(cells["m6c-07"], env)
    exec(cells["m6c-08"][cells["m6c-08"].index("for _rec in RECORDS"):], env)
    assert env["CFG"] == rag_config(env["META"]) and env["DATA_SUMMARY"]["train"]["n"] == 2600
    assert env["TOKEN_STATS"] == json.loads((RESULTS / TOKEN_STATS_FILE).read_text(encoding="utf-8"))
