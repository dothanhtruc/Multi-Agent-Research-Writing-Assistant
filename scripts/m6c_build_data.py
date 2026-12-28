"""M6c: dựng dữ liệu SFT dạng RAG từ phần train của Vietnamese_RAG (docs/design-decisions.md mục 11.3).

    python scripts/m6c_build_data.py --retrieve   # một lần, ~5 phút trên CPU → retrieval.jsonl
    python scripts/m6c_build_data.py              # → data/processed/m6c_rag_sft/ + docs/results/m6c_*.json
    python scripts/m6c_build_data.py --check      # dựng lại, so với fingerprint đã commit, không ghi gì
    python scripts/m6c_build_data.py --version 2  # bản 2 (mục 11.4), cần chạy scripts/m6c_self_answers.py trước;
                                                  # → data/processed/m6c_rag_sft_v2/ + docs/results/m6c_v2_*.json

Ghi ra data/processed/m6c_rag_sft/:
    train.jsonl, holdout.jsonl   bản ghi SFT (id, instruction, input, output + loại mẫu), đưa lên Colab
    contexts.jsonl               câu hỏi + passages của từng mẫu, để test render lại bằng Writer; không đưa lên Colab
    meta.json                    system prompt, prompt Writer, seed, số mẫu
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from agents.prompts import load_template
from core.config import PROJECT_ROOT, Config, load_config
from data import load_vietnamese_rag
from data.hub import REVISIONS, configure_hub_cache
from data.store import META_FILE, dataset_dir
from training import sft_data
from training.rag_sft import build, v2
from training.rag_sft.config import SPLITS, VERSIONS, RagSFTConfig
from training.rag_sft.review import EXCLUDED

RESULTS = PROJECT_ROOT / "docs" / "results"
CONFIG = PROJECT_ROOT / "configs" / "m6b.yaml"
EVAL_SETS = (RESULTS / "m6_eval_set.json", RESULTS / "m6a_dev_set.json")
HITS_FILE = "retrieval.jsonl"
CONTEXTS_FILE = "contexts.jsonl"
ANSWERS_FILE = RESULTS / "m6c_v2_expert_answers.jsonl"


def load_tokenizer(cfg: Config) -> Any:
    configure_hub_cache(cfg)
    import transformers

    sft = RagSFTConfig()
    return transformers.AutoTokenizer.from_pretrained(sft.base_model, revision=sft.base_revision, local_files_only=True)


def retrieve(cfg: Config) -> dict[str, list[Any]]:
    from retriever import get_retriever

    banned = build.eval_passage_ids(EVAL_SETS)
    recs = [r for r in load_vietnamese_rag("train", cfg=cfg)
            if build.drop_passages(r, banned) is not None and build.needs_retrieval(r)]
    rt, t0, hits = get_retriever(cfg), time.time(), {}
    for i in range(0, len(recs), 64):
        chunk = recs[i : i + 64]
        hits.update(zip((r.id for r in chunk), rt.retrieve_batch([r.question for r in chunk], build.RETRIEVE_K)))
        print(f"  {len(hits)}/{len(recs)} câu, {time.time() - t0:.0f} s", flush=True)
    return hits


def count_tokens(tok: Any):
    def count(samples: list[build.Sample]) -> list[int]:
        out = []
        for i in range(0, len(samples), 1000):
            part = samples[i : i + 1000]
            out += [e.length for e in sft_data.build_examples([s.to_record() for s in part], tok, part[0].system)]
        return out
    return count


def build_all(cfg: Config, hits: dict[str, list[Any]], tok: Any, version: int = 1) -> tuple[dict[str, list[build.Sample]], dict[str, Any]]:
    sft = RagSFTConfig()
    banned = build.eval_passage_ids(EVAL_SETS)
    records, extra = load_vietnamese_rag("train", cfg=cfg), {}
    if version == 1:
        pools, quotas = build.build_pools(records, hits, banned, cfg, sft.seed), build.QUOTAS
    else:
        text = ANSWERS_FILE.read_text(encoding="utf-8")
        answers = {r["id"]: r["answer"] for r in map(json.loads, text.splitlines())}
        pools, quotas = v2.build_pools(records, hits, answers, banned, cfg, sft.seed), v2.QUOTAS
        extra = {"version": version, "expert_answers_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    pools, too_long = build.apply_token_limit(pools, count_tokens(tok), sft.max_seq_length)
    splits = build.select(pools, quotas)
    systems = {s.system for part in splits.values() for s in part}
    if len(systems) != 1:
        raise SystemExit(f"system prompt không duy nhất: {len(systems)}")
    meta = {
        "dataset": "sailor2/Vietnamese_RAG", "revision": REVISIONS["sailor2/Vietnamese_RAG"], "license": "Apache-2.0",
        "source_split": "train", "seed": sft.seed, "max_seq_length": sft.max_seq_length,
        "writer_template": load_template(cfg.agents.writer.template).info,
        "system_prompt": systems.pop(),
        "counts": {k: len(splits[k]) for k in SPLITS},
        "composition": {k: build.composition(splits[k]) for k in SPLITS},
        "pools": {"/".join(k): len(v) for k, v in pools.items()},
        "dropped_too_long": too_long,
        "excluded_adversarial": len(EXCLUDED),
        "banned_eval_passages": len(banned),
        "retrieval_sha256": build.hits_fingerprint(hits),
        **extra,
    }
    return splits, meta


def fingerprint(splits: dict[str, list[build.Sample]], meta: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for name in SPLITS:
        recs = [s.to_record() for s in splits[name]]
        out[name] = {"count": len(recs), "ids_sha256": sft_data.ids_sha256(r["id"] for r in recs),
                     "records_sha256": sft_data.records_sha256(recs)}
    return {**meta, "splits": out}


def token_stats(splits: dict[str, list[build.Sample]], meta: dict[str, Any], tok: Any) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    for name in SPLITS:
        ex = sft_data.build_examples([s.to_record() for s in splits[name]], tok, meta["system_prompt"])
        stats[name] = sft_data.token_summary(ex, thresholds=(1024, 1536, 1792, 2048))
    by_kind: dict[str, list[int]] = {}
    for s in splits["train"]:
        by_kind.setdefault(f"{s.kind}/{s.mode}", []).append(s.n_tokens)
    stats["train_mean_tokens_by_kind"] = {k: round(sum(v) / len(v)) for k, v in sorted(by_kind.items())}
    return stats


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"→ {path.relative_to(PROJECT_ROOT)}")


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieve", action="store_true", help="chạy retriever cho câu hỏi train rồi dừng")
    parser.add_argument("--check", action="store_true", help="dựng lại và so với fingerprint đã commit")
    parser.add_argument("--version", type=int, choices=sorted(VERSIONS), default=1, help="bản dữ liệu (mặc định 1)")
    args = parser.parse_args()
    files = VERSIONS[args.version]
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(CONFIG)
    out, hits_path = dataset_dir(files.dataset, cfg), dataset_dir(build.DATASET, cfg) / HITS_FILE  # truy xuất dùng chung

    if args.retrieve:
        build.write_hits(hits_path, retrieve(cfg))
        print(f"→ {hits_path}")
        return 0
    if not hits_path.exists():
        raise SystemExit(f"chưa có {hits_path}: chạy --retrieve trước")
    tok = load_tokenizer(cfg)
    splits, meta = build_all(cfg, build.read_hits(hits_path), tok, args.version)
    fp = fingerprint(splits, meta)
    if args.check:
        saved = json.loads((RESULTS / files.fingerprint).read_text(encoding="utf-8"))
        if fp != saved:
            raise SystemExit(f"KHÁC {files.fingerprint}: {[k for k in fp if fp[k] != saved.get(k)]}")
        print(f"khớp {files.fingerprint}: {meta['counts']}")
        return 0
    for name in SPLITS:
        write_rows(out / f"{name}.jsonl", [s.to_record() for s in splits[name]])
    write_rows(out / CONTEXTS_FILE, [s.to_context() for name in SPLITS for s in splits[name]])
    write_json(out / META_FILE, meta)
    write_json(RESULTS / files.fingerprint, fp)
    stats = token_stats(splits, meta, tok)
    write_json(RESULTS / files.token_stats, stats)
    t = stats["train"]
    print(f"train {t['n']} mẫu, {t['tokens_total']:,} token ({t['tokens_completion']:,} tính loss), TB {t['total']['mean']}, "
          f"max {t['total']['max']}; holdout {stats['holdout']['n']} mẫu")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
