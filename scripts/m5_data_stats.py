"""M5: fingerprint split vi-alpaca và thống kê độ dài token (tokenizer Qwen2.5 + chat template đã chốt).

    python scripts/m5_data_stats.py
    → docs/results/m5_data_fingerprint.json   (số dòng, sha256 id và nội dung từng split)
    → docs/results/m5_token_stats.json        (phân bố độ dài, mẫu bị bỏ, tập con 12k chọn theo seed)

Cần data/processed/vi_alpaca (scripts/prepare_data.py). Lần đầu tải tokenizer (~11 MB) ở revision ghim vào
data/raw/hub; không tải trọng số model. Notebook Colab tính lại các con số này trên dữ liệu trong bundle và dừng
nếu lệch, nên chạy lại script này (và đóng gói lại bundle) mỗi khi đổi dữ liệu, tokenizer hay cấu hình.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.config import PROJECT_ROOT, Config, load_config
from data import load_vi_alpaca
from data.hub import configure_hub_cache
from data.store import META_FILE, dataset_dir
from training import sft_data
from training.train_config import SFTConfig

OUT_DIR = PROJECT_ROOT / "docs" / "results"
FINGERPRINT_FILE = "m5_data_fingerprint.json"
TOKEN_STATS_FILE = "m5_token_stats.json"
SPLITS = ("train", "val", "test")


def fingerprint(cfg: Config) -> dict[str, Any]:
    meta = json.loads((dataset_dir("vi_alpaca", cfg) / META_FILE).read_text(encoding="utf-8"))
    splits: dict[str, Any] = {}
    for split in SPLITS:
        recs = load_vi_alpaca(split, cfg)
        if len(recs) != meta["counts"][split]:
            raise SystemExit(f"{split}: {len(recs)} dòng ≠ meta.json {meta['counts'][split]}")
        splits[split] = {
            "count": len(recs),
            "ids_sha256": sft_data.ids_sha256(r.id for r in recs),
            "records_sha256": sft_data.records_sha256(recs),
            "first_id": recs[0].id,
            "last_id": recs[-1].id,
        }
    return {
        "dataset": meta["repo_id"],
        "revision": meta["revision"],
        "seed": meta["seed"],
        "split_rule": meta["split_rule"],
        "splits": splits,
        "how": "ids_sha256 = sha256 của các id nối bằng '\\n' theo thứ tự file; records_sha256 = "
        "training.sft_data.records_sha256 (id, instruction, input, output)",
    }


def padding_fraction(lengths: list[int], batch_size: int, seed: int) -> float:
    """Tỉ lệ token padding khi ghép batch ngẫu nhiên (không group_by_length)."""
    order = lengths[:]
    random.Random(seed).shuffle(order)
    padded = sum(max(order[i : i + batch_size]) * len(order[i : i + batch_size]) for i in range(0, len(order), batch_size))
    return round(1 - sum(order) / padded, 3)


def token_stats(cfg: Config, sft: SFTConfig) -> dict[str, Any]:
    configure_hub_cache(cfg)
    import tokenizers
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(sft.base_model, revision=sft.base_revision)
    train = load_vi_alpaca("train", cfg)
    val = load_vi_alpaca("val", cfg)

    # Chat template của HF phải cho đúng chuỗi mà Ollama dựng (render_prompt).
    checked = mismatches = 0
    for rec in list(val) + list(train[:1000]):
        msgs = sft_data.to_messages(rec, sft.system_prompt)[:2]
        hf = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        mismatches += hf != sft_data.render_prompt(sft.system_prompt, sft_data.user_content(rec))
        checked += 1
    if mismatches:
        raise SystemExit(f"chat template HF khác render_prompt ở {mismatches}/{checked} mẫu")

    train_ex = sft_data.build_examples(train, tok, sft.system_prompt)
    kept, dropped = sft_data.filter_by_length(train_ex, sft.max_seq_length)
    subset = sft_data.select_subset(kept, sft.n_train, sft.seed)
    val_ex = sft_data.build_examples(val, tok, sft.system_prompt)
    _, val_dropped = sft_data.filter_by_length(val_ex, sft.max_seq_length)

    return {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tokenizer": {
            "model": sft.base_model,
            "revision": sft.base_revision,
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
        },
        "system_prompt": sft.system_prompt,
        "max_seq_length": sft.max_seq_length,
        "chat_template_check": {"checked": checked, "mismatches": mismatches},
        "train": {**sft_data.token_summary(train_ex), "n_kept": len(kept), "dropped_ids": dropped},
        "val": {**sft_data.token_summary(val_ex), "dropped_ids": val_dropped},
        "subset": {
            **sft_data.token_summary(subset),
            "n_requested": sft.n_train,
            "seed": sft.seed,
            "padding_fraction_random_batch": padding_fraction(
                [e.length for e in subset], sft.per_device_train_batch_size, sft.seed
            ),
        },
        "how": "length = token(prompt đến '<|im_start|>assistant\\n') + token(output) + 1 (<|im_end|>); "
        "mẫu dài hơn max_seq_length bị bỏ; tập con = training.sft_data.select_subset(seed)",
    }


def _write(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"→ {path.relative_to(PROJECT_ROOT)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_config()
    sft = SFTConfig()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write(args.out_dir / FINGERPRINT_FILE, fingerprint(cfg))
    stats = token_stats(cfg, sft)
    _write(args.out_dir / TOKEN_STATS_FILE, stats)

    t, s = stats["train"], stats["subset"]
    print(f"train: {t['n']} mẫu, {t['tokens_total']:,} token; > {sft.max_seq_length}: {len(t['dropped_ids'])} mẫu bị bỏ")
    print(f"tập con: {s['n']} mẫu, {s['tokens_total']:,} token ({s['tokens_completion']:,} token tính loss), "
          f"TB {s['total']['mean']}, p99 {s['total']['p99']}, max {s['total']['max']}")
    print(f"val: {stats['val']['n']} mẫu, {stats['val']['tokens_total']:,} token, max {stats['val']['total']['max']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
