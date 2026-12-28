"""M6c bản 2: model gốc tự trả lời câu expert của phần train; giữ câu tốt nhất làm đáp án SFT (docs mục 11.4).

    python scripts/m6c_self_answers.py            # cần Ollama; ~2-3 giờ, ngắt thì chạy lại cùng lệnh để làm tiếp
    python scripts/m6c_self_answers.py --select   # chỉ lọc lại từ file thô, không gọi LLM

File thô (mọi lượt sinh, không commit): data/processed/m6c_rag_sft_v2/expert_raw.jsonl.
Đáp án được chọn (commit, vì lấy mẫu trên GPU không tái lập từng chữ): docs/results/m6c_v2_expert_answers.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

from agents.writer import Writer
from core.config import PROJECT_ROOT, load_config
from core.llm import FakeLLM, get_llm
from data import load_vietnamese_rag
from data.store import dataset_dir
from training.rag_sft import build, self_answers as sa, v2

RESULTS = PROJECT_ROOT / "docs" / "results"
EVAL_SETS = (RESULTS / "m6_eval_set.json", RESULTS / "m6a_dev_set.json")
ANSWERS = RESULTS / "m6c_v2_expert_answers.jsonl"
MODEL = "qwen2.5-3b-llamacpp:q4_K_M"  # = L, mốc "trước fine-tune"
TARGET = 410                           # cần 396 (380 train + 16 holdout) + dự phòng
SEED = 42


def read_raw(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:   # dòng cuối ghi dở khi bị ngắt
            continue
        out[r["id"]] = r["answers"]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--select", action="store_true", help="không gọi LLM, chỉ lọc lại file thô")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(PROJECT_ROOT / "configs" / "m6b.yaml", overrides={"llm": {"model": MODEL}})
    clean = v2.clean_records(load_vietnamese_rag("train", cfg=cfg), build.eval_passage_ids(EVAL_SETS))
    raw_path = dataset_dir(v2.DATASET, cfg) / "expert_raw.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw, writer, llm = read_raw(raw_path), Writer(FakeLLM(), cfg=cfg), None
    chosen, reasons, tried, t0 = [], Counter(), 0, time.time()
    for rec, ctx in v2.expert_contexts(clean, cfg, SEED):
        if len(chosen) == TARGET:
            break
        prompt, shown = v2.render(writer, rec, ctx)
        if rec.id not in raw:
            if args.select:
                break
            llm = llm or get_llm(cfg)
            raw[rec.id] = [llm.generate(prompt.user, system=prompt.system, temperature=sa.TEMPERATURE, seed=SEED + k,
                                        max_tokens=cfg.agents.writer.max_tokens) for k in range(sa.N_SAMPLES)]
            with open(raw_path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({"id": rec.id, "answers": raw[rec.id]}, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
        tried += 1
        reasons.update(sa.score_self_answer(rec, r, shown)[1] or "đạt" for r in raw[rec.id])
        best = sa.pick_best(rec, raw[rec.id], shown)
        if best:
            chosen.append({"id": rec.id, "answer": best.text, "key_points": round(best.key_points, 3),
                           "copied": round(best.copied, 3)})
        if llm and tried % 10 == 0:
            print(f"{tried} câu hỏi, {len(chosen)}/{TARGET} dùng được, {time.time() - t0:.0f} s", flush=True)
    chosen.sort(key=lambda r: r["id"])
    ANSWERS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen), encoding="utf-8", newline="\n")
    print(f"→ {ANSWERS.relative_to(PROJECT_ROOT)}: {len(chosen)} đáp án từ {tried} câu hỏi; từng lượt sinh: {dict(reasons)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
