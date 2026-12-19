"""Thống kê corpus truy xuất của Vietnamese_RAG (M2, bước phân tích trước khi chọn cấu hình).

Corpus = passages của mọi split, khử trùng theo id (sha1 nội dung). Script in ra:
  1. số passage sau khử trùng theo bộ con, phân bố độ dài theo ký tự;
  2. phân bố độ dài theo token của từng tokenizer ứng viên (chỉ cần tokenizer.json trong cache HF);
  3. ước lượng số chunk với vài chunk size;
  4. thống kê câu hỏi train/val (số gold, độ dài câu hỏi) — không đọc nhãn của test.

Chạy:  python scripts/corpus_stats.py [--json outputs/retriever/corpus_stats.json]
Cần:   pip install tokenizers  (không cần torch). Không gọi data.hub.configure_hub_cache để
       đọc tokenizer từ ~/.cache/huggingface/hub, nơi đã có sẵn.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from data import RAG_SUBSETS, SPLITS, load_vietnamese_rag

# Tokenizer đại diện cho từng họ. Ghim revision giống snapshot đã có trong cache.
TOKENIZERS: dict[str, tuple[str, str]] = {
    # XLM-R (sentencepiece 250k): bge-m3, AITeamVN/Vietnamese_Embedding, GreenNode, e5-large-instruct,
    # bge-reranker-v2-m3 đều dùng chung bộ từ vựng này.
    "xlmr": ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181"),
    # Qwen BPE 151k: Qwen3-Embedding-0.6B; cùng bộ từ vựng với Qwen2.5 (LLM của pipeline) nên
    # dùng luôn để ước lượng ngân sách context của Writer.
    "qwen": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
    "minilm": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
               "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"),
}
# Họ XLM-R còn lại: kiểm tra trên mẫu nhỏ là đếm token trùng với bge-m3.
XLMR_SIBLINGS: dict[str, str] = {
    "AITeamVN/Vietnamese_Embedding": "dea33aa1ab339f38d66ae0a40e6c40e0a9249568",
    "GreenNode/GreenNode-Embedding-Large-VN-Mixed-V1": "1d3dddb3862292dab4bd3eddf0664c0335ad5843",
    "intfloat/multilingual-e5-large-instruct": "274baa43b0e13e37fafa6428dbc7938e62e5c439",
}

CHUNK_SIZES = (128, 256, 384, 512, 1024)  # token XLM-R
OVERLAP_FRAC = 0.125                       # overlap = 1/8 chunk size
CHAR_THRESHOLDS = (128, 512, 2048, 8192)   # ngưỡng token để báo % passage vượt


def _load_tokenizer(repo_id: str, revision: str):
    from huggingface_hub import try_to_load_from_cache
    from tokenizers import Tokenizer

    path = try_to_load_from_cache(repo_id, "tokenizer.json", revision=revision)
    if not isinstance(path, str):
        return None
    tok = Tokenizer.from_file(path)
    tok.no_truncation()
    tok.no_padding()
    return tok


def _count_tokens(tok, texts: list[str], batch: int = 256) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch):
        enc = tok.encode_batch(texts[i : i + batch], add_special_tokens=False)
        out.extend(len(e.ids) for e in enc)
    return np.array(out, dtype=np.int64)


def n_chunks(n_tokens: np.ndarray, size: int, overlap: int) -> np.ndarray:
    """Số chunk khi cắt cửa sổ trượt `size` token, bước `size - overlap` (passage ngắn = 1 chunk)."""
    step = size - overlap
    extra = np.ceil(np.maximum(n_tokens - size, 0) / step).astype(np.int64)
    return 1 + extra


def _pct(a: np.ndarray, q: float) -> int:
    return int(np.percentile(a, q)) if len(a) else 0


def _norm_for_dup(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def build_corpus():
    """Đọc mọi split → corpus khử trùng theo id + câu hỏi train/val (không giữ nhãn test)."""
    corpus: dict[str, str] = {}
    subsets_of: dict[str, set[str]] = defaultdict(set)
    gold_of: dict[str, set[str]] = defaultdict(set)  # passage id → các split có câu hỏi nhận nó làm gold
    occurrences = Counter()
    questions: dict[str, list] = {}
    for split in SPLITS:
        recs = load_vietnamese_rag(split)
        for r in recs:
            for p in r.passages:
                corpus.setdefault(p.id, p.text)
                subsets_of[p.id].add(r.subset)
                occurrences[p.id] += 1
            for g in r.gold_passage_ids:
                gold_of[g].add(split)
        if split != "test":
            questions[split] = recs
    return corpus, subsets_of, gold_of, occurrences, questions


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", type=Path, help="ghi toàn bộ số liệu ra file JSON")
    args = ap.parse_args()
    report: dict = {}
    t0 = time.perf_counter()

    corpus, subsets_of, gold_of, occurrences, questions = build_corpus()
    ids = sorted(corpus)
    texts = [corpus[i] for i in ids]
    # Passage thuộc nhiều bộ con thì gán bộ con đầu tiên theo thứ tự RAG_SUBSETS (báo riêng số này).
    subset_arr = np.array([next(s for s in RAG_SUBSETS if s in subsets_of[i]) for i in ids])
    multi_subset = sum(1 for i in ids if len(subsets_of[i]) > 1)
    chars = np.array([len(t) for t in texts], dtype=np.int64)
    print(f"Đọc dữ liệu: {time.perf_counter() - t0:.1f}s")

    # ------------------------------------------------------------ 1. corpus theo ký tự
    print("\n## 1. Corpus sau khử trùng (theo ký tự)\n")
    print(f"Tổng lượt passage trong dữ liệu: {sum(occurrences.values()):,} → {len(ids):,} passage khác nhau; "
          f"{multi_subset} passage thuộc >1 bộ con")
    dup_groups = Counter(_norm_for_dup(t) for t in texts)
    near_dup = sum(c - 1 for c in dup_groups.values() if c > 1)
    print(f"Trùng sau khi gộp hoa/thường + khoảng trắng: {near_dup} passage (id khác nhưng nội dung gần như y hệt)")
    tiny = int((chars < 30).sum())
    print(f"Passage < 30 ký tự: {tiny}\n")
    print("| Bộ con | Passage | Là gold | Tổng ký tự | Trung bình | Trung vị | p90 | p99 | Max |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    report["corpus"] = {}
    for s in (*RAG_SUBSETS, "ALL"):
        m = np.ones(len(ids), bool) if s == "ALL" else subset_arr == s
        c = chars[m]
        n_gold = sum(1 for i, ok in zip(ids, m) if ok and i in gold_of)
        row = dict(passages=int(m.sum()), gold=n_gold, total_chars=int(c.sum()), mean=int(c.mean()),
                   median=_pct(c, 50), p90=_pct(c, 90), p99=_pct(c, 99), max=int(c.max()))
        report["corpus"][s] = row
        print(f"| {s} | {row['passages']:,} | {n_gold:,} | {row['total_chars']:,} | {row['mean']:,} | "
              f"{row['median']:,} | {row['p90']:,} | {row['p99']:,} | {row['max']:,} |")

    # ------------------------------------------------------------ 2. token
    print("\n## 2. Độ dài theo token\n")
    tokens: dict[str, np.ndarray] = {}
    for fam, (repo, rev) in TOKENIZERS.items():
        tok = _load_tokenizer(repo, rev)
        if tok is None:
            print(f"(bỏ qua {fam}: không có tokenizer.json của {repo} trong cache)")
            continue
        t1 = time.perf_counter()
        tokens[fam] = _count_tokens(tok, texts)
        print(f"Tokenizer {fam} ({repo}): {time.perf_counter() - t1:.1f}s, "
              f"{chars.sum() / tokens[fam].sum():.2f} ký tự/token")

    if "xlmr" in tokens:
        sample = texts[:: max(1, len(texts) // 300)]
        ref = _count_tokens(_load_tokenizer(*TOKENIZERS["xlmr"]), sample)
        for repo, rev in XLMR_SIBLINGS.items():
            tok = _load_tokenizer(repo, rev)
            if tok is None:
                continue
            same = np.array_equal(_count_tokens(tok, sample), ref)
            print(f"  {repo}: số token {'TRÙNG' if same else 'KHÁC'} bge-m3 trên {len(sample)} passage mẫu")

    report["tokens"] = {}
    for fam, tk in tokens.items():
        print(f"\n### {fam}\n")
        hdr = " | ".join(f">{t}" for t in CHAR_THRESHOLDS)
        print(f"| Bộ con | Trung vị | p90 | p99 | Max | Tổng token | {hdr} |")
        print("|---|---:|---:|---:|---:|---:|" + "---:|" * len(CHAR_THRESHOLDS))
        report["tokens"][fam] = {}
        for s in (*RAG_SUBSETS, "ALL"):
            m = np.ones(len(ids), bool) if s == "ALL" else subset_arr == s
            t = tk[m]
            over = {f">{th}": round(100 * float((t > th).mean()), 1) for th in CHAR_THRESHOLDS}
            row = dict(median=_pct(t, 50), p90=_pct(t, 90), p99=_pct(t, 99), max=int(t.max()),
                       total=int(t.sum()), pct_over=over)
            report["tokens"][fam][s] = row
            print(f"| {s} | {row['median']:,} | {row['p90']:,} | {row['p99']:,} | {row['max']:,} | "
                  f"{row['total']:,} | " + " | ".join(f"{v}%" for v in over.values()) + " |")

    # ------------------------------------------------------------ 3. số chunk
    if "xlmr" in tokens:
        tk = tokens["xlmr"]
        print(f"\n## 3. Ước lượng số chunk (token XLM-R, cửa sổ trượt, overlap = {OVERLAP_FRAC:.3f} × size)\n")
        print("| Chunk size | Overlap | " + " | ".join(RAG_SUBSETS) + " | Tổng | Chunk/passage | "
              "Token phải encode | Bộ nhớ vector fp32 (1024 chiều) |")
        print("|---:|---:|" + "---:|" * (len(RAG_SUBSETS) + 4))
        report["chunks"] = {}
        for size in CHUNK_SIZES:
            ov = int(size * OVERLAP_FRAC)
            nc = n_chunks(tk, size, ov)
            per = {s: int(nc[subset_arr == s].sum()) for s in RAG_SUBSETS}
            total = int(nc.sum())
            encoded = int(np.minimum(tk, size).sum() + (nc - 1).sum() * size)  # xấp xỉ, chunk cuối có thể ngắn hơn
            mem_mb = total * 1024 * 4 / 2**20
            report["chunks"][size] = dict(overlap=ov, per_subset=per, total=total, tokens_encoded=encoded,
                                          vec_mb=round(mem_mb, 1))
            print(f"| {size} | {ov} | " + " | ".join(f"{per[s]:,}" for s in RAG_SUBSETS) +
                  f" | {total:,} | {total / len(ids):.2f} | {encoded:,} | {mem_mb:.0f} MB |")
        # đuôi dài: passage khổng lồ chiếm bao nhiêu chunk
        nc = n_chunks(tk, 256, 32)
        top = np.argsort(-tk)[:20]
        share = nc[top].sum() / nc.sum()
        print(f"\n20 passage dài nhất chiếm {100 * share:.1f}% số chunk (size 256). Dài nhất: "
              f"{tk[top[0]]:,} token, bộ con {subset_arr[top[0]]}.")

    # ------------------------------------------------------------ 4. câu hỏi train/val
    print("\n## 4. Câu hỏi train/val (test không được đọc nhãn ở đây)\n")
    q_tok = _load_tokenizer(*TOKENIZERS["xlmr"]) if "xlmr" in tokens else None
    print("| Split | Bộ con | Câu hỏi | Trả lời được | Gold/câu TB | Gold/câu max | Token câu hỏi (trung vị/p95) |")
    print("|---|---|---:|---:|---:|---:|---:|")
    report["questions"] = {}
    for split, recs in questions.items():
        for s in (*RAG_SUBSETS, "ALL"):
            rs = recs if s == "ALL" else [r for r in recs if r.subset == s]
            ans = [r for r in rs if r.answerable]
            ng = np.array([len(r.gold_passage_ids) for r in ans]) if ans else np.array([0])
            qt = _count_tokens(q_tok, [r.question for r in rs]) if q_tok else np.array([0])
            row = dict(n=len(rs), answerable=len(ans), gold_mean=round(float(ng.mean()), 2),
                       gold_max=int(ng.max()), q_tok_median=_pct(qt, 50), q_tok_p95=_pct(qt, 95))
            report["questions"][f"{split}/{s}"] = row
            print(f"| {split} | {s} | {row['n']:,} | {row['answerable']:,} | {row['gold_mean']} | "
                  f"{row['gold_max']} | {row['q_tok_median']}/{row['q_tok_p95']} |")

    # Gold của val có nằm trong corpus không (luôn đúng theo cách dựng, kiểm tra cho chắc)
    missing = sum(1 for r in questions.get("val", []) for g in r.gold_passage_ids if g not in corpus)
    print(f"\nGold của val không có trong corpus: {missing}")
    print(f"Tổng thời gian: {time.perf_counter() - t0:.1f}s")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Đã ghi {args.json}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
