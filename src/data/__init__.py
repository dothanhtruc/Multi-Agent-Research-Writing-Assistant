"""M1 — Data: tải, chuẩn hoá, chia split và đọc lại các dataset đã chốt.

Dựng dữ liệu một lần:  python scripts/prepare_data.py
Đọc lại trong code:    load_vi_alpaca("train"), load_vietnamese_rag("val", subsets=["viQuAD"]),
                       load_eval_rag_data()
"""

from data.eval_rag import load_eval_rag_data
from data.schemas import RAG_SUBSETS, AlpacaRecord, EvalRagSample, RagPassage, RagRecord
from data.splits import SPLITS
from data.vi_alpaca import load_vi_alpaca
from data.vietnamese_rag import load_vietnamese_rag

__all__ = [
    "AlpacaRecord", "RagPassage", "RagRecord", "EvalRagSample",
    "RAG_SUBSETS", "SPLITS",
    "load_vi_alpaca", "load_vietnamese_rag", "load_eval_rag_data",
]
