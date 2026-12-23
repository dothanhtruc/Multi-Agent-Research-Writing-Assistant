"""M6 — Eval: bộ 100 câu, sinh câu trả lời theo ma trận cấu hình, gói chấm cho chatbot ngoài, tổng hợp.

Hai giai đoạn tách riêng (CLAUDE.md, mục "Eval set"):
1. Sinh câu trả lời:  scripts/m6_build_eval_set.py → scripts/m6_generate.py (gọi scripts/run_pipeline.py)
2. Chấm và tổng hợp:  scripts/m6_grading.py export → (chấm bằng chatbot ngoài) → import → scripts/m6_report.py

Không có bước nào gọi LLM để chấm điểm. Quyết định và lý do: docs/design-decisions.md mục 10.
"""
