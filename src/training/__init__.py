"""M5 — Training: SFT/LoRA Qwen2.5-3B-Instruct trên vi-alpaca (Colab T4), đưa model về Ollama.

Các module chỉ dùng thư viện chuẩn khi import (torch/transformers import muộn trong hàm) và không phụ thuộc
`core`/`data`, để cùng một mã chạy được ở máy local (test) và trong bundle trên Colab:

- `sft_data`: bản ghi → hội thoại Qwen2.5 → input_ids/labels, chọn tập con, fingerprint, thống kê token
- `train_config`: hyperparameter đã chốt, tham số TrainingArguments/LoraConfig, phiên bản thư viện ghim
- `bundle`: manifest sha256 của bundle đưa lên Drive
- `runlog`: ghi loss CSV và trạng thái các phiên train (chạy tiếp sau khi bị ngắt)
- `export`: tên file GGUF/model Ollama, kiểm tra tensor safetensors khi merge
- `modelfile`: dựng Modelfile cho model mới từ Modelfile của model gốc

Hướng dẫn chạy: src/training/README.md. Quyết định và số đo: docs/design-decisions.md mục 9.
"""
