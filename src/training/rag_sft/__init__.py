"""M6c — SFT LoRA trên dữ liệu dạng RAG dựng từ phần train của Vietnamese_RAG (docs/design-decisions.md mục 11.3).

- `config`:  hyperparameter, tên GGUF/model Ollama, tên file bundle. Chỉ dùng thư viện chuẩn + `training.*` của M5,
             được đóng gói lên Colab.
- `targets`: câu trả lời mục tiêu: gắn trích dẫn [k] theo tài liệu thật sự chứa câu đó, câu nguồn của viQuAD.
- `build`:   chọn câu, dựng ngữ cảnh, render bằng chính Writer. Chỉ chạy ở máy local (cần `agents`, `data`, `eval`).
- `review`:  câu viQuAD is_impossible bị loại sau khi đọc tay, kèm lý do.

Gói con tách khỏi các file `training/*.py` của M5 nên bundle và code_sha256 của M5 không đổi. Không import module con ở
đây: `config` phải nạp được trên Colab, nơi không có `agents`/`data`.
"""
