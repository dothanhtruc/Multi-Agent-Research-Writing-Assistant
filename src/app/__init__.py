"""M7 — Demo: chạy pipeline từ trình duyệt, hiện từng bước khi nó xong.

- events.py    bắt sự kiện từng bước từ logger và retriever (không sửa M3/M4)
- engine.py    hai chế độ dùng chung một LLM và một Retriever, mỗi lúc chạy một câu
- preflight.py kiểm điều kiện chạy: Ollama, model, embedding model, index, CUDA
- examples.py  câu ví dụ (chỉ từ val)
- render.py    dữ liệu của một lượt chạy → HTML đã escape
- ui.py        trang Streamlit; mở bằng: python scripts/run_demo.py

Quyết định và lý do: docs/design-decisions.md mục 12.
"""
