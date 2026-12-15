# Quyết định thiết kế

Ghi lại các quyết định và lý do, dùng cho báo cáo đồ án. Mới nhất ở dưới cùng.

## 1. Model & runtime (M0)

- **Model**: `Qwen2.5-3B-Instruct` GGUF `Q4_K_M` (~2 GB); dự phòng `Qwen2.5-1.5B-Instruct`.
  Qwen2.5 có tiếng Việt trong danh sách ngôn ngữ hỗ trợ; Llama-3.2 thì không.
  Bản 3B dùng Qwen Research License (bản 1.5B là Apache-2.0) → cần kiểm tra trước khi công khai.
- **Runtime**: Ollama (cài nhanh, có ép output theo JSON schema và nạp LoRA qua Modelfile).
  Wrapper `core/llm.py` tách khỏi runtime nên đổi sang llama.cpp chỉ cần thêm backend.
- **Một model dùng chung** cho mọi agent, mỗi agent một prompt. Máy chạy (RTX 3050 4 GB VRAM,
  16 GB RAM) không nạp được nhiều model cùng lúc; chỉ cần fine-tune một lần.

## 2. Schema Plan (M0)

- `sub_queries: list[SubQuery]`, mỗi `SubQuery` có `id`, `text`, `depends_on` (mặc định rỗng).
  Nhóm eval "tích hợp nhiều tài liệu" thường là multi-hop, cần ghi được truy vấn sau phụ thuộc
  truy vấn trước. Thêm field có mặc định lúc chưa khoá schema thì rẻ.
- **Không** có trường suy luận văn bản tự do: model 1-3B dễ bịa ở đó, tốn token, không agent
  nào phía sau dùng.
- Validate: id không trùng, `depends_on` trỏ tới id có thật, không tự phụ thuộc, không vòng.
  Output của model đi qua `Plan.parse_or_fallback`: sai thì quay về một truy vấn con duy nhất
  là câu hỏi gốc (pipeline không bao giờ chết ở Planner; lỗi được ghi log để thống kê).

## 3. Schema Critique (M0)

- Loại lỗi, mỗi loại một dòng định nghĩa (`ISSUE_TYPE_DESCRIPTIONS`, dùng thẳng trong prompt):
  `unsupported_claim`, `missing_info`, `over_refusal`, `contradiction`, `irrelevant`,
  `language`, `other`.
  - Phân biệt rõ `missing_info` (passages **có** mà bản nháp bỏ sót) với `unsupported_claim`
    (bản nháp nêu điều passages **không** có) vì model nhỏ hay lẫn hai loại này.
  - `over_refusal`: từ chối dù passages đủ thông tin. Nhóm eval "từ chối khi thiếu thông tin"
    cần đo cả hai chiều; chiều ngược lại (bịa khi thiếu) đã thuộc `unsupported_claim`.
- `CritiqueIssue.span` (tuỳ chọn): trích đoạn lỗi để Editor biết sửa chỗ nào.
- `Critique.needs_revision: bool` là điều kiện dừng vòng Critic–Editor (thay cho `passed`
  ban đầu, tránh hai field ngược nghĩa nhau). `issues` rỗng ⇒ `needs_revision` bị ép về `False`.
- Câu hỏi không trả lời được và bản nháp đã từ chối đúng → Critic trả `issues` rỗng.

## 4. Kiểm tra thực tế khi đóng M0 (2026-12-15)

Ollama 0.40.22, `qwen2.5:3b-instruct-q4_K_M` trên RTX 3050 Laptop 4 GB:

- Model chạy 100% GPU, chiếm ~2.2 GB VRAM với `num_ctx=4096`.
- Độ trễ: ~11 s lần gọi đầu (gồm nạp model), ~2.5–3 s các lần sau cho câu trả lời ngắn.
- Tái lập: cùng seed 42, `temperature=0.8`, hai lần gọi cho output giống hệt nhau.
- Ép JSON schema qua tham số `format` của Ollama: output parse được thành `Critique` hợp lệ.
- Quan sát cho M3: với prompt **không** có định nghĩa loại lỗi, model gắn nhãn `missing_info`
  cho lỗi sai năm sinh/nơi sinh (đúng ra là `contradiction`/`unsupported_claim`) → xác nhận
  prompt Critic cần đưa `ISSUE_TYPE_DESCRIPTIONS` vào.
