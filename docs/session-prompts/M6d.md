# Prompt session M6d — Chạy test một lần với cấu hình đã chọn, chấm, so bản cũ và bản mới

Làm **M6d**. Đọc `CLAUDE.md`, `docs/design-decisions.md` mục 10 (eval M6) và 11.1–11.3 (M6a–M6c) trước khi bắt đầu.
M6b (prompt + cấu hình đã chọn) và M6c (model SFT dạng RAG đã chọn) phải đã xong.

## Bối cảnh

- Bản cũ (v1) đã có trên bộ test 100 câu (fingerprint `8794494f…`): 19 run `outputs/runs/m6-*`, điểm do
  **Claude Opus 5.6 (effort High)** chấm, bảng `docs/results/m6_summary.md`, `m6_comparisons.csv`, `m6_grades.csv`.
- M6b và M6c đã chọn cấu hình/model mới **chỉ dựa trên bộ dev** (từ val). M6d chạy bản mới (v2) trên test **đúng một
  lần**, chấm bằng cùng chatbot, và báo cáo v1 so với v2, kể cả khi v2 không tốt hơn.
- Hai lượt cùng config ở M6 giống hệt từng chữ (568/568) → v2 chạy 1 lượt là đủ (ghi lý do). Writer có thể lệch giữa
  các cấu hình do runtime (mục 10.8) → giữ cột "nháp giống" khi so sánh.

## Mục tiêu

1. Thêm các cấu hình v2 vào `src/eval/matrix.py` (tên mới, ví dụ tiền tố `v2-`), **không đổi** tên/cấu hình run v1.
   Danh sách đề xuất (chốt ở Bước 1 theo kết quả M6b/M6c):
   - `v2-full`, `v2-full-given`: model D, prompt + cấu hình M6b;
   - `v2-rag1`, `v2-rag1-given`: như trên nhưng chỉ Writer (nếu M6b vẫn giữ vòng Critic–Editor);
   - `v2-base-given`, `v2-base`: model L, prompt + cấu hình M6b (mốc cho SFT);
   - `v2-sft-given`, `v2-sft`: model SFT của M6c, prompt + cấu hình M6b.
   Thêm các cặp so sánh vào `COMPARISONS`: v2 vs v1 cùng chế độ (ví dụ `v2-full` vs `full`, `v2-full-given` vs
   `full-given`), `v2-sft*` vs `v2-base*`, `v2-sft*` vs `ft*` (SFT dạng RAG so với SFT vi-alpaca), và v2 tốt nhất vs
   `rag1`.
2. Chạy v2 trên test (chạy nền, 1 lượt) bằng `scripts/m6_generate.py --eval test --runs …`. Báo thời gian, số câu
   error/degraded.
3. `python scripts/m6_grading.py export --eval test`: script chỉ xuất **câu trả lời mới** (trùng chữ với câu đã chấm thì
   dùng lại điểm; câu từ chối nguyên văn điền bằng quy tắc). Kiểm gói ẩn danh. **DỪNG** chờ người dùng chấm bằng
   **cùng chatbot (Claude Opus 5.6, effort High), mỗi gói một cuộc trò chuyện mới**, lưu vào
   `outputs/m6/grading/returned/pNNN.jsonl`.
4. Nhập điểm (`--grader "Claude Opus 5.6 (effort High)"`), kiểm hợp lệ, `python scripts/m6_report.py --eval test`.
   Bảng v1 vs v2 theo nhóm/loại con, so sánh ghép cặp có CI, độ nhạy khi bỏ câu bị gắn cờ (đã có sẵn trong report),
   độ ổn định người chấm (mục lặp lại mới), chi phí (lời gọi LLM, token, latency). Đối chiếu với kết quả trên dev
   (dev có dự đoán đúng hướng không).

## Ràng buộc

- **Không chọn hay sửa gì theo kết quả test**: cấu hình v2 chốt trước khi chạy; nếu v2 kém hơn thì báo đúng số liệu,
  không quay lại sửa prompt/cấu hình rồi chạy lại trên test.
- Không chấm bằng LLM trong code; không gọi API chatbot. Không chạy lại `scripts/eval_retriever.py` trên test.
- Không sửa module đã xong; code mới/sửa ở `src/eval/`, `scripts/`, `tests/eval/`. Bảng M6 v1 phải không đổi số (chỉ
  thêm dòng v2).
- Môi trường, GPU, git: như M6a. Nhánh `feat/m6d-final-eval`. Commit tên **`M6d - <Nội dung>`**. Bảng nhỏ commit vào
  `docs/results/` (cập nhật `m6_*` do report sinh, và bảng tóm tắt v1/v2 `m6d_summary.md` nếu cần).

## Các bước

1. **Đề xuất (DỪNG chờ duyệt)**: danh sách cấu hình v2 + cặp so sánh, ước tính thời gian (trên test: hệ thống đầy đủ
   ~14–20 s/câu, chỉ Writer ~4 s/câu; 100 câu given, 84 retrieved), số câu trả lời mới dự kiến phải chấm.
2. Code + test (matrix, so sánh), chạy thử nhanh trên bộ val 18 câu để kiểm đường đi.
3. Chạy v2 trên test → xuất gói → **DỪNG chờ chấm**.
4. Nhập điểm → tổng hợp → phân tích: v2 hơn/kém v1 ở nhóm nào và vì sao (tách theo bước như mục 10.7), SFT dạng RAG
   so với SFT vi-alpaca và so với L, chi phí. Báo đúng số liệu kể cả khi không cải thiện.
5. Tài liệu: `docs/design-decisions.md` mục 11.4 (kết quả cuối, so sánh v1/v2, hạn chế: test đã dùng ở v1 nhưng không
   chọn gì theo test; lựa chọn dựa trên dev ~100 câu), và một đoạn tổng kết mục 11. Tick M6d trong `CLAUDE.md`.

## Xong khi

- Có câu trả lời v2 của mọi cấu hình đã duyệt trên test, đã nhập điểm từ chatbot ngoài.
- `docs/results/m6_summary.md` có v1 và v2, kèm so sánh ghép cặp và độ nhạy; bảng v1 không đổi số.
- Test mới và cũ đều qua; có mục 11.4, đã tick M6d.
