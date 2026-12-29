# Prompt session M6d — So sánh cuối và tổng kết phần cải thiện (dùng lại kết quả test của M6)

Làm **M6d**. Đọc `CLAUDE.md`, `docs/design-decisions.md` mục 10 (eval M6) và 11.1–11.4 (M6a–M6c) trước khi bắt đầu.

*Cập nhật 2026-12-28, sau khi có kết quả M6b và M6c. Bản trước giả định có prompt hoặc model mới để chạy trên test; thực tế
không có.*

## Bối cảnh

- **M6b**: 7 phương án prompt/cấu hình, không phương án nào đạt tiêu chí. Cấu hình được chọn là RAG một bước với prompt gốc,
  `configs/m6b.yaml`.
- **M6c**: hai bản SFT dạng RAG (R, R2) đều không đạt tiêu chí trên dev, chủ yếu do từ chối nhầm. Giữ model gốc
  `qwen2.5:3b-instruct-q4_K_M` (D). Đã thoả thuận dừng hướng SFT.
- Vì vậy "bản mới" (v2) chính là **`rag1` / `rag1-given` của M6**, đã chạy 2 lượt trên test (giống hệt từng chữ) và đã chấm:
  - `configs/m6b.yaml` có mã hash config `39c6bd6f020f`, trùng manifest của `outputs/runs/m6-rag1-r1`.
  - `rag1-given` có mã khác (`89339b6e0d15`) vì không tắt `use_planner`, nhưng chế độ given không gọi Planner nên Writer chạy
    như nhau.
- "Bản cũ" (v1) là hệ thống đầy đủ `full` / `full-given`. So sánh `full` với `rag1` đã có trong `docs/results/m6_comparisons.csv`.
- Điểm test do **Claude Opus 5.6 (effort High)** chấm; điểm dev là chỉ số tự động (`src/eval/auto_metrics.py`). Hai thang khác
  nhau, chỉ so **chiều và thứ hạng**, không so số tuyệt đối.

## Quyết định đã chốt

**Không chạy gì thêm trên test, không chấm thêm.** Chạy lại một cấu hình đã có kết quả không cho thông tin mới. M6d là phần so
sánh, phân tích và tổng kết từ dữ liệu đã lưu.

## Mục tiêu

1. **Xác nhận v2 = `rag1`**: test so mã hash của `configs/m6b.yaml` với `rag1` (đã có ở M6b thì dùng lại), và so config trong
   manifest của các run test `m6-rag1*` với `configs/m6b.yaml`; khác ở đâu thì ghi ra.
2. **Bảng tổng kết** `docs/results/m6d_summary.md`, sinh bằng script `scripts/m6d_report.py` từ các CSV và run đã lưu:
   - **v1 và v2 trên test**: theo nhóm, loại con, hai chế độ ngữ cảnh; chênh lệch ghép cặp kèm CI 95%; độ nhạy khi bỏ câu bị
     gắn cờ; chi phí (lời gọi LLM, token, latency). Ghi chiều chênh lệch là v2 − v1 (ngược dấu với `m6_comparisons.csv`).
   - **Mọi hướng cải thiện đã thử trên dev**: V1–V7 (M6b), F, R, R2 (M6c), mỗi hướng một dòng: chênh lệch so với mốc riêng của
     nó, chống nhiễu, từ chối đúng, từ chối nhầm, đạt tiêu chí hay không. V1–V7 so với D, còn F/R/R2 so với L: ghi rõ, không trộn mốc.
   - **Dev có báo đúng hướng của test không**: với các cặp có ở cả hai bộ (`full` và `rag1`, `ft` và `base`, hai chế độ), chiều
     chênh lệch trên dev và trên test.
3. **Phân tích**, mỗi ý kèm 1–2 ví dụ câu cụ thể lấy từ **dev**:
   - Đánh đổi từ chối đúng / từ chối nhầm lặp lại ở prompt (V2–V4), cổng `answerability_check` và SFT (R, R2).
   - Vì sao nhiều agent không hơn RAG một bước với model 3B (Writer sai và Critic chấp nhận, mục 10.7).
   - Phần nào của pipeline đáng giữ cho demo M7, dựa trên số liệu.
4. **Tài liệu**: `docs/design-decisions.md` mục **11.5** (11.4 đã dùng cho SFT bản 2) và một đoạn tổng kết mục 11 viết để dùng
   thẳng cho báo cáo. Nêu rõ kết quả âm.

## Ràng buộc

- Không gọi `m6_generate.py --eval test`, không chạy `scripts/eval_retriever.py` trên test, không sửa điểm đã chấm.
- **Không chọn lại cấu hình theo số liệu test.** Ví dụ `rounds3-given` (62,2) và `base` (51,6) có điểm test cao hơn v2 cùng chế
  độ, nhưng không được chọn trên dev; ghi nhận, không đổi quyết định.
- Các bảng `docs/results/m6_*`, `m6a_*`, `m6b_*`, `m6c_*` phải không đổi nội dung.
- Test đã được dùng để rút ra điểm yếu ở M6 rồi mới có M6a–M6c → ghi vào hạn chế. Không viết là "test chưa từng dùng".
- Không chấm bằng LLM trong code, không thêm dependency. Không cần GPU hay Ollama.
- Không sửa module đã xong; code mới ở `src/eval/`, `scripts/`, `tests/eval/`. `configs/default.yaml` giữ nguyên; có đổi mặc định
  sang RAG một bước cho M7 hay không là câu hỏi cho người dùng ở cuối phiên.
- Nhánh `feat/m6d-final-eval` từ `main`. Commit tên **`M6d - <Nội dung>`**. Chỉ commit/push khi người dùng đồng ý.

## Các bước

1. **Đề xuất (DỪNG chờ duyệt)**: kết quả đối chiếu config, khung các bảng, danh sách cặp dev/test so được, dàn ý phần phân tích.
2. Viết script tổng hợp + test, sinh `m6d_summary.md` (và CSV nếu cần cho hình ở M8).
3. Đọc ví dụ, viết phân tích và mục 11.5.
4. Cập nhật `CLAUDE.md`: sửa ba việc của M6d cho đúng thực tế (dùng lại kết quả M6, **không** chạy và chấm lại) rồi mới tick.
5. Chạy toàn bộ test (chia phần chạy song song), kiểm các bảng cũ không đổi, báo kết quả và hỏi trước khi commit.

## Xong khi

- `docs/results/m6d_summary.md` có đủ ba bảng ở mục tiêu 2 và dựng lại được bằng một lệnh.
- Có mục 11.5 và đoạn tổng kết mục 11, nêu rõ v2 = `rag1`, các hướng không đạt, và việc test đã dùng ở M6.
- Test mới và cũ đều qua, `CLAUDE.md` đã cập nhật.

## Phương án thay thế: chạy SFT bản 2 trên test (chỉ khi người dùng yêu cầu rõ)

Để có số liệu SFT dạng RAG trên test cho báo cáo. **Không làm đổi lựa chọn model**, vì R2 đã trượt trên dev.

- Bốn run, 1 lượt, cùng đợt: L và R2 với cấu hình M6b, mỗi model ở given (100 câu) và retrieved (84 câu), tổng 368 câu trả lời,
  khoảng 45 phút theo tốc độ đo trên dev. L phải chạy mới, vì `base` của M6 là L với hệ thống đầy đủ.
- `w-base*`, `w-rag2*` trong `src/eval/matrix.py` bị khoá `dev_only`: thêm tên run mới (ví dụ `v2-base*`, `v2-sft*`), không mở khoá.
- `m6_grading.py export` chỉ xuất câu chưa có điểm. **DỪNG** chờ người dùng chấm bằng cùng chatbot (Claude Opus 5.6, effort High),
  mỗi gói một cuộc trò chuyện mới. Nhập điểm rồi mới tổng hợp.
- `m6_report.py` sẽ thêm dòng vào bảng M6; số của các cấu hình cũ phải giữ nguyên.
