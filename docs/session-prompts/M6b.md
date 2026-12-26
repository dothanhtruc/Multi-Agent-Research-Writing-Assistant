# Prompt session M6b — PA1: prompt Writer và cấu hình, chọn trên dev

Làm **M6b**. Đọc `CLAUDE.md`, `docs/design-decisions.md` mục 7 (agents), 8 (pipeline), 10 (eval M6) và 11.1 (M6a)
trước khi bắt đầu. M6a phải đã xong (có bộ dev, chỉ số tự động, bảng mốc `docs/results/m6a_dev_baseline.md`).

## Bối cảnh

Số đo M6 trên test chỉ ra dư địa ở hai chỗ:
- **Tích hợp nhiều tài liệu (28–38 điểm)**: câu trả lời chỉ nêu ~1/3 ý chính, hiếm khi sai. Prompt Writer
  (`src/agents/prompts/writer.txt`, version 4) giới hạn "tối đa khoảng 150 từ" và dặn "không chép nguyên cả đoạn tài
  liệu", trong khi ở chế độ given mỗi đoạn ngữ cảnh chính là một ý chính. Với retriever thật, chỉ 65,7% ý chính có
  trong 5 chunk; ở expert, recall@10 là 63 so với recall@5 là 52.
- **Từ chối câu đối kháng (17,6 retrieved / 35,3 given)**: Writer trả lời bằng đáp án gần đúng (sai đối tượng/chi
  tiết); Critic chấp nhận 13/14.
- Vòng Critic–Editor không giúp (−0,5 so với chỉ Writer) mà tốn 4,4× thời gian; Planner, số vòng không có tác dụng;
  cổng "trả lời được không" kém tổng thể −9,4.
- Writer có thể ra bản nháp khác nhau giữa hai cấu hình dù cùng prompt và ngữ cảnh (runtime Ollama, mục 8.12 và
  10.8) → khi so hai phương án, xem cả số câu có bản nháp giống nhau.

Người dùng đã duyệt làm **PA1**: sửa prompt Writer và cấu hình (retriever, ngân sách ngữ cảnh, pipeline), chọn
trên **bộ dev** bằng chỉ số tự động của M6a. Kết quả cuối trên test để cho M6d.

## Phạm vi được duyệt và những gì phải hỏi

- Được: thêm **phiên bản prompt mới** cho Writer (và nếu có lý do rõ, cho Critic chế độ answer) dưới dạng **file mới**
  trong `src/agents/prompts/` (ví dụ `writer_v5.txt`). **Không sửa nội dung file prompt cũ**: kết quả M3–M6 phải tái
  lập được.
- Hiện agent nạp prompt theo tên cố định (`TEMPLATE = "writer"` trong `src/agents/writer.py`), và `config_fingerprint`
  (`src/pipeline/result.py`) chỉ hash config, **không hash nội dung prompt**. Để chọn phiên bản prompt bằng config cần
  thêm trường (ví dụ `agents.writer.template`, mặc định `"writer"`) vào `src/core/config.py` và sửa agent →
  **đề xuất và hỏi trước** (đổi interface module đã xong). Lưu ý: thêm trường vào config làm đổi mã hash config của mọi
  run cũ (hash tính trên toàn bộ `model_dump`) → nêu cách xử lý (ví dụ bỏ trường khỏi hash khi bằng mặc định) để
  `outputs/runs/m6-*` vẫn chạy tiếp/đối chiếu được, và để bảng M6 dựng lại không đổi.
- Cấu hình mới: không đổi `configs/default.yaml` (để M3–M6 tái lập được); cấu hình được chọn ghi vào file riêng, ví
  dụ `configs/m6b.yaml` (lưu ý `--config` **thay hẳn** file mặc định, không merge, nên file phải đầy đủ), hoặc dùng
  `--set`. Có nên đổi mặc định hay không: hỏi người dùng ở cuối.
- Few-shot (ví dụ mẫu trong prompt) chỉ lấy từ split **train**, cố định, ghi id nguồn.

## Ràng buộc (giữ như M6)

- Không chấm bằng LLM trong code. **Không chạy gì trên test**, không chọn gì theo test. Mọi lựa chọn dựa trên dev.
- **Chống quá khớp dev**: khai báo trước số phương án (≤ ~8) và tiêu chí chọn (ví dụ: tối đa điểm tự động "tất cả"
  trên dev, với điều kiện nhóm chống nhiễu không giảm quá 3 điểm và latency không tăng quá 2×); không thử vô hạn.
- Không thêm dependency, không thêm dataset khi chưa hỏi. Không đổi interface module đã xong khi chưa hỏi.
- Môi trường, GPU, chạy nền, git: như M6a. Nhánh `feat/m6b-prompt-config` (từ nhánh M6a hoặc `main` nếu đã merge;
  không rõ thì hỏi). Commit tên **`M6b - <Nội dung>`**. Bảng nhỏ ở `docs/results/m6b_*`.

## Các bước

### Bước 1 — Đề xuất (DỪNG chờ duyệt)

- Cách chọn phiên bản prompt bằng config (thay đổi ở `src/core/config.py`, agent, hash) — cần người dùng duyệt.
- Danh sách phương án dự kiến, mỗi phương án một giả thuyết, ví dụ:
  1. Writer v5: bỏ giới hạn ~150 từ cho câu hỏi nhiều ý / nâng `max_tokens`; yêu cầu "mỗi tài liệu có thông tin liên
     quan đóng góp ít nhất một câu"; cho phép giữ nguyên thuật ngữ và câu ngắn của tài liệu.
  2. Writer v5 + 1–2 ví dụ mẫu từ train (một câu đối kháng có lời giải là từ chối, một câu tổng hợp đủ ý).
  3. Nhấn mạnh bước "kiểm tra đúng đối tượng" trước khi trả lời (cho câu đối kháng).
  4. Retriever `top_k` 5 → 8 và `agents.max_passage_tokens` 1800 → ~2400 (tính lại xem có vừa `num_ctx` 4096 với
     prompt + output không; kiểm bằng `prompt_tokens` thật).
  5. Với prompt tốt nhất: `max_rounds` 0 so với 2 (có nên bỏ vòng Critic–Editor khỏi mặc định không).
- Tiêu chí chọn, số lượt chạy, ước tính thời gian GPU.

### Bước 2 — Code + test

Phiên bản prompt mới, đường chọn prompt bằng config (nếu được duyệt), cấu hình chạy cho các phương án (thêm vào
`src/eval/matrix.py` hoặc ma trận riêng cho dev, **không đổi tên/cấu hình các run M6**). Test với FakeLLM/ScriptedLLM;
test cũ phải qua; bảng M6 (`scripts/m6_report.py --eval test`) dựng lại không đổi.

### Bước 3 — Chạy trên dev

Chạy nền, 1 lượt mỗi phương án. Bảng chỉ số tự động nhóm × phương án, kèm loại con, latency, lời gọi LLM, token,
số bản nháp giống nhau so với mốc. Chọn theo tiêu chí đã khai báo. Báo cả phương án không giúp.

### Bước 4 — Chốt và tài liệu

- Cấu hình được chọn (file config + phiên bản prompt), ghi rõ cho M6c (SFT phải dùng **đúng prompt này** để dựng
  dữ liệu huấn luyện) và M6d.
- `docs/results/m6b_dev_results.md` (+ CSV nhỏ). `docs/design-decisions.md` mục 11.2: giả thuyết, phương án, số đo,
  lựa chọn và lý do, lỗi còn lại, hạn chế (chọn trên dev ~100 câu), lệnh chạy lại. Tick M6b trong `CLAUDE.md`.
- Hỏi người dùng: có đổi `configs/default.yaml` sang cấu hình mới không (đề xuất: chưa, để M6d so cũ/mới rõ ràng).

## Xong khi

- Có phiên bản prompt mới (file mới) và cấu hình được chọn trên dev theo tiêu chí khai báo trước.
- Có bảng kết quả dev; test mới và cũ đều qua; kết quả M3–M6 vẫn tái lập được.
- Có mục 11.2, đã tick M6b.
