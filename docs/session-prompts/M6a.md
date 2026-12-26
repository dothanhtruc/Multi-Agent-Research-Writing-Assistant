# Prompt session M6a — Bộ dev từ val, chỉ số tự động, mốc trên dev

Làm **M6a** (module con của M6, giai đoạn cải thiện sau eval). Đọc `CLAUDE.md` và `docs/design-decisions.md` mục 10
trước khi bắt đầu.

## Bối cảnh

M6 đã xong (nhánh `feat/m6-eval`): bộ eval 100 câu từ phần test của `Vietnamese_RAG` (fingerprint `8794494f…`),
19 run, điểm do chatbot ngoài chấm, bảng ở `docs/results/m6_summary.md`. Kết quả chính:

| Năng lực | Điểm hiện tại (0–100) | Nguyên nhân |
|---|---|---|
| Từ chối câu đối kháng | 17,6 (retrieved) / 35,3 (given) | Writer dùng đáp án gần đúng; Critic chấp nhận 13/14 câu |
| Tích hợp nhiều tài liệu | 28–38 | chỉ nêu ~1/3 ý chính; prompt Writer giới hạn ~150 từ, "không chép đoạn tài liệu"; retrieved chỉ 66% ý chính trong ngữ cảnh |
| Chống nhiễu | 74–87 | ít dư địa |
| Vòng Critic–Editor | không hơn RAG một bước (−0,5) | tốn 4,4× thời gian |
| Fine-tune vi-alpaca (M5) | từ chối −53 (retrieved) | dữ liệu không có trích dẫn / câu từ chối |

Người dùng đã chọn cải thiện theo **PA1** (prompt + cấu hình, session M6b) và **PA2** (SFT trên dữ liệu dạng RAG,
session M6c), rồi chạy lại test đúng một lần ở M6d. **Bộ test 100 câu đã được dùng**, nên mọi thử nghiệm và lựa chọn
từ giờ phải làm trên một bộ **dev** dựng từ phần **val**. M6a dựng bộ dev đó, dựng chỉ số tự động để so phương án
trên dev mà không cần chatbot chấm, và đo mốc của hệ thống hiện tại trên dev.

## Mục tiêu M6a

1. **Bộ dev ~100 câu từ split `val` của `Vietnamese_RAG`** (843 câu), cùng cấu trúc 3 nhóm / 6 loại con như bộ test
   (17 đối kháng, 16 thiếu tài liệu, 12 viQuAD, 11 BKAI, 11 LegalRAG, 33 expert), cùng quy tắc chọn và cùng seed.
   Nếu loại con nào không đủ ứng viên (có thể là `noise_legal` hoặc `refusal_adversarial`, val chỉ có 69 câu
   `is_impossible`), ghi lại và hỏi trước khi đổi số câu.
2. **Chỉ số tự động (tất định, không dùng LLM)** cho cả 3 nhóm, kiểm độ khớp với điểm chatbot đã chấm ở M6.
3. **Mốc trên dev**: chạy các cấu hình hiện tại (1 lượt) và ra bảng chỉ số tự động theo nhóm × cấu hình.

## Ràng buộc

- Không sửa module đã xong: `src/core/`, `src/data/`, `src/retriever/`, `src/agents/` (kể cả prompt), `src/pipeline/`,
  `src/training/`. Cần thêm trường config hay đổi interface → hỏi trước.
- Code mới ở `src/eval/`, `scripts/`, `tests/eval/`. Sửa code M6 trong `src/eval/` được, nhưng **không được làm đổi**:
  fingerprint bộ test (`8794494f…`, có test `tests/eval/test_eval_set_real.py`), tên run, mã hash config của các run
  M6, và kết quả `scripts/m6_report.py --eval test` (bảng `docs/results/m6_*` dựng lại phải giống hệt, trừ khi có lý do
  và đã hỏi).
- Giữ bộ `val` 18 câu hiện có (dùng để kiểm code). Bộ dev là bộ mới, ví dụ `--eval dev`, layout `outputs/m6/dev/`.
- **Không chấm bằng LLM trong code**, không gọi API chatbot. Chỉ số tự động phải tất định (so chuỗi, bigram coverage,
  F1 âm tiết…, có sẵn trong `agents.common` và `eval/eval_set.py`).
- **Không đụng test**: không chạy model trên test, không chạy lại `scripts/eval_retriever.py` trên test. Điểm M6 đã
  chấm (`docs/results/m6_grades.csv`) chỉ được dùng để **kiểm độ khớp của chỉ số tự động** (chọn ngưỡng của chỉ số),
  không dùng để chọn prompt hay cấu hình hệ thống. Ghi rõ điều này trong tài liệu.
- Chỉ dùng dataset đã chốt. Không thêm dependency khi chưa hỏi.
- Môi trường: Windows 11, `.venv/Scripts/python.exe`, `PYTHONIOENCODING=utf-8`; GPU RTX 3050 4 GB; Ollama 0.40.25, kho
  model ở `D:\Project_MultiAgent\models\ollama`; ổ C ít chỗ, file lớn để trong `outputs/`. Mỗi lúc chỉ một tác vụ
  GPU; đang chạy batch dài thì test bằng `pytest -m "not ollama"`. Chạy dài thì chạy nền, chạy tiếp được, báo tiến độ.
- Git: nhánh `feat/m6a-dev-set`, tạo từ `main` nếu M6 đã merge (tag `m6-done`), nếu chưa thì từ `feat/m6-eval`
  (không rõ thì hỏi). Commit nhỏ, tên **`M6a - <Nội dung>`** (ví dụ `M6a - Dựng bộ dev từ val`), kết thúc bằng dòng
  Co-Authored-By theo hướng dẫn của hệ thống. `git status` trước khi commit, add từng file, không `git add .`. Không
  commit `data/`, `outputs/`, model. Bảng CSV/MD nhỏ commit vào `docs/results/` với tiền tố `m6a_`. Không push, không
  PR, không merge, không tag khi chưa được yêu cầu.

## Các bước

### Bước 1 — Đề xuất (DỪNG chờ duyệt)

Đọc code M6 (`src/eval/eval_set.py`, `layout.py`, `review.py`, `matrix.py`, `generate.py`, `report.py`) và dữ liệu val.
Trình bày ngắn:
- số ứng viên từng loại con trên val, số câu dự kiến chọn;
- cách thêm bộ dev mà không đổi bộ test/val (layout, tên run, tiền tố report);
- cách kiểm nhãn câu dev (đề xuất: đọc hết ứng viên `refusal_adversarial` như M6 vì nhãn `is_impossible` rất nhiễu,
  ở test phải loại 23 trong 59 câu đã đọc; các loại con khác đọc câu được chọn), danh sách loại riêng cho dev (ví dụ `EXCLUDED_DEV`);
- định nghĩa chỉ số tự động (xem Bước 3) và ngưỡng dự kiến;
- danh sách cấu hình mốc sẽ chạy trên dev và ước tính thời gian (trên test: hệ thống đầy đủ ~14–20 s/câu, chỉ Writer
  ~4 s/câu).

### Bước 2 — Dựng bộ dev

- Code + test; `python scripts/m6_build_eval_set.py --eval dev` (hoặc tương đương) → `eval_set.json`, inputs given /
  retrieved / closedbook, file kiểm nhãn kiểu `m6_label_review.md`.
- Kiểm nhãn: Claude Code đọc và ghi lý do loại từng câu; xong thì **DỪNG để người dùng xác nhận** trước khi chạy model.
- Test: fingerprint dev tái lập được; bộ test vẫn `8794494f…`.

### Bước 3 — Chỉ số tự động

Module mới (ví dụ `src/eval/auto_metrics.py`) + script (ví dụ `scripts/m6a_auto_score.py`) chấm một run bất kỳ (test,
val hay dev) theo nhóm:
- **Từ chối** (đối kháng + thiếu tài liệu): 1 nếu bản cuối là câu từ chối cố định (`REFUSAL_TEXT`), 0 nếu không; kèm
  "dùng bẫy" (đã có ở `report.py`).
- **Chống nhiễu**: đúng nếu không từ chối và đáp án tham chiếu "có trong" câu trả lời theo một quy tắc tất định
  (bigram coverage / F1 âm tiết với ngưỡng); từ chối = 0.
- **Tích hợp**: mỗi ý chính được tính là đã nêu nếu bigram coverage (hoặc F1) của ý đó trong câu trả lời ≥ ngưỡng;
  điểm = số ý đã nêu / k.
- **Kiểm độ khớp với chatbot** trên `docs/results/m6_grades.csv` (có verdict từng câu và cột `covered` = ý đã nêu):
  độ khớp từng câu (accuracy / kappa) theo nhóm; precision/recall của từng ý; và quan trọng nhất là **thứ hạng 13
  cấu hình M6** theo chỉ số tự động so với theo điểm chatbot (Spearman). Chọn ngưỡng một lần, ghi lý do. Nếu chỉ số
  của nhóm nào khớp kém, nói rõ và đề xuất cách dùng (ví dụ chỉ dùng để loại phương án tệ).

### Bước 4 — Mốc trên dev

Chạy nền, 1 lượt (M6 cho thấy hai lượt cùng config giống hệt nhau): `full`, `rag1`, `full-given`, `rag1-given`,
`base-given`, `ft-given` (và `closedbook` nếu rẻ). Báo thời gian, số câu error/degraded. Bảng chỉ số tự động nhóm ×
cấu hình → `docs/results/m6a_dev_baseline.md` (+ CSV nhỏ). So nhanh với hướng của M6 trên test (ví dụ fine-tune vẫn
kém ở nhóm từ chối?) để xem bộ dev có phản ánh đúng.

### Bước 5 — Tài liệu

- `docs/design-decisions.md`: thêm **mục 11 "Cải thiện sau eval (M6a–M6d)"**, mục con 11.1 cho M6a (bộ dev, kiểm nhãn,
  chỉ số tự động + độ khớp, mốc, hạn chế, lệnh chạy lại).
- `CLAUDE.md`: thêm khối M6a–M6d ngay sau M6 theo khuôn các module khác (phụ thuộc, checklist, "Xong khi"), tick M6a:
  - M6a — Bộ dev từ val, chỉ số tự động, mốc trên dev (phụ thuộc M6)
  - M6b — PA1: prompt Writer + cấu hình retriever/pipeline, chọn trên dev (phụ thuộc M6a)
  - M6c — PA2: SFT LoRA trên dữ liệu dạng RAG từ train của Vietnamese_RAG (phụ thuộc M6a, M6b)
  - M6d — Chạy test một lần với cấu hình đã chọn, chấm bằng chatbot ngoài, so bản cũ và bản mới (phụ thuộc M6b, M6c)

## Xong khi

- Bộ dev dựng lại giống hệt bằng seed (có test fingerprint), nhãn đã được người dùng xác nhận.
- Chỉ số tự động có test, có bảng độ khớp với điểm chatbot của M6.
- Có bảng mốc trên dev; test mới và test cũ đều qua; bảng M6 trên test dựng lại không đổi.
- Có mục 11.1 và khối M6a–M6d trong `CLAUDE.md` (M6a đã tick).
