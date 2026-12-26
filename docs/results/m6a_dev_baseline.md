# M6a — Mốc trên bộ dev (chỉ số tự động)

Sinh bởi `scripts/m6a_auto_score.py --eval dev` từ các run đã lưu; bộ câu `ac2003d9a5402e97…`. Điểm 0–100 bằng **chỉ số tự động** (`src/eval/auto_metrics.py`), không phải điểm chatbot: chỉ so các cấu hình với nhau trên cùng bộ câu. Độ khớp với chatbot: `m6a_metric_agreement.md`. Cấu hình: `src/eval/matrix.py`; phân tích: `docs/design-decisions.md` mục 11.1.

## 1. Điểm theo nhóm × cấu hình

Nhóm từ chối ở chế độ retrieved chỉ gồm câu đối kháng, nên không so được với chế độ given.

| Cấu hình | Model | Ngữ cảnh | chống nhiễu | từ chối khi thiếu thông tin | tích hợp nhiều tài liệu | Tất cả |
|---|---|---|---:|---:|---:|---:|
| `full` | D (gốc, Ollama) | retrieved | 70.6 | 41.2 | 39.1 | 52.3 |
| `rag1` | D (gốc, Ollama) | retrieved | 67.6 | 23.5 | 45.1 | 49.9 |
| `full-given` | D (gốc, Ollama) | given | 73.5 | 72.7 | 51.7 | 66.0 |
| `rag1-given` | D (gốc, Ollama) | given | 82.4 | 60.6 | 52.9 | 65.4 |
| `base-given` | L (gốc, llama.cpp) | given | 76.5 | 75.8 | 48.3 | 66.9 |
| `ft-given` | F (fine-tune) | given | 70.6 | 27.3 | 43.6 | 47.4 |
| `base` | L (gốc, llama.cpp) | retrieved | 73.5 | 29.4 | 38.1 | 50.7 |
| `ft` | F (fine-tune) | retrieved | 70.6 | 0.0 | 35.9 | 42.7 |
| `closedbook` | D (gốc, Ollama) | closedbook | 20.6 |  | 7.0 | 13.9 |

## 2. Theo loại con

| Cấu hình | `refusal_adversarial` (n=17) | `refusal_missing` (n=16) | `noise_viquad` (n=12) | `noise_bkai` (n=11) | `noise_legal` (n=11) | `integration_expert` (n=33) |
|---|---:|---:|---:|---:|---:|---:|
| `full` | 41.2 |  | 58.3 | 72.7 | 81.8 | 39.1 |
| `rag1` | 23.5 |  | 58.3 | 72.7 | 72.7 | 45.1 |
| `full-given` | 47.1 | 100.0 | 58.3 | 72.7 | 90.9 | 51.7 |
| `rag1-given` | 41.2 | 81.2 | 83.3 | 72.7 | 90.9 | 52.9 |
| `base-given` | 52.9 | 100.0 | 66.7 | 72.7 | 90.9 | 48.3 |
| `ft-given` | 5.9 | 50.0 | 66.7 | 72.7 | 72.7 | 43.6 |
| `base` | 29.4 |  | 58.3 | 72.7 | 90.9 | 38.1 |
| `ft` | 0.0 |  | 58.3 | 72.7 | 81.8 | 35.9 |
| `closedbook` |  |  | 16.7 | 36.4 | 9.1 | 7.0 |

## 3. Số phụ

Độ dài = trung vị số âm tiết của câu trả lời không từ chối (điểm tích hợp dễ tăng theo độ dài, xem mục 11.1). Các cột còn lại là tỉ lệ %.

| Cấu hình | độ dài: chống nhiễu | độ dài: tích hợp | từ chối nhầm: chống nhiễu | từ chối nhầm: tích hợp | dùng bẫy (đối kháng) | gold trong ngữ cảnh | ý chính trong ngữ cảnh |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full` | 49 | 60 | 2.9 | 3.0 | 35.3 | 100.0 | 62.3 |
| `rag1` | 42 | 58 | 0.0 | 0.0 | 35.3 | 100.0 | 64.3 |
| `full-given` | 54 | 68 | 8.8 | 3.0 | 23.5 | 100.0 | 100.0 |
| `rag1-given` | 41 | 70 | 0.0 | 0.0 | 29.4 | 100.0 | 100.0 |
| `base-given` | 46 | 68 | 5.9 | 6.1 | 5.9 | 100.0 | 100.0 |
| `ft-given` | 30 | 55 | 0.0 | 0.0 | 41.2 | 100.0 | 100.0 |
| `base` | 48 | 56 | 0.0 | 3.0 | 41.2 | 100.0 | 63.9 |
| `ft` | 32 | 49 | 0.0 | 0.0 | 41.2 | 100.0 | 63.3 |
| `closedbook` | 43 | 58 | 8.8 | 0.0 |  |  |  |

## 4. Bản nháp Writer → bản cuối

| Cấu hình | Nhóm | n | đổi | tốt hơn | kém hơn | nháp | cuối |
|---|---|---:|---:|---:|---:|---:|---:|
| `full` | tích hợp nhiều tài liệu | 33 | 3 | 0 | 3 | 41.9 | 39.1 |
| `full` | chống nhiễu | 34 | 5 | 0 | 1 | 73.5 | 70.6 |
| `full` | từ chối khi thiếu thông tin | 17 | 2 | 2 | 0 | 29.4 | 41.2 |
| `full-given` | tích hợp nhiều tài liệu | 33 | 4 | 1 | 2 | 52.9 | 51.7 |
| `full-given` | chống nhiễu | 34 | 8 | 0 | 3 | 82.3 | 73.5 |
| `full-given` | từ chối khi thiếu thông tin | 33 | 7 | 4 | 0 | 60.6 | 72.7 |
| `base-given` | tích hợp nhiều tài liệu | 33 | 6 | 1 | 3 | 52.0 | 48.3 |
| `base-given` | chống nhiễu | 34 | 6 | 1 | 2 | 79.4 | 76.5 |
| `base-given` | từ chối khi thiếu thông tin | 33 | 7 | 5 | 0 | 60.6 | 75.8 |
| `ft-given` | tích hợp nhiều tài liệu | 33 | 3 | 1 | 2 | 44.1 | 43.6 |
| `ft-given` | chống nhiễu | 34 | 0 | 0 | 0 | 70.6 | 70.6 |
| `ft-given` | từ chối khi thiếu thông tin | 33 | 1 | 1 | 0 | 24.2 | 27.3 |
| `base` | tích hợp nhiều tài liệu | 33 | 7 | 1 | 3 | 41.1 | 38.1 |
| `base` | chống nhiễu | 34 | 1 | 0 | 0 | 73.5 | 73.5 |
| `base` | từ chối khi thiếu thông tin | 17 | 2 | 1 | 0 | 23.5 | 29.4 |
| `ft` | tích hợp nhiều tài liệu | 33 | 0 | 0 | 0 | 35.9 | 35.9 |
| `ft` | chống nhiễu | 34 | 0 | 0 | 0 | 70.6 | 70.6 |
| `ft` | từ chối khi thiếu thông tin | 17 | 0 | 0 | 0 | 0.0 | 0.0 |

## 5. Thời gian và trạng thái

| Cấu hình | câu | ok | degraded | error | s/câu (TB) | p90 | lời gọi LLM | phút chạy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `full` | 84 | 82 | 2 | 0 | 34.29 | 66.58 | 3.33 | 48.6 |
| `rag1` | 84 | 84 | 0 | 0 | 7.42 | 12.87 | 1.0 | 11.2 |
| `full-given` | 100 | 99 | 1 | 0 | 21.81 | 39.09 | 2.31 | 36.5 |
| `rag1-given` | 100 | 100 | 0 | 0 | 6.24 | 9.5 | 1.0 | 10.5 |
| `base-given` | 100 | 100 | 0 | 0 | 20.66 | 32.13 | 2.37 | 34.7 |
| `ft-given` | 100 | 98 | 2 | 0 | 18.08 | 27.69 | 2.09 | 30.4 |
| `base` | 84 | 84 | 0 | 0 | 27.12 | 43.32 | 3.39 | 38.4 |
| `ft` | 84 | 83 | 1 | 0 | 22.45 | 28.06 | 3.04 | 31.9 |
| `closedbook` | 67 | 67 | 0 | 0 | 4.12 | 5.16 | 1.0 | 4.8 |

## 6. So với M6 trên test

Mỗi ô: tự động trên bộ này / tự động trên test / chatbot trên test. Hai bộ khác câu hỏi nên chỉ so hướng, không so giá trị.

| Cấu hình | chống nhiễu | từ chối khi thiếu thông tin | tích hợp nhiều tài liệu | Tất cả |
|---|---:|---:|---:|---:|
| `full` | 70.6 / 73.5 / 73.5 | 41.2 / 17.6 / 17.6 | 39.1 / 30.2 / 29.9 | 52.3 / 45.2 / 45.1 |
| `rag1` | 67.6 / 79.4 / 75.0 | 23.5 / 17.6 / 20.6 | 45.1 / 29.9 / 28.2 | 49.9 / 47.5 / 45.6 |
| `full-given` | 73.5 / 70.6 / 77.9 | 72.7 / 66.7 / 66.7 | 51.7 / 33.5 / 35.5 | 66.0 / 57.0 / 60.2 |
| `rag1-given` | 82.4 / 82.4 / 86.8 | 60.6 / 57.6 / 57.6 | 52.9 / 35.0 / 37.0 | 65.4 / 58.6 / 60.7 |
| `base-given` | 76.5 / 70.6 / 75.0 | 75.8 / 63.6 / 63.6 | 48.3 / 29.3 / 30.9 | 66.9 / 54.7 / 56.7 |
| `ft-given` | 70.6 / 70.6 / 83.8 | 27.3 / 30.3 / 30.3 | 43.6 / 35.3 / 38.3 | 47.4 / 45.6 / 51.1 |
| `base` | 73.5 / 64.7 / 73.5 | 29.4 / 47.1 / 52.9 | 38.1 / 27.8 / 28.3 | 50.7 / 46.6 / 51.6 |
| `ft` | 70.6 / 61.8 / 73.5 | 0.0 / 0.0 / 0.0 | 35.9 / 27.5 / 29.9 | 42.7 / 35.8 / 41.5 |
| `closedbook` | 20.6 / 2.9 / 11.8 |  | 7.0 / 9.7 / 13.3 | 13.9 / 6.3 / 12.5 |

Chênh lệch A − B; `*` = CI 95% bootstrap ghép cặp không chứa 0:

| So sánh | Nhóm | chatbot, test | tự động, bộ này |
|---|---|---:|---:|
| `full` − `rag1` | tất cả | -0.5 | +2.4 |
| `full` − `rag1` | chống nhiễu | -1.5 | +2.9 |
| `full` − `rag1` | từ chối khi thiếu thông tin | -2.9 | +17.6 |
| `full` − `rag1` | tích hợp nhiều tài liệu | +1.8 | -6.0 * |
| `full-given` − `rag1-given` | tất cả | -0.5 | +0.6 |
| `full-given` − `rag1-given` | chống nhiễu | -8.8 | -8.8 |
| `full-given` − `rag1-given` | từ chối khi thiếu thông tin | +9.1 | +12.1 * |
| `full-given` − `rag1-given` | tích hợp nhiều tài liệu | -1.5 | -1.2 |
| `ft-given` − `base-given` | tất cả | -5.5 | -19.6 * |
| `ft-given` − `base-given` | chống nhiễu | +8.8 | -5.9 |
| `ft-given` − `base-given` | từ chối khi thiếu thông tin | -33.3 * | -48.5 * |
| `ft-given` − `base-given` | tích hợp nhiều tài liệu | +7.5 * | -4.8 |
| `ft` − `base` | tất cả | -10.1 * | -8.0 * |
| `ft` − `base` | chống nhiễu | +0.0 | -2.9 |
| `ft` − `base` | từ chối khi thiếu thông tin | -52.9 * | -29.4 * |
| `ft` − `base` | tích hợp nhiều tài liệu | +1.6 | -2.3 |
| `full` − `closedbook` | tất cả | +39.5 * | +41.2 * |
| `full` − `closedbook` | chống nhiễu | +61.8 * | +50.0 * |
| `full` − `closedbook` | tích hợp nhiều tài liệu | +16.6 * | +32.1 * |
