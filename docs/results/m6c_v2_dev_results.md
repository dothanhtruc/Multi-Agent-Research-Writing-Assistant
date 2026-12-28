# M6c — Model fine-tune trên dữ liệu dạng RAG, so trên bộ dev (dữ liệu bản 2)

Sinh bởi `scripts/m6c_report.py`; bộ câu dev `ac2003d9a5402e97…`, cấu hình M6b (chỉ Writer, prompt `writer` v4), 1 lượt, chỉ số tự động (`src/eval/auto_metrics.py`), điểm 0–100. Không dùng bộ test. Phân tích: `docs/design-decisions.md` mục 11.4.

## 1. Áp tiêu chí khai báo trước

R2 so với L, trung bình hai chế độ given và retrieved. Dùng R2 cho M6d chỉ khi đạt mọi dòng.

| Tiêu chí | Cần | Đo được | Kết quả |
|---|---:|---:|---:|
| điểm chống nhiễu + từ chối so với L | ≥ +3 | +15.0 | đạt |
| chống nhiễu so với L | ≥ −3 | -2.9 | đạt |
| từ chối nhầm, nhóm chống nhiễu | ≤ 5% | 10.3 | **không đạt** |
| từ chối nhầm, nhóm tích hợp | ≤ 5% | 9.1 | **không đạt** |
| tích hợp so với L (chép ≥ 80% = 0 điểm) | ≥ −3 | -3.1 | **không đạt** |

**Không đạt: chưa dùng R2 cho M6d**

## 2. Điểm theo nhóm

Nhóm từ chối ở retrieved chỉ gồm câu đối kháng.

| Model | Ngữ cảnh | Tất cả | chống nhiễu | từ chối khi thiếu thông tin | tích hợp nhiều tài liệu | `refusal_adversarial` | `refusal_missing` | `noise_viquad` | `noise_bkai` | `noise_legal` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L (gốc, llama.cpp) | given | 64.0 | 79.4 | 60.6 | 51.4 | 41.2 | 81.2 | 75.0 | 72.7 | 90.9 |
| R (fine-tune RAG) | given | 84.5 | 73.5 | 84.8 | 95.5 | 70.6 | 100.0 | 50.0 | 72.7 | 100.0 |
| R2 (fine-tune RAG, dữ liệu bản 2) | given | 71.0 | 73.5 | 87.9 | 51.4 | 76.5 | 100.0 | 58.3 | 72.7 | 90.9 |
| F (fine-tune) | given | 46.4 | 70.6 | 24.2 | 43.6 | 5.9 | 43.8 | 66.7 | 72.7 | 72.7 |
| L (gốc, llama.cpp) | retrieved | 51.9 | 73.5 | 23.5 | 44.1 | 23.5 |  | 58.3 | 81.8 | 81.8 |
| R (fine-tune RAG) | retrieved | 65.9 | 64.7 | 70.6 | 64.6 | 70.6 |  | 41.7 | 63.6 | 90.9 |
| R2 (fine-tune RAG, dữ liệu bản 2) | retrieved | 61.4 | 73.5 | 82.4 | 38.0 | 82.4 |  | 66.7 | 81.8 | 72.7 |
| F (fine-tune) | retrieved | 41.3 | 67.6 | 0.0 | 35.4 | 0.0 |  | 58.3 | 72.7 | 72.7 |

## 3. So sánh ghép cặp

Trung bình hai chế độ. CI 95%: bootstrap trên câu hỏi; `*` = CI không chứa 0.

| So sánh | Điểm | Chênh lệch | CI 95% | Chống nhiễu | Latency |
|---|---:|---:|---:|---:|---:|
| R2 (fine-tune RAG, dữ liệu bản 2) − L (gốc, llama.cpp) | 66.2 | +8.3 * | [+0.4; +16.2] | -2.9 | 1.12× |
| R2 (fine-tune RAG, dữ liệu bản 2) − R (fine-tune RAG) | 66.2 | -9.0 * | [-15.7; -2.2] | +4.4 | 0.78× |
| R (fine-tune RAG) − L (gốc, llama.cpp) | 75.2 | +17.3 * | [+9.6; +25.1] | -7.4 | 1.44× |

Số câu đổi điểm khi chuyển L → R2:

| Ngữ cảnh | Nhóm | n | tốt hơn | kém hơn |
|---|---|---:|---:|---:|
| given | chống nhiễu | 34 | 2 | 4 |
| given | từ chối khi thiếu thông tin | 33 | 9 | 0 |
| given | tích hợp nhiều tài liệu | 33 | 8 | 7 |
| retrieved | chống nhiễu | 34 | 4 | 4 |
| retrieved | từ chối khi thiếu thông tin | 17 | 10 | 0 |
| retrieved | tích hợp nhiều tài liệu | 33 | 4 | 8 |

## 4. Từ chối, trích dẫn, độ dài

Mọi cột là %, trừ độ dài (trung vị số âm tiết của câu không từ chối). Từ chối đúng = tỉ lệ từ chối ở nhóm từ chối. Trích đúng gold: nhóm chống nhiễu. Chép = trung vị tỉ lệ bigram của ngữ cảnh có trong câu trả lời.

| Model | Ngữ cảnh | từ chối đúng | từ chối nhầm: chống nhiễu | từ chối nhầm: tích hợp | dùng bẫy | có trích dẫn | trích đúng gold | dài: chống nhiễu | dài: tích hợp | chép: tích hợp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L (gốc, llama.cpp) | given | 60.6 | 0.0 | 0.0 | 23.5 | 41.2 | 26.5 | 41 | 72 | 30.4 |
| R (fine-tune RAG) | given | 84.9 | 5.9 | 0.0 | 17.6 | 100.0 | 100.0 | 36 | 162 | 100.0 |
| R2 (fine-tune RAG, dữ liệu bản 2) | given | 87.9 | 11.8 | 9.1 | 23.5 | 100.0 | 100.0 | 36 | 75 | 42.0 |
| F (fine-tune) | given | 24.2 | 0.0 | 3.0 | 41.2 | 0.0 | 0.0 | 30 | 56 | 29.1 |
| L (gốc, llama.cpp) | retrieved | 23.5 | 0.0 | 0.0 | 35.3 | 55.0 | 50.0 | 43 | 56 | 29.5 |
| R (fine-tune RAG) | retrieved | 70.6 | 8.8 | 0.0 | 17.6 | 100.0 | 93.5 | 36 | 163 | 98.0 |
| R2 (fine-tune RAG, dữ liệu bản 2) | retrieved | 82.3 | 8.8 | 9.1 | 17.6 | 100.0 | 96.8 | 38 | 58 | 31.6 |
| F (fine-tune) | retrieved | 0.0 | 0.0 | 0.0 | 47.1 | 1.2 | 2.9 | 32 | 51 | 28.4 |

## 5. Điểm tích hợp có đo được tổng hợp không

Phân tích thêm **sau** khi có kết quả, không tham gia tiêu chí. Mốc chép hết = điểm khi ghép nguyên văn mọi tài liệu, không dùng LLM. Câu chép ≥ 90% = câu trả lời chứa ít nhất 90% bigram của ngữ cảnh. Đoạn thừa = đoạn không thuộc câu hỏi, tính là bị chép khi ≥ 90% bigram của nó có trong câu trả lời.

| Model | Ngữ cảnh | điểm tích hợp | mốc chép hết | câu chép ≥ 90% | đoạn thừa bị chép | điểm hai nhóm còn lại |
|---|---|---:|---:|---:|---:|---:|
| L (gốc, llama.cpp) | given | 51.4 | 100.0 | 3.0 |  | 70.1 |
| R (fine-tune RAG) | given | 95.5 | 100.0 | 66.7 |  | 79.1 |
| R2 (fine-tune RAG, dữ liệu bản 2) | given | 51.4 | 100.0 | 6.1 |  | 80.6 |
| F (fine-tune) | given | 43.6 | 100.0 | 3.0 |  | 47.8 |
| L (gốc, llama.cpp) | retrieved | 44.1 | 67.3 | 0.0 | 1/62 | 56.9 |
| R (fine-tune RAG) | retrieved | 64.6 | 67.3 | 63.6 | 39/62 | 66.7 |
| R2 (fine-tune RAG, dữ liệu bản 2) | retrieved | 38.0 | 67.3 | 0.0 | 1/62 | 76.5 |
| F (fine-tune) | retrieved | 35.4 | 67.3 | 0.0 | 2/62 | 45.1 |

## 6. Chi phí và trạng thái

| Run | câu | ok/degraded/error | s/câu | p90 | token vào | token ra | phút |
|---|---:|---:|---:|---:|---:|---:|---:|
| `w-base-given` | 100 | 100/0/0 | 5.94 | 8.44 | 1075 | 66 | 10.1 |
| `w-base` | 84 | 84/0/0 | 7.52 | 10.05 | 1075 | 75 | 11.4 |
| `w-rag-given` | 100 | 100/0/0 | 8.59 | 13.27 | 1075 | 102 | 14.6 |
| `w-rag` | 84 | 84/0/0 | 10.85 | 16.93 | 1075 | 120 | 15.7 |
| `w-rag2-given` | 100 | 100/0/0 | 6.71 | 10.30 | 1075 | 66 | 11.4 |
| `w-rag2` | 84 | 84/0/0 | 8.39 | 11.41 | 1075 | 63 | 12.3 |
| `w-ft-given` | 100 | 100/0/0 | 6.89 | 9.97 | 1075 | 66 | 11.7 |
| `w-ft` | 84 | 84/0/0 | 7.11 | 9.64 | 1075 | 58 | 10.7 |
