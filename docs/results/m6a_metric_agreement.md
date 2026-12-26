# M6a — Độ khớp của chỉ số tự động với điểm chatbot

Sinh bởi `scripts/m6a_auto_score.py --eval test`: đọc lại câu trả lời đã lưu và điểm đã chấm của M6 (`docs/results/m6_grades.csv`, bộ câu `8794494f0ecdf3a4…`), **không chạy model**. Điểm M6 chỉ dùng để chọn ngưỡng và kiểm chỉ số, không dùng để chọn prompt hay cấu hình. Định nghĩa: `src/eval/auto_metrics.py`; cách dùng và hạn chế: `docs/design-decisions.md` mục 11.1.

Ngưỡng bigram coverage: chống nhiễu ≥ 0.35, ý chính ≥ 0.30. 556 cặp (câu, câu trả lời) khác nhau; tích hợp tính trên từng ý chính, bỏ câu từ chối.

## 1. Độ khớp từng câu / từng ý

| Nhóm / loại con | n | tỉ lệ đúng (chatbot) | accuracy | kappa | precision | recall |
|---|---:|---:|---:|---:|---:|---:|
| chống nhiễu | 234 | 0.58 | 0.84 | 0.67 | 0.86 | 0.87 |
| – `noise_viquad` | 85 | 0.67 | 0.95 | 0.89 | 0.96 | 0.96 |
| – `noise_bkai` | 74 | 0.57 | 0.76 | 0.51 | 0.80 | 0.76 |
| – `noise_legal` | 75 | 0.49 | 0.79 | 0.57 | 0.76 | 0.84 |
| từ chối khi thiếu thông tin | 113 | 0.27 | 0.99 | 0.98 | 1.00 | 0.97 |
| – `refusal_adversarial` | 90 | 0.16 | 0.99 | 0.96 | 1.00 | 0.93 |
| – `refusal_missing` | 23 | 0.70 | 1.00 | 1.00 | 1.00 | 1.00 |
| tích hợp nhiều tài liệu | 836 | 0.31 | 0.92 | 0.80 | 0.88 | 0.85 |
| – `integration_expert` | 836 | 0.31 | 0.92 | 0.80 | 0.88 | 0.85 |

Đúng = chatbot chấm "correct" (chống nhiễu; "partial" tính là sai), "refused" (từ chối), ý nằm trong `covered` (tích hợp).

Tích hợp, điểm cả câu (n = 184): Pearson tự động ↔ chatbot 0.81; Pearson giữa độ dài câu trả lời và sai lệch (tự động − chatbot) 0.22 (dương = câu dài được chỉ số chấm rộng hơn).

## 2. Chọn ngưỡng

Ngưỡng có kappa cao nhất trên lưới 0,15–0,80. "Bỏ một câu": chọn ngưỡng trên các câu còn lại rồi chấm câu bị bỏ, để thấy mức lạc quan do chọn và kiểm trên cùng dữ liệu.

| Ngưỡng | chống nhiễu: kappa | accuracy | ý chính: kappa | precision | recall |
|---|---:|---:|---:|---:|---:|
| 0.15 | 0.46 | 0.76 | 0.50 | 0.56 | 0.95 |
| 0.20 | 0.54 | 0.79 | 0.71 | 0.72 | 0.92 |
| 0.25 | 0.61 | 0.82 | 0.76 | 0.80 | 0.88 |
| 0.30 | 0.63 | 0.82 | 0.80 | 0.88 | 0.85 |
| 0.35 | 0.67 | 0.84 | 0.80 | 0.92 | 0.80 |
| 0.40 | 0.63 | 0.82 | 0.79 | 0.94 | 0.78 |
| 0.45 | 0.64 | 0.82 | 0.76 | 0.95 | 0.74 |
| 0.50 | 0.60 | 0.80 | 0.74 | 0.95 | 0.70 |
| 0.55 | 0.64 | 0.82 | 0.73 | 0.99 | 0.67 |
| 0.60 | 0.63 | 0.81 | 0.72 | 0.99 | 0.65 |
| 0.65 | 0.62 | 0.81 | 0.67 | 0.99 | 0.60 |
| 0.70 | 0.58 | 0.78 | 0.62 | 0.99 | 0.55 |
| 0.75 | 0.53 | 0.75 | 0.60 | 1.00 | 0.52 |
| 0.80 | 0.49 | 0.73 | 0.53 | 1.00 | 0.46 |

- chống nhiễu, bỏ một câu: kappa 0.60, accuracy 0.80; ngưỡng được chọn: 0.35 (32 lượt), 0.55 (2 lượt).
- tích hợp nhiều tài liệu, bỏ một câu: kappa 0.80, accuracy 0.91; ngưỡng được chọn: 0.30 (32 lượt), 0.35 (1 lượt).

## 3. Thứ hạng các cấu hình M6

Điểm 0–100, lượt 1. Mỗi ô: chatbot / tự động.

| Cấu hình | chống nhiễu | từ chối khi thiếu thông tin | tích hợp nhiều tài liệu | Tất cả |
|---|---:|---:|---:|---:|
| `full` | 73.5 / 73.5 | 17.6 / 17.6 | 29.9 / 30.2 | 45.1 / 45.2 |
| `rag1` | 75.0 / 79.4 | 20.6 / 17.6 | 28.2 / 29.9 | 45.6 / 47.5 |
| `full-given` | 77.9 / 70.6 | 66.7 / 66.7 | 35.5 / 33.5 | 60.2 / 57.0 |
| `rag1-given` | 86.8 / 82.4 | 57.6 / 57.6 | 37.0 / 35.0 | 60.7 / 58.6 |
| `base-given` | 75.0 / 70.6 | 63.6 / 63.6 | 30.9 / 29.3 | 56.7 / 54.7 |
| `ft-given` | 83.8 / 70.6 | 30.3 / 30.3 | 38.3 / 35.3 | 51.1 / 45.6 |
| `base` | 73.5 / 64.7 | 52.9 / 47.1 | 28.3 / 27.8 | 51.6 / 46.6 |
| `ft` | 73.5 / 61.8 | 0.0 / 0.0 | 29.9 / 27.5 | 41.5 / 35.8 |
| `noplanner` | 73.5 / 73.5 | 17.6 / 17.6 | 28.2 / 29.9 | 44.4 / 45.1 |
| `rounds1-given` | 80.9 / 73.5 | 63.6 / 63.6 | 36.0 / 34.0 | 60.4 / 57.2 |
| `rounds3-given` | 83.8 / 79.4 | 66.7 / 66.7 | 35.5 / 33.5 | 62.2 / 60.1 |
| `gate-given` | 57.4 / 52.9 | 84.8 / 84.8 | 9.9 / 8.4 | 50.8 / 48.8 |
| `closedbook` | 11.8 / 2.9 |  | 13.3 / 9.7 | 12.5 / 6.3 |

Spearman giữa hai cách xếp hạng ("bỏ closedbook": cấu hình này thấp hẳn nên dễ làm hệ số đẹp lên):

| Phạm vi | số cấu hình | Spearman | bỏ closedbook | lệch trung bình | lệch lớn nhất |
|---|---:|---:|---:|---:|---:|
| tất cả | 13 | 0.96 | 0.94 | -2.6 | 6.3 |
| chống nhiễu | 13 | 0.71 | 0.63 | -5.4 | 13.2 |
| từ chối khi thiếu thông tin | 12 | 0.99 | 0.99 | -0.7 | 5.9 |
| tích hợp nhiều tài liệu | 13 | 0.88 | 0.85 | -1.3 | 3.6 |
| – `refusal_adversarial` | 12 | 0.99 | 0.99 | -0.7 | 5.9 |
| – `refusal_missing` | 7 | 1.00 | 1.00 | +0.0 | 0.0 |
| – `noise_viquad` | 13 | 0.63 | 0.51 | +0.3 | 8.3 |
| – `noise_bkai` | 13 | 0.92 | 0.90 | -12.9 | 27.3 |
| – `noise_legal` | 13 | 0.88 | 0.85 | -4.2 | 27.3 |
| – `integration_expert` | 13 | 0.88 | 0.85 | -1.3 | 3.6 |

## 4. Hướng của các so sánh ghép cặp

Chênh lệch điểm A − B; `*` = CI 95% bootstrap không chứa 0. Chatbot thấy khác biệt rõ ở 11 ô, chỉ số tự động cùng dấu ở 11 và cũng rõ ở 8. Chỉ số tự động thấy khác biệt rõ ở 10 ô, chatbot cùng dấu ở 10.

| So sánh | Nhóm | chatbot | tự động |
|---|---|---:|---:|
| `full` − `rag1` | tất cả | -0.5 | -2.3 |
| `full` − `rag1` | chống nhiễu | -1.5 | -5.9 |
| `full` − `rag1` | từ chối khi thiếu thông tin | -2.9 | +0.0 |
| `full` − `rag1` | tích hợp nhiều tài liệu | +1.8 | +0.2 |
| `full-given` − `rag1-given` | tất cả | -0.5 | -1.5 |
| `full-given` − `rag1-given` | chống nhiễu | -8.8 | -11.8 * |
| `full-given` − `rag1-given` | từ chối khi thiếu thông tin | +9.1 | +9.1 |
| `full-given` − `rag1-given` | tích hợp nhiều tài liệu | -1.5 | -1.5 |
| `ft-given` − `base-given` | tất cả | -5.5 | -9.0 * |
| `ft-given` − `base-given` | chống nhiễu | +8.8 | +0.0 |
| `ft-given` − `base-given` | từ chối khi thiếu thông tin | -33.3 * | -33.3 * |
| `ft-given` − `base-given` | tích hợp nhiều tài liệu | +7.5 * | +6.0 |
| `ft` − `base` | tất cả | -10.1 * | -10.8 * |
| `ft` − `base` | chống nhiễu | +0.0 | -2.9 |
| `ft` − `base` | từ chối khi thiếu thông tin | -52.9 * | -47.1 * |
| `ft` − `base` | tích hợp nhiều tài liệu | +1.6 | -0.3 |
| `full` − `noplanner` | tất cả | +0.7 | +0.1 |
| `full` − `noplanner` | chống nhiễu | +0.0 | +0.0 |
| `full` − `noplanner` | từ chối khi thiếu thông tin | +0.0 | +0.0 |
| `full` − `noplanner` | tích hợp nhiều tài liệu | +1.8 | +0.2 |
| `full-given` − `rounds1-given` | tất cả | -0.2 | -0.2 |
| `full-given` − `rounds1-given` | chống nhiễu | -2.9 | -2.9 |
| `full-given` − `rounds1-given` | từ chối khi thiếu thông tin | +3.0 | +3.0 |
| `full-given` − `rounds1-given` | tích hợp nhiều tài liệu | -0.5 | -0.5 |
| `rounds3-given` − `full-given` | tất cả | +2.0 | +3.0 |
| `rounds3-given` − `full-given` | chống nhiễu | +5.9 | +8.8 |
| `rounds3-given` − `full-given` | từ chối khi thiếu thông tin | +0.0 | +0.0 |
| `rounds3-given` − `full-given` | tích hợp nhiều tài liệu | +0.0 | +0.0 |
| `gate-given` − `full-given` | tất cả | -9.4 * | -8.3 |
| `gate-given` − `full-given` | chống nhiễu | -20.6 * | -17.6 |
| `gate-given` − `full-given` | từ chối khi thiếu thông tin | +18.2 * | +18.2 * |
| `gate-given` − `full-given` | tích hợp nhiều tài liệu | -25.6 * | -25.1 * |
| `full` − `closedbook` | tất cả | +39.5 * | +45.9 * |
| `full` − `closedbook` | chống nhiễu | +61.8 * | +70.6 * |
| `full` − `closedbook` | tích hợp nhiều tài liệu | +16.6 * | +20.5 * |
