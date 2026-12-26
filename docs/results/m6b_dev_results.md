# M6b — So phương án prompt Writer và cấu hình trên bộ dev

Sinh bởi `scripts/m6b_report.py`; bộ câu dev `ac2003d9a5402e97…`, 1 lượt mỗi phương án, chỉ số tự động (`src/eval/auto_metrics.py`), điểm 0–100. Không dùng bộ test. Phân tích: `docs/design-decisions.md` mục 11.2.

## 1. Phương án

- `v0`: mốc: chỉ Writer, prompt v4 (như rag1), chạy lại cùng đợt
- `v1`: writer_v5: trả lời đủ ý, bỏ mức 150 từ
- `v2`: writer_v6: kiểm đúng đối tượng, từ chối đúng câu cố định
- `v3`: writer_v7: v1 + v2
- `v4`: writer_v8: v3 + hai ví dụ mẫu từ train
- `v5`: v0 + truy xuất 8 đoạn, ngân sách passages 2400 token
- `v6`: v0 + Planner (truy vấn con)
- `v7`: v0 + vòng Critic–Editor (tối đa 2), Editor 768 token

## 2. Điểm theo nhóm

Nhóm từ chối ở retrieved chỉ gồm câu đối kháng.

| Run | Tất cả | chống nhiễu | từ chối khi thiếu thông tin | tích hợp nhiều tài liệu | `refusal_adversarial` | `refusal_missing` | `noise_viquad` | `noise_bkai` | `noise_legal` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0` | 52.4 | 70.6 | 23.5 | 48.4 | 23.5 |  | 58.3 | 81.8 | 72.7 |
| `v1` | 48.6 | 70.6 | 35.3 | 32.7 | 35.3 |  | 66.7 | 81.8 | 63.6 |
| `v2` | 55.0 | 73.5 | 52.9 | 37.0 | 52.9 |  | 66.7 | 81.8 | 72.7 |
| `v3` | 51.5 | 67.6 | 64.7 | 28.1 | 64.7 |  | 58.3 | 81.8 | 63.6 |
| `v4` | 50.4 | 67.6 | 64.7 | 25.2 | 64.7 |  | 50.0 | 81.8 | 72.7 |
| `v5` | 50.4 | 73.5 | 17.6 | 43.4 | 17.6 |  | 58.3 | 81.8 | 81.8 |
| `v6` | 52.3 | 73.5 | 29.4 | 42.3 | 29.4 |  | 58.3 | 81.8 | 81.8 |
| `v7` | 53.5 | 70.6 | 35.3 | 45.3 | 35.3 |  | 58.3 | 81.8 | 72.7 |
| `v0-given` | 65.1 | 82.4 | 60.6 | 51.8 | 41.2 | 81.2 | 83.3 | 72.7 | 90.9 |
| `v1-given` | 56.5 | 70.6 | 63.6 | 34.8 | 41.2 | 87.5 | 58.3 | 81.8 | 72.7 |
| `v2-given` | 63.9 | 70.6 | 72.7 | 48.1 | 52.9 | 93.8 | 58.3 | 81.8 | 72.7 |
| `v3-given` | 58.3 | 61.8 | 78.8 | 34.2 | 58.8 | 100.0 | 50.0 | 72.7 | 63.6 |
| `v4-given` | 59.6 | 64.7 | 78.8 | 35.1 | 58.8 | 100.0 | 58.3 | 63.6 | 72.7 |
| `v7-given` | 67.5 | 73.5 | 78.8 | 50.1 | 64.7 | 93.8 | 58.3 | 72.7 | 90.9 |

## 3. So sánh ghép cặp và điều kiện loại

Điểm = trung bình các chế độ chung. CI 95%: bootstrap trên câu hỏi. `*` = CI không chứa 0. Latency = s/câu so với `v0`. Nháp giống = số câu Writer viết y hệt bên kia.

| So sánh | Chế độ | Điểm | Chênh lệch | CI 95% | Chống nhiễu | Latency | Nháp giống |
|---|---|---:|---:|---:|---:|---:|---:|
| `v1` − `v0` | given + retrieved | 52.5 | -6.2 * | [-10.9; -1.2] | -5.9 | 0.98× | 54/184 |
| `v2` − `v0` | given + retrieved | 59.5 | +0.7 | [-4.2; +5.9] | -4.4 | 1.03× | 71/184 |
| `v3` − `v0` | given + retrieved | 54.9 | -3.8 | [-10.2; +2.8] | -11.8 | 0.96× | 55/184 |
| `v4` − `v0` | given + retrieved | 55.0 | -3.8 | [-10.8; +3.6] | -10.3 | 1.07× | 44/184 |
| `v5` − `v0` | retrieved | 50.4 | -2.0 | [-7.7; +3.5] | +2.9 | 1.27× | 18/84 |
| `v6` − `v0` | retrieved | 52.3 | -0.0 | [-3.7; +4.3] | +2.9 | 1.21× | 61/84 |
| `v7` − `v0` | given + retrieved | 60.5 | +1.8 | [-2.1; +6.1] | -4.4 | 2.99× | 174/184 |

## 4. Áp tiêu chí

Loại nếu chống nhiễu giảm quá 3 điểm hoặc latency quá 2× `v0`; hơn dưới 2 điểm thì giữ bản đơn giản hơn; vòng Critic–Editor cần ≥ 3 điểm, không tính latency.

- Chọn prompt: v1: 52.5 (-6.2 so với v0) → loại: chống nhiễu -5.9
- v2: 59.5 (+0.7 so với v0) → loại: chống nhiễu -4.4
- v3: 54.9 (-3.8 so với v0) → loại: chống nhiễu -11.8
- v4: 55.0 (-3.8 so với v0) → loại: chống nhiễu -10.3
- cao nhất trong các phương án không bị loại: v0; được chọn: v0
- v5 so với v0: -2.0 → giữ v0: chỉ -2.0 (cần ≥ 2)
- v6 so với v0: -0.0 → giữ v0: chỉ -0.0 (cần ≥ 2)
- v7 so với v0: +1.8 → giữ v0: chống nhiễu -4.4, chỉ +1.8 (cần ≥ 3)

**Cấu hình được chọn: `v0`**

## 5. Số phụ

Độ dài = trung vị số âm tiết (câu không từ chối). Chép = trung vị tỉ lệ bigram của toàn bộ ngữ cảnh có trong câu trả lời. Các cột còn lại là %.

| Run | dài: chống nhiễu | dài: tích hợp | chép: tích hợp | từ chối nhầm: chống nhiễu | từ chối nhầm: tích hợp | dùng bẫy | có trích dẫn | ý chính trong ngữ cảnh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0` | 46 | 66 | 31.9 | 0.0 | 0.0 | 35.3 | 60.0 | 64.3 |
| `v0-given` | 41 | 66 | 33.1 | 0.0 | 0.0 | 35.3 | 42.5 | 100.0 |
| `v1` | 44 | 58 | 25.9 | 0.0 | 18.2 | 41.2 | 76.4 | 64.3 |
| `v1-given` | 38 | 65 | 28.6 | 11.8 | 21.2 | 29.4 | 67.7 | 100.0 |
| `v2` | 52 | 58 | 24.1 | 0.0 | 6.1 | 29.4 | 50.7 | 64.3 |
| `v2-given` | 33 | 75 | 32.1 | 8.8 | 9.1 | 29.4 | 34.3 | 100.0 |
| `v3` | 42 | 61 | 29.5 | 0.0 | 24.2 | 29.4 | 55.4 | 64.3 |
| `v3-given` | 39 | 57 | 30.4 | 23.5 | 27.3 | 29.4 | 40.4 | 100.0 |
| `v4` | 39 | 58 | 30.2 | 0.0 | 42.4 | 23.5 | 69.5 | 64.3 |
| `v4-given` | 50 | 86 | 41.0 | 23.5 | 39.4 | 29.4 | 52.8 | 100.0 |
| `v5` | 53 | 74 | 15.6 | 0.0 | 3.0 | 47.1 | 48.8 | 70.5 |
| `v6` | 42 | 62 | 29.8 | 0.0 | 3.0 | 35.3 | 59.0 | 63.4 |
| `v7` | 42 | 63 | 29.5 | 0.0 | 0.0 | 29.4 | 64.1 | 64.3 |
| `v7-given` | 57 | 66 | 35.4 | 8.8 | 3.0 | 23.5 | 45.7 | 100.0 |

Bản nháp Writer → bản cuối (phương án có vòng Critic–Editor):

| Run | Nhóm | n | đổi | tốt hơn | kém hơn | nháp | cuối |
|---|---|---:|---:|---:|---:|---:|---:|
| `v7` | tích hợp nhiều tài liệu | 33 | 7 | 2 | 2 | 45.4 | 45.3 |
| `v7` | chống nhiễu | 34 | 5 | 0 | 0 | 70.6 | 70.6 |
| `v7` | từ chối khi thiếu thông tin | 17 | 3 | 2 | 0 | 23.5 | 35.3 |
| `v7-given` | tích hợp nhiều tài liệu | 33 | 6 | 1 | 3 | 51.8 | 50.0 |
| `v7-given` | chống nhiễu | 34 | 8 | 0 | 3 | 82.3 | 73.5 |
| `v7-given` | từ chối khi thiếu thông tin | 33 | 8 | 6 | 0 | 60.6 | 78.8 |

## 6. Chi phí và trạng thái

| Run | câu | ok/degraded/error | s/câu | p90 | lời gọi LLM | token vào | token ra | phút |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0` | 84 | 84/0/0 | 8.25 | 12.67 | 1.0 | 1075 | 83 | 11.9 |
| `v0-given` | 100 | 100/0/0 | 7.35 | 10.32 | 1.0 | 1075 | 72 | 12.3 |
| `v1` | 84 | 84/0/0 | 8.37 | 11.76 | 1.0 | 1145 | 68 | 12.3 |
| `v1-given` | 100 | 100/0/0 | 6.85 | 10.36 | 1.0 | 1145 | 63 | 11.5 |
| `v2` | 84 | 84/0/0 | 9.08 | 13.53 | 1.0 | 1167 | 75 | 13.1 |
| `v2-given` | 100 | 100/0/0 | 6.95 | 9.94 | 1.0 | 1167 | 65 | 11.7 |
| `v3` | 84 | 84/0/0 | 8.45 | 11.54 | 1.0 | 1237 | 66 | 12.4 |
| `v3-given` | 100 | 100/0/0 | 6.54 | 9.96 | 1.0 | 1237 | 54 | 11.0 |
| `v4` | 84 | 84/0/0 | 8.98 | 12.54 | 1.0 | 1771 | 76 | 13.0 |
| `v4-given` | 100 | 100/0/0 | 7.74 | 11.81 | 1.0 | 1771 | 67 | 13.0 |
| `v5` | 84 | 84/0/0 | 10.47 | 14.10 | 1.0 | 1507 | 81 | 15.2 |
| `v6` | 84 | 84/0/0 | 9.95 | 13.93 | 2.0 | 1746 | 135 | 14.3 |
| `v7` | 84 | 84/0/0 | 24.39 | 50.41 | 2.44 | 2846 | 277 | 34.5 |
| `v7-given` | 100 | 99/1/0 | 22.26 | 40.22 | 2.41 | 2809 | 255 | 37.2 |

`v0` là `rag1`/`rag1-given` của M6a chạy lại: 147/184 câu trả lời giống hệt từng chữ.
