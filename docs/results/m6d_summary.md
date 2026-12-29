# M6d — Tổng kết phần cải thiện

Sinh bởi `scripts/m6d_report.py` từ kết quả đã lưu của M6–M6c; **không chạy thêm câu nào trên test và không chấm thêm**. Bộ test `8794494f0ecdf3a4…`, bộ dev `ac2003d9a5402e97…`. Điểm 0–100. Phân tích: `docs/design-decisions.md` mục 11.5.

- **v1**: hệ thống đầy đủ (`full`, `full-given`). **v2**: cấu hình chọn trên dev, RAG một bước với prompt và model gốc (`configs/m6b.yaml`), chính là `rag1`, `rag1-given` của M6.
- Bộ test đã dùng ở M6 để rút ra các điểm yếu mà M6a–M6c tìm cách sửa, nên không phải dữ liệu chưa từng dùng.
- Điểm test (chatbot) và điểm dev (chỉ số tự động) là hai thang khác nhau, không so số tuyệt đối.

## 1. v2 = `rag1`

`configs/m6b.yaml` có mã hash `39c6bd6f020f`. Config trong manifest của các run test:

| Run | Mã hash | Khác `configs/m6b.yaml` | Bước đã chạy (số lần) |
|---|---|---|---|
| `m6-rag1-r1` | `39c6bd6f020f` | thiếu `agents.writer.template` (thêm ở M6b, mặc định `writer` là prompt cũ) | retriever 84, writer 84 |
| `m6-rag1-r2` | `39c6bd6f020f` | thiếu `agents.writer.template` (thêm ở M6b, mặc định `writer` là prompt cũ) | retriever 84, writer 84 |
| `m6-rag1-given-r1` | `89339b6e0d15` | thiếu `agents.writer.template` (thêm ở M6b, mặc định `writer` là prompt cũ); `pipeline.use_planner`: True (m6b.yaml: False) | context 100, writer 100 |
| `m6-rag1-given-r2` | `89339b6e0d15` | thiếu `agents.writer.template` (thêm ở M6b, mặc định `writer` là prompt cũ); `pipeline.use_planner`: True (m6b.yaml: False) | context 100, writer 100 |

Ở chế độ given, `use_planner` không có tác dụng: không lượt nào có bước `planner`. Hai lượt giống hệt nhau: `rag1` 84/84 câu, `rag1-given` 100/100 câu.

## 2. Bảng A: v1 và v2 trên test

Điểm do chatbot chấm ở M6 (Claude Opus 5.6, effort High). **Chênh lệch = v2 − v1**, ngược dấu với `m6_comparisons.csv`; `*` = CI 95% không chứa 0. "Do bản nháp" = phần chênh lệch đã có ở bản nháp Writer (runtime, và ngữ cảnh khác do Planner); phần còn lại là tác dụng của việc bỏ Critic–Editor.

### retrieved

| Phạm vi | n | v1 | v2 | v2 − v1 | CI 95% | thắng/thua | nháp giống | do bản nháp | n (bỏ cờ) | v2 − v1 (bỏ cờ) | CI 95% (bỏ cờ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tất cả | 84 | 45.1 | 45.6 | +0.5 | [-1.3; +2.7] | 3/3 | 63/84 | -0.7 | 73 | +0.6 | [-1.6; +3.1] |
| chống nhiễu | 34 | 73.5 | 75.0 | +1.5 | [+0.0; +4.4] | 1/0 | 27/34 | +0.0 | 29 | +1.7 | [+0.0; +5.2] |
| từ chối khi thiếu thông tin | 17 | 17.6 | 20.6 | +2.9 | [+0.0; +8.8] | 1/0 | 12/17 | +0.0 | 14 | +3.6 | [+0.0; +10.7] |
| tích hợp nhiều tài liệu | 33 | 29.9 | 28.2 | -1.8 | [-4.8; +0.5] | 1/3 | 24/33 | -1.8 | 30 | -1.9 | [-5.3; +0.8] |
| – `refusal_adversarial` | 17 | 17.6 | 20.6 | +2.9 | [+0.0; +8.8] | 1/0 | 12/17 | +0.0 | 14 | +3.6 | [+0.0; +10.7] |
| – `noise_viquad` | 12 | 83.3 | 83.3 | +0.0 | [+0.0; +0.0] | 0/0 | 8/12 | +0.0 | 9 | +0.0 | [+0.0; +0.0] |
| – `noise_bkai` | 11 | 86.4 | 86.4 | +0.0 | [+0.0; +0.0] | 0/0 | 11/11 | +0.0 | 11 | +0.0 | [+0.0; +0.0] |
| – `noise_legal` | 11 | 50.0 | 54.5 | +4.5 | [+0.0; +13.6] | 1/0 | 8/11 | +0.0 | 9 | +5.6 | [+0.0; +16.7] |
| – `integration_expert` | 33 | 29.9 | 28.2 | -1.8 | [-4.8; +0.5] | 1/3 | 24/33 | -1.8 | 30 | -1.9 | [-5.3; +0.8] |

### given

| Phạm vi | n | v1 | v2 | v2 − v1 | CI 95% | thắng/thua | nháp giống | do bản nháp | n (bỏ cờ) | v2 − v1 (bỏ cờ) | CI 95% (bỏ cờ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tất cả | 100 | 60.2 | 60.7 | +0.5 | [-4.5; +5.3] | 6/3 | 92/100 | +2.0 | 89 | +1.7 | [-3.2; +6.9] |
| chống nhiễu | 34 | 77.9 | 86.8 | +8.8 | [+0.0; +20.6] | 3/0 | 26/34 | +5.9 | 29 | +10.3 | [+0.0; +24.1] |
| từ chối khi thiếu thông tin | 33 | 66.7 | 57.6 | -9.1 | [-21.2; +0.0] | 0/3 | 33/33 | +0.0 | 30 | -6.7 | [-16.7; +0.0] |
| tích hợp nhiều tài liệu | 33 | 35.5 | 37.0 | +1.5 | [+0.0; +3.0] | 3/0 | 33/33 | +0.0 | 30 | +1.7 | [+0.0; +3.9] |
| – `refusal_adversarial` | 17 | 35.3 | 17.6 | -17.6 | [-35.3; +0.0] | 0/3 | 17/17 | +0.0 | 14 | -14.3 | [-35.7; +0.0] |
| – `refusal_missing` | 16 | 100.0 | 100.0 | +0.0 | [+0.0; +0.0] | 0/0 | 16/16 | +0.0 | 16 | +0.0 | [+0.0; +0.0] |
| – `noise_viquad` | 12 | 83.3 | 91.7 | +8.3 | [+0.0; +25.0] | 1/0 | 10/12 | +0.0 | 9 | +11.1 | [+0.0; +33.3] |
| – `noise_bkai` | 11 | 77.3 | 86.4 | +9.1 | [+0.0; +27.3] | 1/0 | 8/11 | +9.1 | 11 | +9.1 | [+0.0; +27.3] |
| – `noise_legal` | 11 | 72.7 | 81.8 | +9.1 | [+0.0; +27.3] | 1/0 | 8/11 | +9.1 | 9 | +11.1 | [+0.0; +33.3] |
| – `integration_expert` | 33 | 35.5 | 37.0 | +1.5 | [+0.0; +3.0] | 3/0 | 33/33 | +0.0 | 30 | +1.7 | [+0.0; +3.9] |

### Chi phí

Lượt 2, lúc máy ở trạng thái bình thường (mục 10.9). Lời gọi LLM và token giống nhau ở hai lượt, còn latency phụ thuộc trạng thái máy.

| Ngữ cảnh (v1 → v2) | lời gọi LLM/câu | token vào | token ra | s/câu | v1 chậm hơn |
|---|---:|---:|---:|---:|---:|
| retrieved | 3.36 → 1.00 | 3549 → 1119 | 286 → 65 | 19.6 → 4.5 | 4.4× |
| given | 2.18 → 1.00 | 2557 → 1108 | 190 → 58 | 13.6 → 4.1 | 3.3× |

## 3. Bảng B: mọi hướng cải thiện đã thử trên dev

Chỉ số tự động, trung bình given và retrieved (V5, V6 chỉ có retrieved, so với mốc ở retrieved). Mỗi khối có **mốc riêng**, không so chéo hai khối. "Từ chối" là số câu trả lời gộp các chế độ đã chạy, trong ngoặc là của mốc. Cột "chống nhiễu + từ chối" tính thống nhất cho mọi hướng **sau khi có kết quả**: chỉ R2 dùng nó làm tiêu chí. Thêm cột này vì điểm tích hợp của R bị thổi phồng do chép tài liệu (mục 11.3).

### Prompt và cấu hình (M6b), so với D = `v0`

| Hướng | Nội dung | Δ tất cả [CI 95%] | Δ chống nhiễu | Δ chống nhiễu + từ chối [CI 95%] | từ chối đúng | nhầm: chống nhiễu | nhầm: tích hợp | latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| V1 | prompt `writer_v5`: trả lời đủ ý | -6.2 [-10.9; -1.2] | -5.9 | -0.3 [-6.5; +6.0] | 27/50 (24) | 4/68 (0) | 13/66 (0) | 0.98× |
| V2 | prompt `writer_v6`: kiểm đúng đối tượng | +0.7 [-4.2; +5.9] | -4.4 | +5.9 [-1.1; +13.1] | 33/50 (24) | 3/68 (0) | 5/66 (0) | 1.03× |
| V3 | prompt `writer_v7` = V1 + V2 | -3.8 [-10.2; +2.8] | -11.8 | +5.1 [-3.2; +13.6] | 37/50 (24) | 8/68 (0) | 17/66 (0) | 0.96× |
| V4 | prompt `writer_v8` = V3 + 2 ví dụ | -3.8 [-10.8; +3.6] | -10.3 | +5.9 [-3.3; +15.2] | 37/50 (24) | 8/68 (0) | 27/66 (0) | 1.07× |
| V5 | `top_k` 8, 2400 token | -2.0 [-7.7; +3.5] | +2.9 | +0.0 [-7.8; +7.8] | 3/17 (4) | 0/34 (0) | 1/33 (0) | 1.27× |
| V6 | + Planner | -0.0 [-3.7; +4.3] | +2.9 | +3.9 [+0.0; +9.8] | 5/17 (4) | 0/34 (0) | 1/33 (0) | 1.21× |
| V7 | + Critic–Editor, tối đa 2 vòng | +1.8 [-2.1; +6.1] | -4.4 | +4.2 [-1.5; +10.7] | 32/50 (24) | 3/68 (0) | 1/66 (0) | 2.99× |

### Fine-tune (M5, M6c), so với L = `w-base`

| Hướng | Nội dung | Δ tất cả [CI 95%] | Δ chống nhiễu | Δ chống nhiễu + từ chối [CI 95%] | từ chối đúng | nhầm: chống nhiễu | nhầm: tích hợp | latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| F | SFT trên vi-alpaca (M5) | -14.1 [-20.5; -8.1] | -7.4 | -17.1 [-26.1; -9.0] | 8/50 (24) | 0/68 (0) | 1/66 (0) | 1.04× |
| R | SFT dạng RAG, dữ liệu bản 1 | +17.3 [+9.6; +25.1] | -7.4 | +9.4 [-1.7; +20.0] | 40/50 (24) | 5/68 (0) | 0/66 (0) | 1.44× |
| R2 | SFT dạng RAG, dữ liệu bản 2 | +8.3 [+0.4; +16.2] | -2.9 | +15.0 [+3.8; +26.4] | 43/50 (24) | 7/68 (0) | 6/66 (0) | 1.12× |

### Tiêu chí

Ba bộ tiêu chí, mỗi bộ duyệt trước khi chạy hoặc train: `src/eval/m6b.py`, `src/eval/m6c.py`.

| Hướng | Bộ tiêu chí | Kết quả | Vì sao không đạt |
|---|---|---|---|
| V1 | M6b | **không đạt** | chống nhiễu -5.9; điểm -6.2 (cần ≥ +2) |
| V2 | M6b | **không đạt** | chống nhiễu -4.4; điểm +0.7 (cần ≥ +2) |
| V3 | M6b | **không đạt** | chống nhiễu -11.8; điểm -3.8 (cần ≥ +2) |
| V4 | M6b | **không đạt** | chống nhiễu -10.3; điểm -3.8 (cần ≥ +2) |
| V5 | M6b | **không đạt** | điểm -2.0 (cần ≥ +2) |
| V6 | M6b | **không đạt** | điểm -0.0 (cần ≥ +2) |
| V7 | M6b | **không đạt** | chống nhiễu -4.4; điểm +1.8 (cần ≥ +3) |
| F | tham khảo | không áp |  |
| R | M6c bản 1 | **không đạt** | chống nhiễu so với L -7.4 (cần ≥ −3); từ chối nhầm, nhóm chống nhiễu 7.4% (cần ≤ 5%) |
| R2 | M6c bản 2 | **không đạt** | từ chối nhầm, nhóm chống nhiễu 10.3% (cần ≤ 5%); từ chối nhầm, nhóm tích hợp 9.1% (cần ≤ 5%); tích hợp so với L (chép ≥ 80% = 0 điểm) -3.1 (cần ≥ −3) |

**0/9 hướng đạt tiêu chí.** Vì vậy v2 dùng prompt gốc và model gốc.

## 4. Bảng C: dev có báo đúng chiều của test không

Test chấm bằng chatbot, dev bằng chỉ số tự động: chỉ so chiều. `*` = CI 95% không chứa 0. Cột "test, tự động" chấm cùng câu trả lời test bằng chỉ số của dev (`m6a_metric_agreement.csv`, không có CI): cột này cũng ngược chiều với dev thì khác biệt đến từ bộ câu chứ không phải từ thang chấm; ô trống = hai run khác bộ câu nên không trừ được.

| Cặp | Phạm vi | test (chatbot) | test, tự động | dev | chiều |
|---|---|---:|---:|---:|---:|
| v2 − v1, retrieved | Tất cả | +0.5 | +2.3 | -2.4 | **ngược** |
| v2 − v1, retrieved | chống nhiễu | +1.5 | +5.9 | -2.9 | **ngược** |
| v2 − v1, retrieved | từ chối khi thiếu thông tin | +2.9 | +0.0 | -17.6 | **ngược** |
| v2 − v1, retrieved | tích hợp nhiều tài liệu | -1.8 | -0.3 | +6.0 * | **ngược** |
| v2 − v1, given | Tất cả | +0.5 | +1.5 | -0.6 | **ngược** |
| v2 − v1, given | chống nhiễu | +8.8 | +11.8 | +8.8 | cùng |
| v2 − v1, given | từ chối khi thiếu thông tin | -9.1 | -9.1 | -12.1 * | cùng |
| v2 − v1, given | tích hợp nhiều tài liệu | +1.5 | +1.5 | +1.2 | cùng |
| F − L, retrieved | Tất cả | -10.1 * | -10.8 | -8.0 * | cùng |
| F − L, retrieved | chống nhiễu | +0.0 | -2.9 | -2.9 | bằng 0 |
| F − L, retrieved | từ chối khi thiếu thông tin | -52.9 * | -47.1 | -29.4 * | cùng |
| F − L, retrieved | tích hợp nhiều tài liệu | +1.6 | -0.3 | -2.3 | **ngược** |
| F − L, given | Tất cả | -5.5 | -9.0 | -19.6 * | cùng |
| F − L, given | chống nhiễu | +8.8 | +0.0 | -5.9 | **ngược** |
| F − L, given | từ chối khi thiếu thông tin | -33.3 * | -33.3 | -48.5 * | cùng |
| F − L, given | tích hợp nhiều tài liệu | +7.5 * | +6.0 | -4.7 | **ngược** |

16 ô: 7 cùng chiều, 8 ngược chiều, 1 ô có một bên bằng 0.
- CI không chứa 0 ở **cả hai** bộ: 3 ô, 3 cùng chiều.
- CI không chứa 0 ở ít nhất một bộ: 7 ô, 5 cùng chiều.

Hai cặp thêm, không tính vào số trên. L − D không được khai báo trước ở M6; đưa vào vì đã biết là hai bộ câu lệch nhau (mục 11.1).

| Cặp | Phạm vi | test (chatbot) | test, tự động | dev | chiều |
|---|---|---:|---:|---:|---:|
| có − không tài liệu | Tất cả | +39.5 * |  | +41.2 * | cùng |
| có − không tài liệu | chống nhiễu | +61.8 * | +70.6 | +50.0 * | cùng |
| có − không tài liệu | tích hợp nhiều tài liệu | +16.6 * | +20.5 | +32.1 * | cùng |
| L − D, retrieved | Tất cả | +6.5 * | +1.4 | -1.6 | **ngược** |
| L − D, retrieved | chống nhiễu | +0.0 | -8.8 | +2.9 | bằng 0 |
| L − D, retrieved | từ chối khi thiếu thông tin | +35.3 * | +29.4 | -11.8 | **ngược** |
| L − D, retrieved | tích hợp nhiều tài liệu | -1.6 | -2.4 | -1.0 | cùng |
| L − D, given | Tất cả | -3.5 | -2.4 | +0.9 | **ngược** |
| L − D, given | chống nhiễu | -2.9 | +0.0 | +2.9 | **ngược** |
| L − D, given | từ chối khi thiếu thông tin | -3.0 | -3.0 | +3.0 | **ngược** |
| L − D, given | tích hợp nhiều tài liệu | -4.6 * | -4.1 | -3.3 | cùng |

## 5. Từ chối đúng và từ chối nhầm trên test

Lượt 1. Trên dev, D và L (chỉ Writer) không từ chối nhầm câu nào (bảng B). Trên test, v2 từ chối nhầm trung bình hai chế độ 2.9% ở chống nhiễu và 12.1% ở tích hợp, tức model gốc cũng không giữ được mức "≤ 5% mỗi nhóm" đã áp cho R, R2 trên dev. Bảng này chỉ để ghi hạn chế, không dùng để đổi lựa chọn.

| Run | Cấu hình | từ chối đúng | nhầm: chống nhiễu | nhầm: tích hợp | % nhầm: chống nhiễu | % nhầm: tích hợp |
|---|---|---:|---:|---:|---:|---:|
| `full` | v1 | 3/17 | 0/34 | 5/33 | 0.0 | 15.2 |
| `rag1` | v2 | 3/17 | 0/34 | 5/33 | 0.0 | 15.2 |
| `base` | L, hệ thống đầy đủ | 8/17 | 3/34 | 5/33 | 8.8 | 15.2 |
| `full-given` | v1 | 22/33 | 2/34 | 3/33 | 5.9 | 9.1 |
| `rag1-given` | v2 | 19/33 | 2/34 | 3/33 | 5.9 | 9.1 |
| `base-given` | L, hệ thống đầy đủ | 21/33 | 4/34 | 5/33 | 11.8 | 15.2 |
| `gate-given` | v1 + cổng | 28/33 | 11/34 | 24/33 | 32.4 | 72.7 |

## 6. Critic–Editor trên dev

"Critic chấp nhận" = trong số câu chưa đạt điểm tối đa, số câu dừng vì Critic không tìm thấy lỗi. Hai cột cuối so bản cuối với bản nháp Writer của cùng câu. `v7` là v2 + Critic–Editor (Editor 768 token).

| Run | Nhóm | n | chưa đạt tối đa | Critic chấp nhận | tốt hơn nháp | kém hơn nháp |
|---|---|---:|---:|---:|---:|---:|
| `full` | chống nhiễu | 34 | 10 | 8 | 0 | 1 |
| `full` | từ chối khi thiếu thông tin | 17 | 10 | 9 | 2 | 0 |
| `full` | tích hợp nhiều tài liệu | 33 | 32 | 28 | 0 | 3 |
| `full-given` | chống nhiễu | 34 | 9 | 6 | 0 | 3 |
| `full-given` | từ chối khi thiếu thông tin | 33 | 9 | 7 | 4 | 0 |
| `full-given` | tích hợp nhiều tài liệu | 33 | 30 | 27 | 1 | 2 |
| `v7` | chống nhiễu | 34 | 10 | 10 | 0 | 0 |
| `v7` | từ chối khi thiếu thông tin | 17 | 11 | 9 | 2 | 0 |
| `v7` | tích hợp nhiều tài liệu | 33 | 32 | 28 | 2 | 2 |
| `v7-given` | chống nhiễu | 34 | 9 | 6 | 0 | 3 |
| `v7-given` | từ chối khi thiếu thông tin | 33 | 7 | 6 | 6 | 0 |
| `v7-given` | tích hợp nhiều tài liệu | 33 | 30 | 26 | 1 | 3 |
