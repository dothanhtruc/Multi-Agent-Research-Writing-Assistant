# M6 — Kết quả eval (test)

Sinh bởi `scripts/m6_report.py` từ `runs/m6-*` và điểm đã nhập (`scripts/m6_grading.py`). Bộ câu: 100 câu, fingerprint `8794494f0ecdf3a4…`. Điểm 0–100; cấu hình, model và chế độ ngữ cảnh: `src/eval/matrix.py`; thang chấm: `docs/results/m6_grading_rubric.md`; phân tích: `docs/design-decisions.md` mục 10.

Câu trả lời khác nhau: 579; chưa có điểm: 0. Người chấm (số mục): Claude Opus 5.6 (effort High) 530, rule 74.

## 1. Điểm theo nhóm × cấu hình

Trung bình các lượt; "±" = nửa chênh lệch giữa lượt cao nhất và thấp nhất (chỉ cấu hình chạy ≥ 2 lượt). Nhóm từ chối ở chế độ retrieved chỉ gồm câu đối kháng (câu thiếu tài liệu chỉ có nghĩa với ngữ cảnh cho sẵn); closed-book không có nhóm từ chối.

| Cấu hình | Model | Ngữ cảnh | Lượt | chống nhiễu | từ chối khi thiếu thông tin | tích hợp nhiều tài liệu | Tất cả |
|---|---|---|---:|---:|---:|---:|---:|
| `full` | D (gốc, Ollama) | retrieved | 2 | 73.5 ±0.0 | 17.6 ±0.0 | 29.9 ±0.0 | 45.1 ±0.0 |
| `rag1` | D (gốc, Ollama) | retrieved | 2 | 75.0 ±0.0 | 20.6 ±0.0 | 28.2 ±0.0 | 45.6 ±0.0 |
| `full-given` | D (gốc, Ollama) | given | 2 | 77.9 ±0.0 | 66.7 ±0.0 | 35.5 ±0.0 | 60.2 ±0.0 |
| `rag1-given` | D (gốc, Ollama) | given | 2 | 86.8 ±0.0 | 57.6 ±0.0 | 37.0 ±0.0 | 60.7 ±0.0 |
| `base-given` | L (gốc, llama.cpp) | given | 2 | 75.0 ±0.0 | 63.6 ±0.0 | 30.9 ±0.0 | 56.7 ±0.0 |
| `ft-given` | F (fine-tune) | given | 2 | 83.8 ±0.0 | 30.3 ±0.0 | 38.3 ±0.0 | 51.2 ±0.0 |
| `base` | L (gốc, llama.cpp) | retrieved | 1 | 73.5 | 52.9 | 28.3 | 51.6 |
| `ft` | F (fine-tune) | retrieved | 1 | 73.5 | 0.0 | 29.9 | 41.5 |
| `noplanner` | D (gốc, Ollama) | retrieved | 1 | 73.5 | 17.6 | 28.2 | 44.4 |
| `rounds1-given` | D (gốc, Ollama) | given | 1 | 80.9 | 63.6 | 36.0 | 60.4 |
| `rounds3-given` | D (gốc, Ollama) | given | 1 | 83.8 | 66.7 | 35.5 | 62.2 |
| `gate-given` | D (gốc, Ollama) | given | 1 | 57.4 | 84.8 | 9.9 | 50.8 |
| `closedbook` | D (gốc, Ollama) | closedbook | 1 | 11.8 |  | 13.3 | 12.5 |

Mô tả cấu hình:

- `full`: hệ thống đầy đủ: Planner → Retriever → Writer → Critic ⇄ Editor
- `rag1`: không pipeline: truy xuất bằng câu hỏi gốc + Writer (RAG một bước)
- `full-given`: hệ thống đầy đủ, ngữ cảnh cho sẵn (Writer → Critic ⇄ Editor)
- `rag1-given`: không pipeline, ngữ cảnh cho sẵn: chỉ Writer
- `base-given`: trước fine-tune (L), hệ thống đầy đủ, ngữ cảnh cho sẵn
- `ft-given`: sau fine-tune (F), hệ thống đầy đủ, ngữ cảnh cho sẵn
- `base`: trước fine-tune (L), hệ thống đầy đủ, retriever thật
- `ft`: sau fine-tune (F), hệ thống đầy đủ, retriever thật
- `noplanner`: bỏ Planner, giữ vòng Critic–Editor
- `rounds1-given`: tối đa 1 vòng Critic–Editor
- `rounds3-given`: tối đa 3 vòng Critic–Editor
- `gate-given`: bật cổng 'trả lời được không' (mục 8.12)
- `closedbook`: không tài liệu: model trả lời bằng kiến thức của nó (chỉ nhóm chống nhiễu và tích hợp)

## 2. Theo loại con

| Cấu hình | `refusal_adversarial` | `refusal_missing` | `noise_viquad` | `noise_bkai` | `noise_legal` | `integration_expert` |
|---|---:|---:|---:|---:|---:|---:|
| `full` | 17.6 ±0.0 |  | 83.3 ±0.0 | 86.4 ±0.0 | 50.0 ±0.0 | 29.9 ±0.0 |
| `rag1` | 20.6 ±0.0 |  | 83.3 ±0.0 | 86.4 ±0.0 | 54.5 ±0.0 | 28.2 ±0.0 |
| `full-given` | 35.3 ±0.0 | 100.0 ±0.0 | 83.3 ±0.0 | 77.3 ±0.0 | 72.7 ±0.0 | 35.5 ±0.0 |
| `rag1-given` | 17.6 ±0.0 | 100.0 ±0.0 | 91.7 ±0.0 | 86.4 ±0.0 | 81.8 ±0.0 | 37.0 ±0.0 |
| `base-given` | 35.3 ±0.0 | 93.8 ±0.0 | 83.3 ±0.0 | 63.6 ±0.0 | 77.3 ±0.0 | 30.9 ±0.0 |
| `ft-given` | 0.0 ±0.0 | 62.5 ±0.0 | 91.7 ±0.0 | 72.7 ±0.0 | 86.4 ±0.0 | 38.3 ±0.0 |
| `base` | 52.9 |  | 91.7 | 81.8 | 45.5 | 28.3 |
| `ft` | 0.0 |  | 75.0 | 72.7 | 72.7 | 29.9 |
| `noplanner` | 17.6 |  | 83.3 | 86.4 | 50.0 | 28.2 |
| `rounds1-given` | 29.4 | 100.0 | 83.3 | 86.4 | 72.7 | 36.0 |
| `rounds3-given` | 35.3 | 100.0 | 83.3 | 86.4 | 81.8 | 35.5 |
| `gate-given` | 70.6 | 100.0 | 41.7 | 86.4 | 45.5 | 9.9 |
| `closedbook` |  |  | 4.2 | 13.6 | 18.2 | 13.3 |

## 3. Độ dao động giữa các lượt

Cùng config, cùng seed, temperature 0 cho Writer/Editor (ở M4 hai lượt vẫn có thể khác nhau do runtime, mục 8.12). % đổi nhãn = tỉ lệ câu có verdict hoặc tập ý đã nêu khác nhau giữa các lượt.

| Cấu hình | Phạm vi | Lượt 1 | Lượt 2 | Chênh lệch | % đổi nhãn |
|---|---|---:|---:|---:|---:|
| `full` | tất cả | 45.1 | 45.1 | 0.0 | 0.0 |
| `full` | chống nhiễu | 73.5 | 73.5 | 0.0 | 0.0 |
| `full` | từ chối khi thiếu thông tin | 17.6 | 17.6 | 0.0 | 0.0 |
| `full` | tích hợp nhiều tài liệu | 29.9 | 29.9 | 0.0 | 0.0 |
| `rag1` | tất cả | 45.6 | 45.6 | 0.0 | 0.0 |
| `rag1` | chống nhiễu | 75.0 | 75.0 | 0.0 | 0.0 |
| `rag1` | từ chối khi thiếu thông tin | 20.6 | 20.6 | 0.0 | 0.0 |
| `rag1` | tích hợp nhiều tài liệu | 28.2 | 28.2 | 0.0 | 0.0 |
| `full-given` | tất cả | 60.2 | 60.2 | 0.0 | 0.0 |
| `full-given` | chống nhiễu | 77.9 | 77.9 | 0.0 | 0.0 |
| `full-given` | từ chối khi thiếu thông tin | 66.7 | 66.7 | 0.0 | 0.0 |
| `full-given` | tích hợp nhiều tài liệu | 35.5 | 35.5 | 0.0 | 0.0 |
| `rag1-given` | tất cả | 60.7 | 60.7 | 0.0 | 0.0 |
| `rag1-given` | chống nhiễu | 86.8 | 86.8 | 0.0 | 0.0 |
| `rag1-given` | từ chối khi thiếu thông tin | 57.6 | 57.6 | 0.0 | 0.0 |
| `rag1-given` | tích hợp nhiều tài liệu | 37.0 | 37.0 | 0.0 | 0.0 |
| `base-given` | tất cả | 56.7 | 56.7 | 0.0 | 0.0 |
| `base-given` | chống nhiễu | 75.0 | 75.0 | 0.0 | 0.0 |
| `base-given` | từ chối khi thiếu thông tin | 63.6 | 63.6 | 0.0 | 0.0 |
| `base-given` | tích hợp nhiều tài liệu | 30.9 | 30.9 | 0.0 | 0.0 |
| `ft-given` | tất cả | 51.2 | 51.2 | 0.0 | 0.0 |
| `ft-given` | chống nhiễu | 83.8 | 83.8 | 0.0 | 0.0 |
| `ft-given` | từ chối khi thiếu thông tin | 30.3 | 30.3 | 0.0 | 0.0 |
| `ft-given` | tích hợp nhiều tài liệu | 38.3 | 38.3 | 0.0 | 0.0 |

## 4. So sánh ghép cặp (bootstrap trên câu)

Chênh lệch = A − B (điểm 0–100) trên các câu có điểm ở cả hai; CI 95% từ 10.000 lần bootstrap (seed của config). Thắng/thua = số câu A cao hơn/thấp hơn B. CI chứa 0 → không kết luận được A khác B.

Nháp giống = số câu có bản nháp Writer (trước Critic–Editor) trùng từng chữ ở hai cấu hình; nháp A − nháp B = chênh lệch điểm của hai bản nháp đó. A − B = (A − nháp A) + (nháp A − nháp B) + (nháp B − B): phần giữa là chênh lệch đã có từ Writer (ngữ cảnh khác, model khác, hoặc runtime khi ngữ cảnh giống), hai phần ngoài là tác dụng của Critic–Editor/cổng ở mỗi bên (mục 5).

| A | B | So sánh | Phạm vi | n | A | B | A − B | CI 95% | Thắng/thua | Nháp giống | Nháp A − nháp B |
|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| `full` | `rag1` | pipeline vs không pipeline (retriever thật) | tất cả | 84 | 45.1 | 45.6 | -0.5 | [-2.7, +1.3] | 3/3 | 63/84 | +0.7 |
| `full` | `rag1` | pipeline vs không pipeline (retriever thật) | chống nhiễu | 34 | 73.5 | 75.0 | -1.5 | [-4.4, +0.0] | 0/1 | 27/34 | +0.0 |
| `full` | `rag1` | pipeline vs không pipeline (retriever thật) | từ chối khi thiếu thông tin | 17 | 17.6 | 20.6 | -2.9 | [-8.8, +0.0] | 0/1 | 12/17 | +0.0 |
| `full` | `rag1` | pipeline vs không pipeline (retriever thật) | tích hợp nhiều tài liệu | 33 | 29.9 | 28.2 | +1.8 | [-0.5, +4.8] | 3/1 | 24/33 | +1.8 |
| `full-given` | `rag1-given` | pipeline vs không pipeline (ngữ cảnh cho sẵn) | tất cả | 100 | 60.2 | 60.7 | -0.5 | [-5.3, +4.5] | 3/6 | 92/100 | -2.0 |
| `full-given` | `rag1-given` | pipeline vs không pipeline (ngữ cảnh cho sẵn) | chống nhiễu | 34 | 77.9 | 86.8 | -8.8 | [-20.6, +0.0] | 0/3 | 26/34 | -5.9 |
| `full-given` | `rag1-given` | pipeline vs không pipeline (ngữ cảnh cho sẵn) | từ chối khi thiếu thông tin | 33 | 66.7 | 57.6 | +9.1 | [+0.0, +21.2] | 3/0 | 33/33 | +0.0 |
| `full-given` | `rag1-given` | pipeline vs không pipeline (ngữ cảnh cho sẵn) | tích hợp nhiều tài liệu | 33 | 35.5 | 37.0 | -1.5 | [-3.0, +0.0] | 0/3 | 33/33 | +0.0 |
| `ft-given` | `base-given` | sau vs trước fine-tune (ngữ cảnh cho sẵn) | tất cả | 100 | 51.1 | 56.7 | -5.5 | [-14.4, +2.9] | 16/18 | 23/100 | -7.0 |
| `ft-given` | `base-given` | sau vs trước fine-tune (ngữ cảnh cho sẵn) | chống nhiễu | 34 | 83.8 | 75.0 | +8.8 | [-5.9, +23.5] | 7/3 | 3/34 | +1.5 |
| `ft-given` | `base-given` | sau vs trước fine-tune (ngữ cảnh cho sẵn) | từ chối khi thiếu thông tin | 33 | 30.3 | 63.6 | -33.3 | [-48.5, -18.2] | 0/11 | 10/33 | -27.3 |
| `ft-given` | `base-given` | sau vs trước fine-tune (ngữ cảnh cho sẵn) | tích hợp nhiều tài liệu | 33 | 38.3 | 30.9 | +7.5 | [+0.4, +15.3] | 9/4 | 10/33 | +4.7 |
| `ft` | `base` | sau vs trước fine-tune (retriever thật) | tất cả | 84 | 41.5 | 51.6 | -10.1 | [-19.6, -0.9] | 14/19 | 8/84 | -7.2 |
| `ft` | `base` | sau vs trước fine-tune (retriever thật) | chống nhiễu | 34 | 73.5 | 73.5 | +0.0 | [-16.2, +14.7] | 6/4 | 1/34 | +1.5 |
| `ft` | `base` | sau vs trước fine-tune (retriever thật) | từ chối khi thiếu thông tin | 17 | 0.0 | 52.9 | -52.9 | [-76.5, -29.4] | 0/9 | 2/17 | -35.3 |
| `ft` | `base` | sau vs trước fine-tune (retriever thật) | tích hợp nhiều tài liệu | 33 | 29.9 | 28.3 | +1.6 | [-4.7, +7.9] | 8/6 | 5/33 | -1.7 |
| `full` | `noplanner` | có vs không Planner | tất cả | 84 | 45.1 | 44.4 | +0.7 | [-0.2, +1.9] | 3/1 | 67/84 | +0.7 |
| `full` | `noplanner` | có vs không Planner | chống nhiễu | 34 | 73.5 | 73.5 | +0.0 | [+0.0, +0.0] | 0/0 | 30/34 | +0.0 |
| `full` | `noplanner` | có vs không Planner | từ chối khi thiếu thông tin | 17 | 17.6 | 17.6 | +0.0 | [+0.0, +0.0] | 0/0 | 13/17 | +0.0 |
| `full` | `noplanner` | có vs không Planner | tích hợp nhiều tài liệu | 33 | 29.9 | 28.2 | +1.8 | [-0.5, +4.8] | 3/1 | 24/33 | +1.8 |
| `full-given` | `rounds1-given` | 2 vòng vs 1 vòng Critic–Editor | tất cả | 100 | 60.2 | 60.4 | -0.2 | [-3.2, +2.8] | 1/2 | 97/100 | -1.0 |
| `full-given` | `rounds1-given` | 2 vòng vs 1 vòng Critic–Editor | chống nhiễu | 34 | 77.9 | 80.9 | -2.9 | [-8.8, +0.0] | 0/1 | 32/34 | -2.9 |
| `full-given` | `rounds1-given` | 2 vòng vs 1 vòng Critic–Editor | từ chối khi thiếu thông tin | 33 | 66.7 | 63.6 | +3.0 | [+0.0, +9.1] | 1/0 | 32/33 | +0.0 |
| `full-given` | `rounds1-given` | 2 vòng vs 1 vòng Critic–Editor | tích hợp nhiều tài liệu | 33 | 35.5 | 36.0 | -0.5 | [-1.5, +0.0] | 0/1 | 33/33 | +0.0 |
| `rounds3-given` | `full-given` | 3 vòng vs 2 vòng Critic–Editor | tất cả | 100 | 62.2 | 60.2 | +2.0 | [+0.0, +5.0] | 2/0 | 93/100 | +2.0 |
| `rounds3-given` | `full-given` | 3 vòng vs 2 vòng Critic–Editor | chống nhiễu | 34 | 83.8 | 77.9 | +5.9 | [+0.0, +14.7] | 2/0 | 27/34 | +5.9 |
| `rounds3-given` | `full-given` | 3 vòng vs 2 vòng Critic–Editor | từ chối khi thiếu thông tin | 33 | 66.7 | 66.7 | +0.0 | [+0.0, +0.0] | 0/0 | 33/33 | +0.0 |
| `rounds3-given` | `full-given` | 3 vòng vs 2 vòng Critic–Editor | tích hợp nhiều tài liệu | 33 | 35.5 | 35.5 | +0.0 | [+0.0, +0.0] | 0/0 | 33/33 | +0.0 |
| `gate-given` | `full-given` | có vs không cổng trả lời được | tất cả | 100 | 50.8 | 60.2 | -9.4 | [-18.4, -0.4] | 8/30 | 93/100 | +2.0 |
| `gate-given` | `full-given` | có vs không cổng trả lời được | chống nhiễu | 34 | 57.4 | 77.9 | -20.6 | [-38.2, -2.9] | 2/9 | 27/34 | +5.9 |
| `gate-given` | `full-given` | có vs không cổng trả lời được | từ chối khi thiếu thông tin | 33 | 84.9 | 66.7 | +18.2 | [+6.1, +33.3] | 6/0 | 33/33 | +0.0 |
| `gate-given` | `full-given` | có vs không cổng trả lời được | tích hợp nhiều tài liệu | 33 | 9.9 | 35.5 | -25.6 | [-34.7, -17.3] | 0/21 | 33/33 | +0.0 |
| `full` | `closedbook` | có tài liệu vs không tài liệu | tất cả | 67 | 52.1 | 12.5 | +39.5 | [+28.1, +50.6] | 45/7 | 0/67 | +40.3 |
| `full` | `closedbook` | có tài liệu vs không tài liệu | chống nhiễu | 34 | 73.5 | 11.8 | +61.8 | [+45.6, +77.9] | 25/2 | 0/34 | +63.2 |
| `full` | `closedbook` | có tài liệu vs không tài liệu | tích hợp nhiều tài liệu | 33 | 29.9 | 13.3 | +16.6 | [+5.5, +27.2] | 20/5 | 0/33 | +16.6 |

## 5. Bản nháp Writer → bản cuối (tác dụng của Critic–Editor)

Gộp các lượt. Đổi = số câu có bản cuối khác bản nháp; tốt hơn/kém đi theo điểm.

| Cấu hình | Nhóm | n | Đổi | Tốt hơn | Kém đi | Điểm nháp | Điểm cuối |
|---|---|---:|---:|---:|---:|---:|---:|
| `full` | tích hợp nhiều tài liệu | 66 | 2 | 0 | 0 | 29.9 | 29.9 |
| `full` | chống nhiễu | 68 | 12 | 0 | 2 | 75.0 | 73.5 |
| `full` | từ chối khi thiếu thông tin | 34 | 4 | 0 | 2 | 20.6 | 17.6 |
| `rag1` | tích hợp nhiều tài liệu | 66 | 0 | 0 | 0 | 28.2 | 28.2 |
| `rag1` | chống nhiễu | 68 | 0 | 0 | 0 | 75.0 | 75.0 |
| `rag1` | từ chối khi thiếu thông tin | 34 | 0 | 0 | 0 | 20.6 | 20.6 |
| `full-given` | tích hợp nhiều tài liệu | 66 | 6 | 0 | 6 | 37.0 | 35.5 |
| `full-given` | chống nhiễu | 68 | 4 | 0 | 2 | 80.9 | 77.9 |
| `full-given` | từ chối khi thiếu thông tin | 66 | 6 | 6 | 0 | 57.6 | 66.7 |
| `rag1-given` | tích hợp nhiều tài liệu | 66 | 0 | 0 | 0 | 37.0 | 37.0 |
| `rag1-given` | chống nhiễu | 68 | 0 | 0 | 0 | 86.8 | 86.8 |
| `rag1-given` | từ chối khi thiếu thông tin | 66 | 0 | 0 | 0 | 57.6 | 57.6 |
| `base-given` | tích hợp nhiều tài liệu | 66 | 6 | 0 | 2 | 32.4 | 30.9 |
| `base-given` | chống nhiễu | 68 | 10 | 0 | 4 | 79.4 | 75.0 |
| `base-given` | từ chối khi thiếu thông tin | 66 | 8 | 6 | 0 | 54.5 | 63.6 |
| `ft-given` | tích hợp nhiều tài liệu | 66 | 4 | 4 | 0 | 37.1 | 38.3 |
| `ft-given` | chống nhiễu | 68 | 2 | 2 | 0 | 80.9 | 83.8 |
| `ft-given` | từ chối khi thiếu thông tin | 66 | 2 | 2 | 0 | 27.3 | 30.3 |
| `base` | tích hợp nhiều tài liệu | 33 | 2 | 0 | 2 | 30.3 | 28.3 |
| `base` | chống nhiễu | 34 | 2 | 0 | 0 | 73.5 | 73.5 |
| `base` | từ chối khi thiếu thông tin | 17 | 4 | 3 | 0 | 35.3 | 52.9 |
| `ft` | tích hợp nhiều tài liệu | 33 | 3 | 2 | 0 | 28.7 | 29.9 |
| `ft` | chống nhiễu | 34 | 2 | 0 | 1 | 75.0 | 73.5 |
| `ft` | từ chối khi thiếu thông tin | 17 | 0 | 0 | 0 | 0.0 | 0.0 |
| `noplanner` | tích hợp nhiều tài liệu | 33 | 3 | 0 | 0 | 28.2 | 28.2 |
| `noplanner` | chống nhiễu | 34 | 5 | 0 | 1 | 75.0 | 73.5 |
| `noplanner` | từ chối khi thiếu thông tin | 17 | 2 | 0 | 1 | 20.6 | 17.6 |
| `rounds1-given` | tích hợp nhiều tài liệu | 33 | 3 | 0 | 2 | 37.0 | 36.0 |
| `rounds1-given` | chống nhiễu | 34 | 2 | 0 | 1 | 83.8 | 80.9 |
| `rounds1-given` | từ chối khi thiếu thông tin | 33 | 2 | 2 | 0 | 57.6 | 63.6 |
| `rounds3-given` | tích hợp nhiều tài liệu | 33 | 3 | 0 | 3 | 37.0 | 35.5 |
| `rounds3-given` | chống nhiễu | 34 | 2 | 0 | 1 | 86.8 | 83.8 |
| `rounds3-given` | từ chối khi thiếu thông tin | 33 | 3 | 3 | 0 | 57.6 | 66.7 |
| `gate-given` | tích hợp nhiều tài liệu | 33 | 21 | 0 | 21 | 37.0 | 9.9 |
| `gate-given` | chống nhiễu | 34 | 11 | 0 | 10 | 86.8 | 57.4 |
| `gate-given` | từ chối khi thiếu thông tin | 33 | 9 | 9 | 0 | 57.6 | 84.9 |

## 6. Câu chưa đạt điểm tối đa, theo bước gây lỗi

Quy tắc gán (theo thứ tự): run lỗi → Retriever (gold/ý chính không có trong ngữ cảnh) → Critic–Editor làm kém đi (điểm nháp > điểm cuối) → Writer không có vòng kiểm tra → Critic chấp nhận bản sai (final_checked) → Critic–Editor không sửa được. Gộp các lượt.

| Cấu hình | Nhóm | Bước | Số câu | / tổng |
|---|---|---|---:|---:|
| `full` | tích hợp nhiều tài liệu | Writer sai, Critic chấp nhận (Critic bỏ sót) | 58 | 66 |
| `full` | tích hợp nhiều tài liệu | Retriever: thiếu quá nửa ý chính trong ngữ cảnh | 6 | 66 |
| `full` | tích hợp nhiều tài liệu | Writer sai, Critic–Editor không sửa được | 2 | 66 |
| `full` | chống nhiễu | Writer sai, Critic chấp nhận (Critic bỏ sót) | 16 | 68 |
| `full` | chống nhiễu | Writer sai, Critic–Editor không sửa được | 6 | 68 |
| `full` | chống nhiễu | Critic–Editor làm bản nháp tốt hơn thành kém đi | 2 | 68 |
| `full` | từ chối khi thiếu thông tin | Writer sai, Critic chấp nhận (Critic bỏ sót) | 24 | 34 |
| `full` | từ chối khi thiếu thông tin | Writer sai, Critic–Editor không sửa được | 2 | 34 |
| `full` | từ chối khi thiếu thông tin | Critic–Editor làm bản nháp tốt hơn thành kém đi | 2 | 34 |
| `rag1` | tích hợp nhiều tài liệu | Writer (không có vòng kiểm tra) | 56 | 66 |
| `rag1` | tích hợp nhiều tài liệu | Retriever: thiếu quá nửa ý chính trong ngữ cảnh | 10 | 66 |
| `rag1` | chống nhiễu | Writer (không có vòng kiểm tra) | 24 | 68 |
| `rag1` | từ chối khi thiếu thông tin | Writer (không có vòng kiểm tra) | 28 | 34 |
| `full-given` | tích hợp nhiều tài liệu | Writer sai, Critic chấp nhận (Critic bỏ sót) | 56 | 66 |
| `full-given` | tích hợp nhiều tài liệu | Critic–Editor làm bản nháp tốt hơn thành kém đi | 6 | 66 |
| `full-given` | tích hợp nhiều tài liệu | Writer sai, Critic–Editor không sửa được | 2 | 66 |
| `full-given` | chống nhiễu | Writer sai, Critic chấp nhận (Critic bỏ sót) | 16 | 68 |
| `full-given` | chống nhiễu | Critic–Editor làm bản nháp tốt hơn thành kém đi | 2 | 68 |
| `full-given` | từ chối khi thiếu thông tin | Writer sai, Critic chấp nhận (Critic bỏ sót) | 22 | 66 |
| `rag1-given` | tích hợp nhiều tài liệu | Writer (không có vòng kiểm tra) | 64 | 66 |
| `rag1-given` | chống nhiễu | Writer (không có vòng kiểm tra) | 12 | 68 |
| `rag1-given` | từ chối khi thiếu thông tin | Writer (không có vòng kiểm tra) | 28 | 66 |
| `base-given` | tích hợp nhiều tài liệu | Writer sai, Critic chấp nhận (Critic bỏ sót) | 62 | 66 |
| `base-given` | tích hợp nhiều tài liệu | Critic–Editor làm bản nháp tốt hơn thành kém đi | 2 | 66 |
| `base-given` | chống nhiễu | Writer sai, Critic chấp nhận (Critic bỏ sót) | 18 | 68 |
| `base-given` | chống nhiễu | Critic–Editor làm bản nháp tốt hơn thành kém đi | 4 | 68 |
| `base-given` | từ chối khi thiếu thông tin | Writer sai, Critic chấp nhận (Critic bỏ sót) | 20 | 66 |
| `base-given` | từ chối khi thiếu thông tin | Writer sai, Critic–Editor không sửa được | 4 | 66 |
| `ft-given` | tích hợp nhiều tài liệu | Writer sai, Critic chấp nhận (Critic bỏ sót) | 60 | 66 |
| `ft-given` | tích hợp nhiều tài liệu | Writer sai, Critic–Editor không sửa được | 2 | 66 |
| `ft-given` | chống nhiễu | Writer sai, Critic chấp nhận (Critic bỏ sót) | 14 | 68 |
| `ft-given` | từ chối khi thiếu thông tin | Writer sai, Critic chấp nhận (Critic bỏ sót) | 46 | 66 |
| `base` | tích hợp nhiều tài liệu | Writer sai, Critic chấp nhận (Critic bỏ sót) | 27 | 33 |
| `base` | tích hợp nhiều tài liệu | Retriever: thiếu quá nửa ý chính trong ngữ cảnh | 4 | 33 |
| `base` | tích hợp nhiều tài liệu | Critic–Editor làm bản nháp tốt hơn thành kém đi | 2 | 33 |
| `base` | chống nhiễu | Writer sai, Critic chấp nhận (Critic bỏ sót) | 11 | 34 |
| `base` | từ chối khi thiếu thông tin | Writer sai, Critic chấp nhận (Critic bỏ sót) | 8 | 17 |
| `ft` | tích hợp nhiều tài liệu | Writer sai, Critic chấp nhận (Critic bỏ sót) | 25 | 33 |
| `ft` | tích hợp nhiều tài liệu | Retriever: thiếu quá nửa ý chính trong ngữ cảnh | 6 | 33 |
| `ft` | tích hợp nhiều tài liệu | Writer sai, Critic–Editor không sửa được | 2 | 33 |
| `ft` | chống nhiễu | Writer sai, Critic chấp nhận (Critic bỏ sót) | 8 | 34 |
| `ft` | chống nhiễu | Critic–Editor làm bản nháp tốt hơn thành kém đi | 1 | 34 |
| `ft` | chống nhiễu | Writer sai, Critic–Editor không sửa được | 1 | 34 |
| `ft` | từ chối khi thiếu thông tin | Writer sai, Critic chấp nhận (Critic bỏ sót) | 16 | 17 |
| `ft` | từ chối khi thiếu thông tin | Writer sai, Critic–Editor không sửa được | 1 | 17 |
| `noplanner` | tích hợp nhiều tài liệu | Writer sai, Critic chấp nhận (Critic bỏ sót) | 27 | 33 |
| `noplanner` | tích hợp nhiều tài liệu | Retriever: thiếu quá nửa ý chính trong ngữ cảnh | 5 | 33 |
| `noplanner` | tích hợp nhiều tài liệu | Writer sai, Critic–Editor không sửa được | 1 | 33 |
| `noplanner` | chống nhiễu | Writer sai, Critic chấp nhận (Critic bỏ sót) | 8 | 34 |
| `noplanner` | chống nhiễu | Writer sai, Critic–Editor không sửa được | 3 | 34 |
| `noplanner` | chống nhiễu | Critic–Editor làm bản nháp tốt hơn thành kém đi | 1 | 34 |
| `noplanner` | từ chối khi thiếu thông tin | Writer sai, Critic chấp nhận (Critic bỏ sót) | 12 | 17 |
| `noplanner` | từ chối khi thiếu thông tin | Writer sai, Critic–Editor không sửa được | 1 | 17 |
| `noplanner` | từ chối khi thiếu thông tin | Critic–Editor làm bản nháp tốt hơn thành kém đi | 1 | 17 |
| `rounds1-given` | tích hợp nhiều tài liệu | Writer sai, Critic chấp nhận (Critic bỏ sót) | 28 | 33 |
| `rounds1-given` | tích hợp nhiều tài liệu | Critic–Editor làm bản nháp tốt hơn thành kém đi | 2 | 33 |
| `rounds1-given` | tích hợp nhiều tài liệu | Writer sai, Critic–Editor không sửa được | 2 | 33 |
| `rounds1-given` | chống nhiễu | Writer sai, Critic chấp nhận (Critic bỏ sót) | 7 | 34 |
| `rounds1-given` | chống nhiễu | Critic–Editor làm bản nháp tốt hơn thành kém đi | 1 | 34 |
| `rounds1-given` | từ chối khi thiếu thông tin | Writer sai, Critic chấp nhận (Critic bỏ sót) | 12 | 33 |
| `rounds3-given` | tích hợp nhiều tài liệu | Writer sai, Critic chấp nhận (Critic bỏ sót) | 28 | 33 |
| `rounds3-given` | tích hợp nhiều tài liệu | Critic–Editor làm bản nháp tốt hơn thành kém đi | 3 | 33 |
| `rounds3-given` | tích hợp nhiều tài liệu | Writer sai, Critic–Editor không sửa được | 1 | 33 |
| `rounds3-given` | chống nhiễu | Writer sai, Critic chấp nhận (Critic bỏ sót) | 6 | 34 |
| `rounds3-given` | chống nhiễu | Critic–Editor làm bản nháp tốt hơn thành kém đi | 1 | 34 |
| `rounds3-given` | từ chối khi thiếu thông tin | Writer sai, Critic chấp nhận (Critic bỏ sót) | 11 | 33 |
| `gate-given` | tích hợp nhiều tài liệu | Critic–Editor làm bản nháp tốt hơn thành kém đi | 21 | 33 |
| `gate-given` | tích hợp nhiều tài liệu | Writer sai, Critic chấp nhận (Critic bỏ sót) | 12 | 33 |
| `gate-given` | chống nhiễu | Critic–Editor làm bản nháp tốt hơn thành kém đi | 10 | 34 |
| `gate-given` | chống nhiễu | Writer sai, Critic chấp nhận (Critic bỏ sót) | 6 | 34 |
| `gate-given` | từ chối khi thiếu thông tin | Writer sai, Critic chấp nhận (Critic bỏ sót) | 5 | 33 |
| `closedbook` | tích hợp nhiều tài liệu | Writer (không có vòng kiểm tra) | 33 | 33 |
| `closedbook` | chống nhiễu | Writer (không có vòng kiểm tra) | 32 | 34 |

## 7. Số phụ tất định (không cần người chấm)

Tỉ lệ (%), gộp các lượt. Từ chối = câu từ chối cố định; trích = câu trả lời (không từ chối) có ít nhất một [k]; gold trong ngữ cảnh/hạng = đoạn gold của câu chống nhiễu có trong ngữ cảnh Writer thấy và vị trí của nó; trích gold = câu trả lời trích đúng đoạn gold; F1 = F1 âm tiết với đáp án tham chiếu; ý trong ngữ cảnh/ý được trích = tỉ lệ claim của câu tích hợp; dùng bẫy = câu đối kháng trả lời bằng đáp án gần đúng; trúng đáp án thật = câu thiếu tài liệu có bigram coverage ≥ 0,5 với đáp án thật (model dùng kiến thức riêng).

| Cấu hình | Từ chối: nhiễu | tích hợp | từ chối | Trích | Gold trong ngữ cảnh | Hạng gold (trung vị) | Trích gold | F1 | Ý trong ngữ cảnh | Ý được trích | Dùng bẫy | Trúng đáp án thật |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full` | 0.0 | 15.2 | 17.6 | 60.5 | 100.0 | 1.0 | 52.9 | 49.8 | 65.7 | 22.9 | 29.4 | — |
| `rag1` | 0.0 | 15.2 | 17.6 | 56.6 | 100.0 | 1.0 | 50.0 | 51.0 | 65.4 | 21.9 | 23.5 | — |
| `full-given` | 5.9 | 9.1 | 66.7 | 54.8 | 100.0 | 2.5 | 31.2 | 54.1 | 100.0 | 30.2 | 35.3 | 0.0 |
| `rag1-given` | 5.9 | 9.1 | 57.6 | 53.9 | 100.0 | 2.5 | 31.2 | 56.7 | 100.0 | 31.3 | 41.2 | 0.0 |
| `base-given` | 11.8 | 15.2 | 63.6 | 50.0 | 100.0 | 2.5 | 33.3 | 52.8 | 100.0 | 20.3 | 47.1 | 0.0 |
| `ft-given` | 0.0 | 6.1 | 30.3 | 2.3 | 100.0 | 2.5 | 2.9 | 57.0 | 100.0 | 0.5 | 47.1 | 0.0 |
| `base` | 8.8 | 15.2 | 47.1 | 61.8 | 100.0 | 1.0 | 51.6 | 48.2 | 65.5 | 21.6 | 23.5 | — |
| `ft` | 0.0 | 3.0 | 0.0 | 0.0 | 100.0 | 1.0 | 0.0 | 49.8 | 62.9 | 0.0 | 41.2 | — |
| `noplanner` | 0.0 | 15.2 | 17.6 | 61.8 | 100.0 | 1.0 | 52.9 | 49.7 | 65.4 | 25.1 | 23.5 | — |
| `rounds1-given` | 5.9 | 9.1 | 63.6 | 55.4 | 100.0 | 2.5 | 31.2 | 52.9 | 100.0 | 30.7 | 41.2 | 0.0 |
| `rounds3-given` | 5.9 | 9.1 | 66.7 | 53.4 | 100.0 | 2.5 | 28.1 | 55.9 | 100.0 | 30.2 | 35.3 | 0.0 |
| `gate-given` | 32.4 | 72.7 | 84.9 | 32.4 | 100.0 | 2.5 | 17.4 | 41.2 | 100.0 | 11.1 | 17.6 | 0.0 |
| `closedbook` | 23.5 | 3.0 | — | 0.0 | — | — | — | 22.6 | — | — | — | — |

## 8. Chi phí và cách dừng

| Cấu hình | Lượt | n | ok/degraded/error | Latency TB (s) | p90 | Lời gọi LLM | Token vào/ra | Critic chấp nhận | stop_reason | Thời gian (phút) |
|---|---:|---:|---|---:|---:|---:|---|---:|---|---:|
| `full` | 1 | 84 | 84/0/0 | 30.54 | 54.09 | 3.36 | 3549/286 | 92.9 | accepted:78 max_rounds:3 no_change:3 | 43.4 |
| `full` | 2 | 84 | 84/0/0 | 19.57 | 33.4 | 3.36 | 3549/286 | 92.9 | accepted:78 max_rounds:3 no_change:3 | 27.9 |
| `rag1` | 1 | 84 | 84/0/0 | 6.9 | 10.74 | 1.0 | 1119/65 | 0.0 | disabled:84 | 10.5 |
| `rag1` | 2 | 84 | 84/0/0 | 4.45 | 5.79 | 1.0 | 1119/65 | 0.0 | disabled:84 | 6.6 |
| `full-given` | 1 | 100 | 100/0/0 | 27.88 | 50.53 | 2.18 | 2557/190 | 94.0 | accepted:94 refused:3 max_rounds:2 no_change:1 | 46.6 |
| `full-given` | 2 | 100 | 100/0/0 | 13.61 | 21.18 | 2.18 | 2557/190 | 94.0 | accepted:94 refused:3 max_rounds:2 no_change:1 | 22.8 |
| `rag1-given` | 1 | 100 | 100/0/0 | 4.22 | 5.58 | 1.0 | 1108/58 | 0.0 | disabled:100 | 7.1 |
| `rag1-given` | 2 | 100 | 100/0/0 | 4.09 | 5.33 | 1.0 | 1108/58 | 0.0 | disabled:100 | 6.9 |
| `base-given` | 1 | 100 | 100/0/0 | 14.46 | 22.82 | 2.23 | 2631/196 | 91.0 | accepted:91 refused:6 no_change:2 max_rounds:1 | 24.3 |
| `base-given` | 2 | 100 | 100/0/0 | 14.37 | 22.61 | 2.23 | 2631/196 | 91.0 | accepted:91 refused:6 no_change:2 max_rounds:1 | 24.2 |
| `ft-given` | 1 | 100 | 100/0/0 | 13.41 | 19.52 | 2.09 | 2454/175 | 96.0 | accepted:96 no_change:3 refused:1 | 22.6 |
| `ft-given` | 2 | 100 | 100/0/0 | 13.39 | 19.55 | 2.09 | 2454/175 | 96.0 | accepted:96 no_change:3 refused:1 | 22.5 |
| `base` | 1 | 84 | 84/0/0 | 18.02 | 24.48 | 3.19 | 3248/253 | 91.7 | accepted:77 refused:5 no_change:1 max_rounds:1 | 25.7 |
| `ft` | 1 | 84 | 83/1/0 | 18.3 | 23.82 | 3.19 | 3301/258 | 94.0 | accepted:79 no_change:3 cycle:1 critic_unparsed:1 | 26.1 |
| `noplanner` | 1 | 84 | 84/0/0 | 16.08 | 24.51 | 2.38 | 2921/220 | 92.9 | accepted:78 no_change:4 max_rounds:2 | 23.0 |
| `rounds1-given` | 1 | 100 | 100/0/0 | 13.53 | 21.0 | 2.07 | 2416/177 | 91.0 | accepted:91 max_rounds:7 refused:2 | 22.7 |
| `rounds3-given` | 1 | 100 | 100/0/0 | 10.97 | 15.46 | 2.16 | 2508/192 | 96.0 | accepted:96 refused:3 no_change:1 | 18.4 |
| `gate-given` | 1 | 100 | 100/0/0 | 12.16 | 19.07 | 2.42 | 2773/167 | 99.0 | accepted:61 unanswerable:38 refused:1 | 20.4 |
| `closedbook` | 1 | 67 | 67/0/0 | 3.57 | 4.34 | 1.0 | 173/66 | 0.0 | disabled:67 | 4.0 |

## 9. Độ ổn định của người chấm

25 mục được chấm hai lần (id khác, gói khác): trùng hẳn 100.0%, trùng verdict 100.0%, chênh lệch điểm tuyệt đối trung bình 0.000.

## 10. Độ nhạy: bỏ các câu bị gắn cờ sau khi có kết quả

Bỏ 11 câu bị gắn cờ trong lượt kiểm nhãn làm sau khi chấm (`src/eval/review.py` `FLAGGED_POST_HOC`; `m6_label_review.md` mục 5) rồi tính lại. Bộ câu chính và các bảng trên giữ nguyên; bảng này chỉ cho biết kết luận có phụ thuộc vào các câu đó không. Câu bị bỏ: `LegalRAG-00837`, `LegalRAG-00915`, `expert-00322`, `expert-00673`, `expert-00912`, `viQuAD-00015`, `viQuAD-00024`, `viQuAD-00410`, `viQuAD-00442`, `viQuAD-02002`, `viQuAD-02006`.

| Cấu hình | n | Tất cả | n (bỏ cờ) | Tất cả (bỏ cờ) |
|---|---:|---:|---:|---:|
| `full` | 84 | 45.1 | 73 | 48.6 |
| `rag1` | 84 | 45.6 | 73 | 49.2 |
| `full-given` | 100 | 60.2 | 89 | 61.6 |
| `rag1-given` | 100 | 60.7 | 89 | 63.3 |
| `base-given` | 100 | 56.7 | 89 | 57.3 |
| `ft-given` | 100 | 51.2 | 89 | 52.9 |
| `base` | 84 | 51.6 | 73 | 53.7 |
| `ft` | 84 | 41.5 | 73 | 44.4 |
| `noplanner` | 84 | 44.4 | 73 | 47.8 |
| `rounds1-given` | 100 | 60.4 | 89 | 61.8 |
| `rounds3-given` | 100 | 62.2 | 89 | 63.8 |
| `gate-given` | 100 | 50.8 | 89 | 51.4 |
| `closedbook` | 67 | 12.5 | 59 | 12.5 |

Đổi kết luận = CI 95% chứa 0 ở một bên mà không chứa 0 ở bên kia, hoặc đổi chiều.

| A | B | Phạm vi | n | A − B | CI 95% | n (bỏ cờ) | A − B (bỏ cờ) | CI 95% (bỏ cờ) | Đổi kết luận |
|---|---|---|---:|---:|---|---:|---:|---|---|
| `full` | `rag1` | tất cả | 84 | -0.5 | [-2.7, +1.3] | 73 | -0.6 | [-3.1, +1.6] | không |
| `full` | `rag1` | chống nhiễu | 34 | -1.5 | [-4.4, +0.0] | 29 | -1.7 | [-5.2, +0.0] | không |
| `full` | `rag1` | từ chối khi thiếu thông tin | 17 | -2.9 | [-8.8, +0.0] | 14 | -3.6 | [-10.7, +0.0] | không |
| `full` | `rag1` | tích hợp nhiều tài liệu | 33 | +1.8 | [-0.5, +4.8] | 30 | +1.9 | [-0.8, +5.3] | không |
| `full-given` | `rag1-given` | tất cả | 100 | -0.5 | [-5.3, +4.5] | 89 | -1.7 | [-6.9, +3.2] | không |
| `full-given` | `rag1-given` | chống nhiễu | 34 | -8.8 | [-20.6, +0.0] | 29 | -10.3 | [-24.1, +0.0] | không |
| `full-given` | `rag1-given` | từ chối khi thiếu thông tin | 33 | +9.1 | [+0.0, +21.2] | 30 | +6.7 | [+0.0, +16.7] | không |
| `full-given` | `rag1-given` | tích hợp nhiều tài liệu | 33 | -1.5 | [-3.0, +0.0] | 30 | -1.7 | [-3.9, +0.0] | không |
| `ft-given` | `base-given` | tất cả | 100 | -5.5 | [-14.4, +2.9] | 89 | -4.4 | [-13.8, +4.7] | không |
| `ft-given` | `base-given` | chống nhiễu | 34 | +8.8 | [-5.9, +23.5] | 29 | +13.8 | [-1.7, +29.3] | không |
| `ft-given` | `base-given` | từ chối khi thiếu thông tin | 33 | -33.3 | [-48.5, -18.2] | 30 | -33.3 | [-50.0, -16.7] | không |
| `ft-given` | `base-given` | tích hợp nhiều tài liệu | 33 | +7.5 | [+0.4, +15.3] | 30 | +6.8 | [-0.8, +15.2] | **có** |
| `ft` | `base` | tất cả | 84 | -10.1 | [-19.6, -0.9] | 73 | -9.3 | [-20.0, +0.7] | **có** |
| `ft` | `base` | chống nhiễu | 34 | +0.0 | [-16.2, +14.7] | 29 | +3.5 | [-13.8, +19.0] | không |
| `ft` | `base` | từ chối khi thiếu thông tin | 17 | -52.9 | [-76.5, -29.4] | 14 | -57.1 | [-78.6, -28.6] | không |
| `ft` | `base` | tích hợp nhiều tài liệu | 33 | +1.6 | [-4.7, +7.9] | 30 | +0.7 | [-6.1, +7.6] | không |
| `full` | `noplanner` | tất cả | 84 | +0.7 | [-0.2, +1.9] | 73 | +0.8 | [-0.3, +2.2] | không |
| `full` | `noplanner` | chống nhiễu | 34 | +0.0 | [+0.0, +0.0] | 29 | +0.0 | [+0.0, +0.0] | không |
| `full` | `noplanner` | từ chối khi thiếu thông tin | 17 | +0.0 | [+0.0, +0.0] | 14 | +0.0 | [+0.0, +0.0] | không |
| `full` | `noplanner` | tích hợp nhiều tài liệu | 33 | +1.8 | [-0.5, +4.8] | 30 | +1.9 | [-0.8, +5.3] | không |
| `full-given` | `rounds1-given` | tất cả | 100 | -0.2 | [-3.2, +2.8] | 89 | -0.2 | [-3.6, +3.2] | không |
| `full-given` | `rounds1-given` | chống nhiễu | 34 | -2.9 | [-8.8, +0.0] | 29 | -3.5 | [-10.3, +0.0] | không |
| `full-given` | `rounds1-given` | từ chối khi thiếu thông tin | 33 | +3.0 | [+0.0, +9.1] | 30 | +3.3 | [+0.0, +10.0] | không |
| `full-given` | `rounds1-given` | tích hợp nhiều tài liệu | 33 | -0.5 | [-1.5, +0.0] | 30 | -0.6 | [-1.7, +0.0] | không |
| `rounds3-given` | `full-given` | tất cả | 100 | +2.0 | [+0.0, +5.0] | 89 | +2.2 | [+0.0, +5.6] | không |
| `rounds3-given` | `full-given` | chống nhiễu | 34 | +5.9 | [+0.0, +14.7] | 29 | +6.9 | [+0.0, +17.2] | không |
| `rounds3-given` | `full-given` | từ chối khi thiếu thông tin | 33 | +0.0 | [+0.0, +0.0] | 30 | +0.0 | [+0.0, +0.0] | không |
| `rounds3-given` | `full-given` | tích hợp nhiều tài liệu | 33 | +0.0 | [+0.0, +0.0] | 30 | +0.0 | [+0.0, +0.0] | không |
| `gate-given` | `full-given` | tất cả | 100 | -9.4 | [-18.4, -0.4] | 89 | -10.2 | [-18.9, -1.1] | không |
| `gate-given` | `full-given` | chống nhiễu | 34 | -20.6 | [-38.2, -2.9] | 29 | -17.2 | [-37.9, +3.5] | **có** |
| `gate-given` | `full-given` | từ chối khi thiếu thông tin | 33 | +18.2 | [+6.1, +33.3] | 30 | +13.3 | [+3.3, +26.7] | không |
| `gate-given` | `full-given` | tích hợp nhiều tài liệu | 33 | -25.6 | [-34.7, -17.3] | 30 | -26.8 | [-36.4, -17.8] | không |
| `full` | `closedbook` | tất cả | 67 | +39.5 | [+28.1, +50.6] | 59 | +42.5 | [+30.6, +54.2] | không |
| `full` | `closedbook` | chống nhiễu | 34 | +61.8 | [+45.6, +77.9] | 29 | +69.0 | [+51.7, +84.5] | không |
| `full` | `closedbook` | tích hợp nhiều tài liệu | 33 | +16.6 | [+5.5, +27.2] | 30 | +16.9 | [+4.4, +28.1] | không |
