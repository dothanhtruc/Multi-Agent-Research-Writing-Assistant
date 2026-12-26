# Prompt session M6c — PA2: SFT LoRA trên dữ liệu dạng RAG

Làm **M6c**. Đọc `CLAUDE.md`, `docs/design-decisions.md` mục 5 (dữ liệu), 9 (training M5), 10 (eval M6), 11.1–11.2
(M6a, M6b), và `src/training/README.md` trước khi bắt đầu. M6a và M6b phải đã xong (có bộ dev, chỉ số tự động, prompt
Writer và cấu hình đã chọn).

## Bối cảnh

- M5 fine-tune LoRA (r 16) trên 12.000 câu `vi-alpaca`: eval loss 1,212 → 0,850, nhưng trên eval M6 model F **mất khả
  năng từ chối** (nhóm từ chối −52,9 với retriever thật, −33,3 với ngữ cảnh cho sẵn; 0/17 câu đối kháng) và gần như bỏ
  trích dẫn (2,3% câu có `[k]`, model gốc 53–62%). Nguyên nhân đã ghi ở mục 9.8: vi-alpaca không có tài liệu đánh số,
  trích dẫn hay câu từ chối.
- Mốc so sánh đúng là `qwen2.5-3b-llamacpp:q4_K_M` (L: base qua cùng quy trình GGUF). Riêng cách quantize đã tạo chênh
  lệch ~6 điểm giữa L và bản Ollama chính thức (mục 10.6) → luôn so model mới với L, cùng prompt, cùng cấu hình.

Người dùng đã duyệt **PA2**: SFT trên dữ liệu dạng RAG dựng từ **split train** của `sailor2/Vietnamese_RAG` (dataset
đã chốt; dùng để SFT là cách dùng mới đã được duyệt), có thể trộn một phần `vi-alpaca`. Không dùng val/test để train.

## Thiết kế dữ liệu (đề xuất ở Bước 1, chờ duyệt)

- **Định dạng = đúng lúc chạy**: mỗi mẫu là đúng cặp system + user mà Writer gửi cho model, render bằng **chính code
  của agent** (prompt Writer đã chọn ở M6b, cùng cách đánh số và cắt passages theo ngân sách, cùng `REFUSAL_TEXT`),
  chat template Qwen2.5 như M5. Có test chứng minh chuỗi train trùng từng ký tự với chuỗi Writer gửi lúc chạy.
- **Ngữ cảnh**: dựng như bộ eval (gold + đoạn nhiễu, xáo theo seed), đa dạng vị trí gold.
- **Đầu ra mục tiêu**:
  - câu trả lời được (viQuAD trả lời được, BKAI, LegalRAG **đã lọc** overlap(đáp án, gold) ≥ 0,3 như mục 6.7, expert):
    câu trả lời có `[k]` trỏ đúng vị trí tài liệu sau khi xáo. Expert: `revised_answer` đã có `[k]` theo thứ tự "Bối
    cảnh N" → phải đổi số theo thứ tự mới. viQuAD: đáp án là cụm ngắn → cần một khuôn câu trả lời ngắn có `[k]`.
  - câu từ chối (`REFUSAL_TEXT` nguyên văn): (a) câu "thiếu tài liệu" dựng bằng cách bỏ đoạn gold (nhãn sạch);
    (b) 526 câu `is_impossible` của train — **nhãn rất nhiễu** (ở test phải loại 23 trong 59 câu đã đọc) → đề xuất cách lọc
    hoặc chỉ dùng (a), và nêu rủi ro dạy model từ chối thừa.
  - tỉ lệ trả lời/từ chối, có trộn vi-alpaca không và bao nhiêu (giữ khả năng chung).
  - (tuỳ chọn, nêu lợi/hại) mẫu cho Critic: bản nháp đúng/sai đã biết nhãn → JSON verdict theo prompt Critic.
- **Độ dài và VRAM**: mẫu RAG dài ~1.500–2.300 token (M5 chỉ ≤ 1.024). Đo phân bố token; bỏ (không cắt) mẫu quá dài;
  batch 1 × tích luỹ gradient; chạy thử đo VRAM trên các mẫu dài nhất trước khi chạy dài (T4 14,6 GiB; logits của từ
  điển 151.936 tốn VRAM nhất, mục 9.6). Chọn số mẫu để cả lần train vừa một phiên Colab free (~2–3 giờ; M5 đo 511
  token/s).

## Ràng buộc

- Không sửa module đã xong (`src/training/` là M5): ưu tiên **thêm file mới** (ví dụ `src/training/rag_sft_data.py`,
  notebook `src/training/m6c_rag_sft.ipynb`) và tái sử dụng code M5 (`train_config.py`, `bundle.py`, `export.py`,
  `modelfile.py`, `scripts/m5_create_ollama_model.py`). Cần sửa file M5 thì hỏi; test `tests/training/` phải vẫn qua.
- Training chạy trên **Colab T4 do người dùng chạy** (Claude Code không chạy notebook). Notebook commit bản đã xoá
  output. Code/dữ liệu tới Colab bằng bundle như M5 (có manifest, fingerprint dữ liệu, từ chối đóng gói khi code chưa
  commit). Checkpoint/adapter/GGUF chỉ ở Drive riêng và `outputs/` (license: Qwen Research License, vi-alpaca không ghi
  license → không công khai). Khi người dùng tải về, **xác nhận lại đường dẫn** trước khi tạo model Ollama.
- Không chạy gì trên test; chọn checkpoint / tỉ lệ dữ liệu bằng chỉ số tự động trên **dev**. Không chấm bằng LLM trong
  code. Không thêm dependency ở laptop khi chưa hỏi (trên Colab cài như M5).
- Môi trường, GPU, git: như M6a. Nhánh `feat/m6c-rag-sft`. Commit tên **`M6c - <Nội dung>`**. Bảng nhỏ ở
  `docs/results/m6c_*`.

## Các bước

1. **Đề xuất (DỪNG chờ duyệt)**: thiết kế dữ liệu ở trên với số mẫu từng loại, thống kê token, cấu hình LoRA (mặc định
   giữ như M5: r 16, alpha 32, lr 1e-4, trừ khi có lý do), ước tính thời gian/VRAM trên T4, tên model Ollama dự kiến
   (ví dụ `qwen2.5-3b-ragsft:q4_K_M`).
2. **Code + test ở laptop** (không cần GPU): dựng dữ liệu (`data/processed/…`, fingerprint ở `docs/results/m6c_*`),
   test định dạng trùng chuỗi lúc chạy, test không lẫn id val/test, bundle.
3. **Chạy thử trên Colab** (người dùng chạy; Claude Code viết hướng dẫn từng ô): vài chục step, đo VRAM/tốc độ, xuất
   GGUF bản chạy thử, kiểm trọn đường về Ollama trên laptop. Sửa lỗi nếu có.
4. **Chạy dài trên Colab** → người dùng tải GGUF về → `m5_create_ollama_model.py` → smoke qua wrapper M0.
5. **Đánh giá trên dev** (chạy nền): model mới với prompt + cấu hình M6b ở chế độ given và retrieved, so với L cùng
   prompt + cấu hình (và F nếu rẻ). Bảng chỉ số tự động nhóm × model, tỉ lệ từ chối, từ chối thừa ở nhóm chống nhiễu,
   tỉ lệ trích dẫn. Nếu có nhiều checkpoint/tỉ lệ dữ liệu, chọn theo tiêu chí khai báo trước.
6. **Tài liệu**: `docs/design-decisions.md` mục 11.3 (dữ liệu, cấu hình, kết quả train, kết quả dev, lỗi gặp trên
   Colab, hạn chế, lệnh chạy lại); `src/training/README.md` thêm phần M6c; tick M6c trong `CLAUDE.md`. Ghi model và
   cấu hình chốt cho M6d.

## Xong khi

- Dữ liệu SFT dựng lại được bằng seed, có fingerprint, có test định dạng.
- Model sau fine-tune chạy qua wrapper M0 trên laptop; có bảng so với L trên dev.
- Test mới và cũ đều qua (kể cả `tests/training/`); có mục 11.3, đã tick M6c.
