# CLAUDE.md

Tài liệu hướng dẫn cho Claude Code khi làm việc trên project này. Đọc file này trước khi bắt đầu bất kỳ task nào.

## Tổng quan project

Đồ án tốt nghiệp (AI Engineer Intern): hệ thống multi-agent sử dụng small LLM (1-3B, quantized) chạy local, trả lời câu hỏi trên kho tài liệu tiếng Việt, có trích dẫn. (Ý tưởng ban đầu là trợ lý nghiên cứu & viết lại; sản phẩm đã thu hẹp về hỏi đáp.)

**Pipeline:** `Planner → Retriever → Writer → Critic → Editor`

- **Planner**: phân rã câu hỏi/yêu cầu thành các bước con
- **Retriever**: tìm kiếm tài liệu/ngữ cảnh liên quan (RAG)
- **Writer**: sinh bản nháp câu trả lời từ ngữ cảnh đã truy xuất
- **Critic**: đánh giá, chỉ ra lỗi/thiếu sót trong bản nháp
- **Editor**: chỉnh sửa bản nháp theo phản hồi của Critic, ra bản cuối

## Môi trường & hạ tầng

- **Máy local**: laptop Gigabyte G5 GD — dùng để chạy inference (model đã quantize, 1-3B params)
- **Training/fine-tune**: Google Colab (free T4 GPU) — không train trên máy local
- **Workflow hybrid**: fine-tune/train trên Colab → tải checkpoint/adapter về → chạy inference local
- Khi cần chạy Colab song song, thao tác từ VS Code bên cạnh Claude Code (Claude Code không tự chạy notebook Colab)

## Model & runtime đã chốt

- **Model chính**: `Qwen2.5-3B-Instruct`, GGUF `Q4_K_M`. **Dự phòng**: `Qwen2.5-1.5B-Instruct` nếu thiếu bộ nhớ
  - Lý do: Qwen2.5 có tiếng Việt trong danh sách ngôn ngữ hỗ trợ; Llama-3.2 thì không
  - **License cần kiểm tra**: bản 3B dùng Qwen Research License (không phải Apache-2.0 như bản 1.5B) → xác nhận điều khoản trước khi dùng cho portfolio công khai
- **Runtime**: Ollama lúc đầu (cài nhanh). Ollama đã hỗ trợ ép output theo JSON schema (`format`) và nạp LoRA qua `ADAPTER` trong Modelfile; chỉ chuyển sang llama.cpp nếu cần kiểm soát sâu hơn (grammar GBNF, tham số sampling chi tiết)
- `src/core/llm.py` không phụ thuộc runtime: đổi runtime chỉ sửa backend của wrapper, không sửa code agent
- **Một model dùng chung** cho mọi agent, mỗi agent một prompt riêng (laptop không đủ bộ nhớ nạp nhiều model; chỉ fine-tune một lần trên Colab)
- Hướng ablation để sau (không làm khi chưa hỏi): mỗi agent một LoRA adapter trên cùng base model

## Nguyên tắc code

- Ưu tiên model nhỏ, quantized (GGUF/AWQ/GPTQ tuỳ runtime) — luôn cân nhắc RAM/VRAM giới hạn của máy local khi đề xuất batch size, context length, hay load nhiều model cùng lúc
- Mỗi agent trong pipeline nên là module độc lập, có thể test riêng (input/output rõ ràng) trước khi ghép pipeline
- Log lại input/output của từng agent trong pipeline để debug và phục vụ việc viết báo cáo đồ án sau này
- Viết code có thể chạy lại được (seed cố định khi eval) để kết quả so sánh giữa các lần chạy nhất quán

## Dataset đã chốt

Chỉ dùng các dataset dưới đây, không tự thêm dataset khác khi chưa hỏi.

| Mục đích | Dataset (Hugging Face) | Ghi chú |
|---|---|---|
| SFT nền | `bkai-foundation-models/vi-alpaca` | 50.006 mẫu, 1 split `train`, cột `instruction`/`input`/`output`, ~26 MB. **Trang dataset không ghi license** → kiểm tra lại trước khi dùng cho CV/portfolio công khai |
| Retriever + eval | `sailor2/Vietnamese_RAG` | Apache-2.0. 4 bộ con: `expert` (Expert QA dịch bằng GPT-4), `viQuAD` (tập con UIT-ViQuAD2.0), `LegalRAG` (từ ZALO Legal QA), `BKAI_RAG` (từ BKNewsCorpus). README không nêu tên cột → luôn in schema ra kiểm tra trước khi viết code xử lý |
| Mẫu thiết kế eval | `AITeamVN/EvalRAGData` | Apache-2.0. 120 mẫu làm thủ công, 3 năng lực: chống nhiễu, từ chối khi thiếu thông tin, tích hợp nhiều tài liệu |

### Schema thật (chạy `scripts/inspect_datasets.py`, datasets 5.2.0, ngày 2026-12-19)

Mọi bộ đều chỉ có **một split** (`train`, riêng EvalRAGData là `test`), nên phải tự chia train/val/test.

| Dataset / config | Split · số dòng | Cột (kiểu) | Ghi chú |
|---|---|---|---|
| `vi-alpaca` (`default`) | train · 50.006 | `instruction`, `input`, `output` (string) | `input` có thể rỗng |
| `Vietnamese_RAG/expert` (file `vi_RAG.json`) | train · 1.772 | `system`, `question`, `revised_answer`, `revised_claims`, `field`, `spec_field`, `question_type`, `question_type_symbol` (string) | **Không có cột context riêng**: `revised_claims` là một chuỗi gồm các dòng `Bối cảnh N: … [k]` (tách bằng `\r\n`, 1–14+ dòng); 3 dòng `revised_claims = None`. `revised_answer` trích dẫn `[k]`. `system` = hệ thống gốc sinh câu trả lời của ExpertQA (`rr_gs_gpt4`, `bing_chat`...). `question_type_symbol` I–VII, có thể ghép bằng `\|` |
| `Vietnamese_RAG/viQuAD` (`rag_viQuAD.json`) | train · 2.321 | `""` (int64, index pandas thừa), `id`, `uit_id`, `title`, `question`, `answers`, `is_impossible`, `plausible_answers`, `contexts` (string) | `answers`/`plausible_answers` là **chuỗi repr của numpy** (`"{'text': array([...], dtype=object), 'answer_start': array([...])}"`), phải parse bằng regex. `is_impossible` là chuỗi `'True'/'False'` (654 True). `contexts` là **một chuỗi** gộp 4 đoạn `Ngữ cảnh 0: … \nNgữ cảnh 1: …`; đáp án luôn nằm ở `Ngữ cảnh 0`. `id` không duy nhất (2.304 giá trị khác nhau) |
| `Vietnamese_RAG/LegalRAG` (`modify_legal_corpus.json`) | train · 3.176 | `question`, `answer` (string), `context` (list[string], luôn 5 phần tử) | Mỗi phần tử có tiền tố `ngữ cảnh N: ` (N=1..5). `ngữ cảnh 1` là đoạn gold theo cách dựng dữ liệu, nhưng nhãn nhiễu: overlap với answer chỉ chỉ ra vị trí 1 ở ~45% mẫu. 2.125 đoạn khác nhau, nhiều câu hỏi dùng chung một đoạn gold. Đoạn dài: trung vị ~1.500 ký tự, tối đa ~253.000 |
| `Vietnamese_RAG/BKAI_RAG` (`modified_data_BKAI.jsonl`) | train · 1.141 | `question`, `answer` (string), `context` (list[string], luôn 5 phần tử) | Định dạng giống LegalRAG. Gold = `ngữ cảnh 1` (1.139/1.141 theo overlap). 1.917 đoạn khác nhau; đoạn gold của câu này được dùng làm nhiễu cho câu khác. Không trùng đoạn nào với LegalRAG |
| `EvalRAGData` (`default`) | test · 120 | `prompt`, `answer`, `system` (string), `checked` (bool) | **Không có cột nhóm năng lực**. `prompt` theo khuôn `### Ngữ cảnh :` / `### Câu hỏi :` / `### Trả lời :`; 80 dòng có context dạng `- Ngữ cảnh N:`, 40 dòng là một khối không đánh số. Hàng 0–29 phần lớn là câu từ chối; hàng 30–119 không tách chắc được "chống nhiễu" với "tích hợp". `system` giống nhau ở mọi dòng, `checked` luôn True |

- Cache: `datasets` 5.x tải file gốc qua `huggingface_hub` vào `~/.cache` bất kể `cache_dir` → đặt `HF_HUB_CACHE=data/raw/hub` trước khi import `datasets` (script đã làm), còn bản Arrow nằm trong `data/raw/`
- Khám phá schema bằng `scripts/inspect_datasets.py` trước khi viết loader; không đoán tên cột
- Cache dataset trong `data/raw/` (đã gitignore), không commit dữ liệu lớn
- Ghi nguồn + license của từng dataset trong README/báo cáo

## Eval set

- Bộ eval gồm 100 câu hỏi tiếng Việt, cấu trúc theo 3 nhóm năng lực của `AITeamVN/EvalRAGData`: chống nhiễu, từ chối khi thiếu thông tin, tích hợp nhiều tài liệu (câu hỏi/ngữ cảnh lấy từ `sailor2/Vietnamese_RAG`)
- Lưu toàn bộ câu trả lời của hệ thống vào bảng (CSV/JSON) thay vì chấm điểm inline bằng judge model
- Việc chấm điểm (grading) các câu trả lời đã lưu sẽ dùng một chatbot AI mạnh hơn làm bên ngoài, không phải chấm tự động trong code pipeline — khi viết code eval, tách rõ bước "sinh câu trả lời" và bước "chấm điểm" thành hai script/giai đoạn riêng

## Mục tiêu kép

Project cần đủ quy mô/chiều sâu để dùng đồng thời cho:
1. Đồ án tốt nghiệp
2. Portfolio piece khi apply việc (CV)

→ Khi đề xuất scope cho một tính năng, cân nhắc cả giá trị học thuật (có gì để viết trong báo cáo) lẫn giá trị trình diễn (demo được, dễ hiểu khi phỏng vấn).

## Cấu trúc module & phân chia công việc

Mỗi module là một thư mục độc lập, có interface rõ ràng và test riêng. Làm theo thứ tự phụ thuộc; xong module nào thì tick vào checklist, không nhảy sang module sau khi module trước chưa đạt "Xong khi".

```
src/
  core/        # M0
  data/        # M1
  retriever/   # M2
  agents/      # M3 (planner.py, writer.py, critic.py, editor.py)
  pipeline/    # M4
  training/    # M5 (notebook Colab + script)
  eval/        # M6
  app/         # M7
scripts/  data/raw/  data/processed/  outputs/  tests/  docs/
```

### M0 — Core (nền tảng dùng chung)
- Phụ thuộc: không
- [x] Config tập trung (đường dẫn model, tham số sinh, seed) — `configs/default.yaml` + `src/core/config.py`
- [x] Wrapper gọi LLM local (1 interface chung: `generate(prompt, **params) -> str`) — `src/core/llm.py` (Ollama + FakeLLM), đã chạy thật với Ollama 0.40.22
- [x] Schema dữ liệu dùng chung (Query, Plan, Passage, Draft, Critique, FinalAnswer) — `src/core/schemas.py`
- [x] Logger ghi input/output từng agent ra `outputs/logs/` — `src/core/logger.py` (JSONL, 1 file/run)
- Kiểm tra: `python scripts/smoke_llm.py` (thêm `--backend fake` nếu chưa có model); test: `pytest`
- Xong khi: gọi được model local qua wrapper và log ra file

### M1 — Data
- Phụ thuộc: M0
- [x] `scripts/inspect_datasets.py` chạy được, ghi lại schema thật vào CLAUDE.md
- [x] Loader + tiền xử lý cho `vi-alpaca` (SFT) — `src/data/vi_alpaca.py` → `AlpacaRecord`
- [x] Loader cho 4 bộ con của `Vietnamese_RAG`, chuẩn hoá về schema chung — `src/data/vietnamese_rag.py` → `RagRecord` (+ `src/data/eval_rag.py` → `EvalRagSample` cho EvalRAGData)
- [x] Chia train/val/test cố định theo seed — `src/data/splits.py` (theo nhóm, trong từng bộ con)
- Dựng dữ liệu: `python scripts/prepare_data.py` → `data/processed/<dataset>/<split>.jsonl` + `meta.json`
- Đọc lại: `from data import load_vi_alpaca, load_vietnamese_rag, load_eval_rag_data`; `RagRecord.to_query()` / `to_passages()` sang schema core
- **Phần `test` của Vietnamese_RAG để dành cho M6**: M2 chỉ tinh chỉnh trên train/val. Thứ tự `passages` giữ như gốc (gold đứng đầu) → M3/M6 phải xáo theo seed
- Quyết định + lý do: `docs/design-decisions.md` mục 5
- Xong khi: mỗi dataset có hàm load trả về schema chuẩn, có test đếm số dòng

### M2 — Retriever
- Phụ thuộc: M0, M1
- [x] Chunking + xây index từ kho tài liệu của `Vietnamese_RAG` — `src/retriever/` (chunking theo câu, 256/32 token XLM-R; dense numpy + BM25 + hybrid RRF); dựng bằng `python scripts/build_index.py` (~6 phút trên GPU, phải `ollama stop` trước) → `data/processed/retriever/<index>/`
- [x] Hàm `retrieve(query, k) -> list[Passage]` — `from retriever import retrieve`; `Passage.id` là chunk id, passage gốc ở `metadata.passage_id`
- [x] Đo chất lượng truy xuất (recall@k trên tập có đáp án) — `scripts/eval_retriever.py`, kết quả ở `docs/results/m2_*.csv`; test đã chạy một lần (2026-12-19), **không chạy lại**
- Chọn embedding model / vector store: hỏi người dùng trước khi quyết định
- Đã chốt: `GreenNode/GreenNode-Embedding-Large-VN-Mixed-V1` (MIT), numpy exact search, dense, encode câu hỏi trên **CPU** (encode trên GPU không vừa VRAM khi Ollama đang giữ LLM). Lý do và số liệu: `docs/design-decisions.md` mục 6
- Nhãn gold của LegalRAG nhiễu nặng, nhất là ở test (64% câu dùng chung một đoạn gold sai) → M6 cần lọc khi lấy câu LegalRAG (mục 6.7)
- Chạy tác vụ GPU (dựng index) thì không chạy song song tác vụ GPU khác; khi đó dùng `pytest -m "not ollama"`
- Xong khi: có số recall@k và chạy vừa RAM laptop

### M3 — Agents (làm từng agent độc lập)
- Phụ thuộc: M0 (Retriever agent dùng M2)
- [x] Planner: câu hỏi → danh sách bước/truy vấn con — `src/agents/planner.py` (`Query → Plan`, JSON ép bằng `format`, luôn qua `Plan.parse_or_fallback`)
- [x] Writer: (câu hỏi + passages) → bản nháp — `src/agents/writer.py` (`Draft` round 0, trích dẫn `[k]` theo thứ tự trong prompt, câu từ chối cố định `REFUSAL_TEXT`)
- [x] Critic: bản nháp → danh sách lỗi/thiếu sót (có cấu trúc) — `src/agents/critic.py`, hai prompt: `critic.txt` (chấm từng câu) và `critic_refusal.txt` (bản nháp là câu từ chối → tìm `over_refusal`); không parse được thì chấp nhận bản nháp (`accept_draft`)
- [x] Editor: (bản nháp + critique) → bản cuối — `src/agents/editor.py` (`round + 1`; không cần sửa thì trả bản cũ, không gọi LLM; mọi câu `unsupported_claim` → câu từ chối, không gọi LLM)
- [x] Prompt template tách riêng khỏi code, mỗi agent có test với input mẫu — `src/agents/prompts/*.txt` (`string.Template`, có tên + version, log kèm sha1), test ở `tests/agents/` (FakeLLM; test gọi Ollama thật đánh dấu `ollama`)
- Mọi agent nhận `llm`, `logger`, `cfg` qua constructor; tham số sinh ở mục `agents` của `configs/default.yaml`. Prompt viết tiếng Việt, tên trường JSON/enum giữ tiếng Anh
- Ví dụ tay: `python scripts/select_m3_examples.py` → `docs/results/m3_examples.json` (9 câu train, 3 nhóm, seed 42, passages của dataset xáo theo seed, không dùng `retrieve()`). Chạy thử: `python scripts/run_m3_agents.py` (cần Ollama) → log `outputs/logs/m3-*.jsonl`, bảng `docs/results/m3_runs.csv` + `m3_summary.md`
- Quyết định, số đo latency/token, lỗi điển hình của model 3B: `docs/design-decisions.md` mục 7. Việc chuyển cho M4 (vòng Critic–Editor, timeout, batch): mục 7.10
- Xong khi: từng agent chạy riêng được trên 5–10 ví dụ tay và log đầy đủ

### M4 — Pipeline (orchestrator)
- Phụ thuộc: M2, M3
- [x] Nối `Planner → Retriever → Writer → Critic → Editor` — `src/pipeline/orchestrator.py` (`Pipeline.run(query) -> PipelineResult`, bọc `FinalAnswer`; không đổi schema core). Truy vấn = câu gốc + truy vấn con, gộp xoay vòng, tổng `retriever.top_k` = 5 chunk, cắt ngân sách một lần → Writer/Critic/Editor thấy cùng danh sách. `run(query, passages=...)` = ngữ cảnh cho sẵn (bỏ Planner/Retriever, pipeline không xáo → bên gọi xáo theo seed)
- [x] Xử lý lỗi/timeouts, giới hạn số vòng Critic–Editor — `max_rounds = 2`, `stop_reason` (accepted / no_change / refused / cycle / max_rounds…); retry `LLMError` 1 lần, deadline 180 s/câu, `status` ok/degraded/error; cấu hình ở mục `pipeline` của `configs/default.yaml`
- [x] Chế độ chạy 1 câu và chạy batch — `scripts/run_pipeline.py` (`--question` / `--split val --id` / `--input` / `--examples m3`, `--set khoá=giá_trị` cho ablation); batch ghi `outputs/runs/<tên>/` (`results.jsonl` fsync từng câu, `results.csv`, `manifest.json`), chạy lại cùng lệnh = chạy tiếp, ngắt mạch sau 3 lỗi liên tiếp
- Test: `tests/pipeline/` (`ScriptedLLM` nhận agent theo system prompt, retriever/đồng hồ giả; test gọi Ollama đánh dấu `ollama`). Log mỗi câu thêm bản ghi `retriever` (hoặc `context`) và `pipeline` vào `outputs/logs/m4-*.jsonl`
- Chạy thử (chỉ train/val): `python scripts/select_m4_questions.py` → batch → `python scripts/summarize_m4.py` → `docs/results/m4_runs.csv` + `m4_summary.md`. 21 câu với retriever thật TB 20,4 s/câu, 3,1 lời gọi LLM; tái lập 8/9 câu giữa hai lần chạy cùng seed (sai số runtime GPU)
- Quyết định, số đo, lỗi agent gặp với retriever thật (câu đối kháng viQuAD không bị chặn, Critic phụ thuộc ngữ cảnh), việc để lại cho M6/M7: `docs/design-decisions.md` mục 8
- Sau chạy thử (mục 8.12): Writer/Editor temperature 0 (tái lập vẫn không tuyệt đối, do runtime → M6 chạy lặp); cổng `pipeline.answerability_check` đo trên 60 câu val (`docs/results/m4_gate_summary.md`) chặn nhầm 11/37 câu trả lời được, chỉ chặn đúng thêm 5/20 → **mặc định tắt**, giữ làm ablation. Các lỗi agent còn lại giữ nguyên, ghi là hạn chế
- Xong khi: chạy end-to-end một câu hỏi và ra FinalAnswer kèm log đủ các bước

### M5 — Training (Colab T4)
- Phụ thuộc: M1 (có thể làm song song với M2–M3)
- [x] Notebook SFT/LoRA trên `vi-alpaca` — `src/training/m5_sft_lora.ipynb` (LoRA r16 trên base fp16, 12.000 câu train chọn theo seed 42, 1 epoch = 750 step, eval trên 1.000 câu val; chạy thử 30 step trước), cách chạy `src/training/README.md`. Code + dữ liệu tới Colab bằng `m5_bundle.zip` trên Drive (`scripts/m5_make_bundle.py`, kiểm với `docs/results/m5_data_fingerprint.json`)
- [x] Lưu adapter/checkpoint, ghi cấu hình + kết quả huấn luyện — checkpoint/adapter/GGUF chỉ ở Drive riêng `MyDrive/multiagent_m5/` và `outputs/m5/` (gitignore; không công khai vì license); `docs/results/m5_train_config.json`, `m5_loss.csv` (+ `m5_dryrun_*`, `m5_gguf_*.json`). Eval loss val 1,212 → 0,850; 1,9 giờ trên T4, 511 token/s, VRAM đỉnh 9,7 GiB
- [x] Script nạp adapter vào model local (quantize nếu cần) — Ollama 0.40 đã bỏ `ADAPTER` → merge LoRA → GGUF f16 → Q4_K_M trên Colab (llama.cpp `v1.2.0`), `scripts/m5_create_ollama_model.py` → `qwen2.5-3b-vialpaca:q4_K_M`; đối chứng `qwen2.5-3b-llamacpp:q4_K_M` = base qua cùng quy trình, M6 dùng làm "trước" khi so trước/sau fine-tune
- Dùng: `--set llm.model=qwen2.5-3b-vialpaca:q4_K_M` (không đổi `configs/default.yaml`). Smoke `scripts/m5_smoke_compare.py` → `docs/results/m5_local_smoke.md`: latency/VRAM như base (2,0 GB). Kho model Ollama ở `D:\Project_MultiAgent\models\ollama` (gitignore)
- Quyết định, số đo, lỗi gặp trên Colab, hạn chế (vi-alpaca không có trích dẫn/từ chối): `docs/design-decisions.md` mục 9. Test: `tests/training/` (không cần GPU)
- Xong khi: model sau fine-tune chạy được qua wrapper M0 trên laptop

### M6 — Eval
- Phụ thuộc: M4 (và M5 nếu so sánh trước/sau fine-tune)
- [x] Dựng bộ 100 câu tiếng Việt theo 3 nhóm: chống nhiễu / từ chối khi thiếu thông tin / tích hợp nhiều tài liệu — `src/eval/eval_set.py` (phần test của Vietnamese_RAG; từ chối = 17 câu đối kháng + 16 câu thiếu tài liệu, chống nhiễu 34, tích hợp 33; loại tay 33 câu có lý do ở `src/eval/review.py`), `python scripts/m6_build_eval_set.py [--check]` → `docs/results/m6_eval_set.json` (fingerprint `8794494f…`) + `m6_label_review.md`; ba chế độ ngữ cảnh given 100 / retrieved 84 / closedbook 67 câu
- [x] Script 1: chạy pipeline, lưu toàn bộ câu trả lời vào bảng (CSV/JSON) — `python scripts/m6_generate.py --eval test --priority 1` (rồi `2 3`): ma trận 13 cấu hình ở `src/eval/matrix.py` (đặt bằng `--set`), gọi `run_pipeline.py`/`m6_closedbook.py`, chạy tiếp được, khoá một batch GPU → `outputs/runs/m6-<cấu hình>-r<lượt>/`; 1.755 câu trả lời trong ~6,8 giờ, 0 error, 1 degraded
- [x] Script 2: nhập điểm chấm (chấm bằng chatbot ngoài) và tổng hợp kết quả theo nhóm — `scripts/m6_grading.py export|import|status|rubric` (gói ẩn danh ≤ 30 mục, 5% mục lặp, câu từ chối nguyên văn chấm bằng quy tắc; kiểm id/verdict khi nhập), `scripts/m6_report.py` → `docs/results/m6_summary.md`, `m6_results.csv`, `m6_comparisons.csv`, `m6_runs.csv`. Chấm: Claude Opus 5.6 (effort High), 530 mục, 25/25 mục lặp trùng
- [x] So sánh baseline (không pipeline / không fine-tune) với hệ thống đầy đủ — pipeline đầy đủ không hơn RAG một bước (−0,5 ở cả hai chế độ, CI chứa 0); fine-tune vi-alpaca làm mất khả năng từ chối (từ chối −52,9 với retriever thật); Planner, số vòng không tác dụng; cổng "trả lời được không" −9,4; có tài liệu vs closed-book +39,5. Hai lượt P1 giống hệt từng chữ (568/568); Writer lệch giữa cấu hình do runtime → bảng có cột "nháp giống"
- Chạy thử trên val trước (`--eval val`, 18 câu → `outputs/m6/val/`); không chọn cấu hình/prompt/ngưỡng theo test. Test: `tests/eval/` (fake backend, không cần GPU)
- Quyết định, số đo, phân tích lỗi theo bước, hạn chế: `docs/design-decisions.md` mục 10
- Xong khi: có bảng kết quả theo nhóm, tái lập được bằng seed

### M6a — Bộ dev từ val, chỉ số tự động, mốc trên dev
- Phụ thuộc: M6
- [x] Bộ dev 100 câu từ `val`, cùng cấu trúc với bộ test — `--eval dev` trong `scripts/m6_build_eval_set.py` → `docs/results/m6a_dev_set.json` (fingerprint `ac2003d9…`) + `m6a_label_review.md`; loại tay 56 câu ở `EXCLUDED_DEV` (`src/eval/review.py`), người dùng đã xác nhận nhãn 2026-12-26
- [x] Chỉ số tự động tất định (không LLM) cho 3 nhóm — `src/eval/auto_metrics.py`, `scripts/m6a_auto_score.py`; ngưỡng bigram coverage 0,35 (chống nhiễu) / 0,30 (ý chính), chọn một lần theo điểm chatbot M6 → `docs/results/m6a_metric_agreement.md`: Spearman thứ hạng cấu hình 0,99 từ chối, 0,88 tích hợp, 0,71 chống nhiễu (nhóm này chỉ dùng để loại phương án giảm điểm rõ)
- [x] Mốc trên dev: 9 cấu hình, 1 lượt, 803 câu trả lời, 0 error → `docs/results/m6a_dev_baseline.md` + `m6a_dev_*.csv`; `full` 52,3 / `rag1` 49,9 / `full-given` 66,0 / `rag1-given` 65,4
- **Bộ test đã dùng ở M6**: mọi thử nghiệm và lựa chọn ở M6b–M6c làm trên dev; M6d dùng lại kết quả test của M6, không chạy lại. Điểm M6 trên test không dùng để chọn prompt hay cấu hình
- Đọc điểm tích hợp kèm độ dài câu trả lời (chép dài dễ được điểm). Dev chỉ phân biệt được chênh lệch lớn (CI điểm tổng ±5–9)
- Quyết định, số đo, điểm khác giữa dev và test, hạn chế: `docs/design-decisions.md` mục 11.1. Test: `tests/eval/`
- Xong khi: bộ dev tái lập bằng seed và nhãn đã được xác nhận, chỉ số tự động có bảng độ khớp, có bảng mốc trên dev

### M6b — PA1: prompt Writer + cấu hình retriever/pipeline
- Phụ thuộc: M6a
- [x] Đề xuất các phương án prompt Writer và cấu hình retriever/pipeline — 7 phương án + mốc, tiêu chí chọn khai báo trước trong `src/eval/m6b.py`; thêm trường `agents.writer.template` (mặc định `writer`, không đổi mã hash của run cũ), prompt mới `writer_v5..v8.txt`
- [x] Chạy từng phương án trên dev, so với mốc M6a bằng chỉ số tự động — `M6B_RUNS` trong `src/eval/matrix.py` (bị chặn với `--eval test`), 1.272 câu trả lời, 0 error; `python scripts/m6b_report.py` → `docs/results/m6b_dev_results.md` + `m6b_dev_*.csv`
- [x] Chọn cấu hình trên dev, ghi lý do và các phương án bị loại — **không phương án nào đạt tiêu chí**: prompt mới từ chối đúng nhiều hơn nhưng từ chối nhầm câu trả lời được; `top_k` 8 −2,0, Planner −0,0, Critic–Editor +1,8 (cần ≥ 3). Cấu hình chọn = RAG một bước với prompt gốc: `configs/m6b.yaml` (= `rag1`, chỉ khác mặc định ở `use_planner: false`, `max_rounds: 0`); `configs/default.yaml` giữ nguyên theo quyết định của người dùng
- **M6c dựng dữ liệu SFT bằng đúng prompt `src/agents/prompts/writer.txt`** (version 4, sha1 `33ec05517bc1`). Prompt `writer_v5..v8` giữ lại để tái lập, không dùng tiếp
- M6d: cấu hình này trên test đã có kết quả ở M6 (`rag1`, `rag1-given`); phần mới là model M6c, và nên chạy cả `full` để so
- Quyết định, số đo, lỗi còn lại, hạn chế: `docs/design-decisions.md` mục 11.2. Test: `tests/eval/test_m6b.py`, `tests/agents/test_writer_templates.py`, `tests/pipeline/test_config_fingerprint.py`
- Xong khi: có bảng so phương án trên dev và cấu hình được chọn, không dùng test

### M6c — PA2: SFT LoRA trên dữ liệu dạng RAG
- Phụ thuộc: M6a, M6b
- [x] Dựng dữ liệu SFT dạng RAG (có trích dẫn `[k]` và câu từ chối) từ phần **train** của `Vietnamese_RAG` — `src/training/rag_sft/`, `python scripts/m6c_build_data.py [--retrieve|--check]`: 2.600 mẫu train + 150 holdout, 28% từ chối, fingerprint `docs/results/m6c_data_fingerprint.json`; đầu vào là đúng chuỗi Writer gửi. 245/448 câu `is_impossible` bị loại khi đọc tay (`m6c_adversarial_review.md`, người dùng chưa kiểm)
- [x] Train LoRA trên Colab T4, đưa model về Ollama theo quy trình M5 — `src/training/m6c_rag_sft.ipynb`, eval loss 0,407 → 0,152, 1,8 giờ → `qwen2.5-3b-ragsft:q4_K_M` (R); GGUF/adapter chỉ ở Drive riêng và `outputs/m6c/`
- [x] So trên dev với bản gốc qua cùng quy trình GGUF (`qwen2.5-3b-llamacpp:q4_K_M`) và với cấu hình M6b — `M6C_RUNS` trong `src/eval/matrix.py`, tiêu chí duyệt trước ở `src/eval/m6c.py`, `python scripts/m6c_report.py` → `docs/results/m6c_dev_results.md`; 552 câu trả lời, 0 error
- **R không đạt tiêu chí**: điểm tất cả +17,3 nhưng chống nhiễu −7,4 (cho phép −3) và từ chối nhầm 7,4% ở chống nhiễu (cho phép 5%). Từ chối đúng (đối kháng retrieved 23,5 → 70,6) và trích dẫn (100%) tốt hơn thật
- **Điểm tích hợp của R không đáng tin**: R chép nguyên văn tài liệu, kể cả đoạn thừa; "chép hết" không dùng LLM cũng được 100 / 67,3. Khi so model fine-tune, luôn đọc kèm mốc chép hết (mục 5 của báo cáo)
- **Bản 2 (R2, `qwen2.5-3b-ragsft2:q4_K_M`) cũng không đạt**: 2.061 mẫu, đáp án tích hợp do model gốc tự sinh (166 mẫu, `docs/results/m6c_v2_expert_answers.jsonl`), dựng dữ liệu, đóng gói và báo cáo thêm `--version 2`. Hết chép tài liệu, chống nhiễu + từ chối +15,0, nhưng từ chối nhầm 10,3% / 9,1% (cho phép 5%), tích hợp −3,1 (cho phép −3) → `docs/results/m6c_v2_dev_results.md`
- **Chốt cho M6d: `configs/m6b.yaml` với model gốc `qwen2.5:3b-instruct-q4_K_M`**, báo cáo cả hai lần SFT. Đã thoả thuận dừng hướng SFT: không train bản thứ ba khi chưa hỏi
- Quyết định, số đo, nguyên nhân lỗi, hạn chế: `docs/design-decisions.md` mục 11.3 (bản 1), 11.4 (bản 2); kết quả M6d ghi vào mục 11.5. Test: `tests/training/test_rag_sft_*.py`, `test_m6c_notebook.py`, `tests/eval/test_m6c.py`
- Xong khi: model mới chạy được trên laptop và có bảng so trên dev

### M6d — So sánh cuối và tổng kết phần cải thiện
- Phụ thuộc: M6b, M6c
- [x] Chốt cấu hình: v2 = `configs/m6b.yaml` với model gốc, chính là `rag1` / `rag1-given` của M6 (mã hash `39c6bd6f020f`; có test so với manifest) → **dùng lại kết quả test của M6, không chạy lại test**
- [x] Dùng lại điểm chatbot của M6 (Claude Opus 5.6, effort High), **không chấm thêm**
- [x] So v1 (`full`) và v2 theo nhóm, bootstrap ghép cặp, cùng bảng mọi hướng đã thử trên dev và bảng dev/test cùng chiều hay không — `src/eval/m6d.py`, `python scripts/m6d_report.py` → `docs/results/m6d_summary.md`, `m6d_*.csv`
- **Kết quả**: v2 ngang v1 trên test (+0,5 ở cả hai chế độ, CI chứa 0), nhanh hơn 3,3–4,4 lần; 0/9 hướng của M6b–M6c đạt tiêu chí. Viết là "ngang nhau, rẻ hơn", không viết "v2 tốt hơn"
- Dev chỉ báo đúng hướng của test với chênh lệch lớn (16 ô: 7 cùng chiều, 8 ngược chiều) → không dùng dev để xếp hạng phương án chênh vài điểm. Trên test, model gốc cũng từ chối nhầm 12,1% câu tích hợp, vượt mức 5% đã áp cho R/R2
- Test đã dùng ở M6 để tìm điểm yếu → không viết là "test chưa từng dùng"
- Gợi ý cho M7: Retriever + Writer là đường chính, Critic–Editor là chế độ tuỳ chọn để trình diễn, Planner và cổng không bật ở đường chính
- Quyết định, phân tích, hạn chế: `docs/design-decisions.md` mục 11.5; đoạn tổng kết dùng cho báo cáo: mục 11.6. Test: `tests/eval/test_m6d.py`
- Xong khi: có bảng so v1/v2 trên test, nêu rõ test đã được dùng ở M6

### M7 — Demo (portfolio)
- Phụ thuộc: M4
- **Đã chốt (2026-12-29)**: giữ nguyên `configs/default.yaml`; demo cho chọn chế độ — nhanh (mặc định, `configs/m6b.yaml`: Retriever → Writer) và đầy đủ (`configs/default.yaml`: đủ các agent, để trình diễn từng bước). Lý do: `docs/design-decisions.md` mục 11.5
- [x] Giao diện demo hiển thị từng bước của pipeline, có chọn chế độ nhanh / đầy đủ — `src/app/` (Streamlit, người dùng chọn 2026-12-29), mở bằng `python scripts/run_demo.py` (chỉ nghe `127.0.0.1:8501`); nhóm dependency `demo` trong `pyproject.toml`
- [x] README: kiến trúc, cài đặt từng bước, cách chạy, kết quả chính (gồm kết quả âm), hạn chế, license — `README.md` (tiếng Anh, bản chính trên GitHub) và `README.vi.md` (tiếng Việt), đổi số liệu thì sửa cả hai; ảnh từ lượt chạy thật ở `docs/images/`
- Cách hiện từng bước mà không sửa M3/M4: `EventLogger` (lớp con của `AgentLogger`) + `TracingRetriever` ở `src/app/events.py`; pipeline chạy ở luồng riêng, trang đọc lại mỗi 0,5 s. Mỗi lúc một câu; không chạy cùng lúc với batch eval hay dựng index
- Điều kiện chạy (Ollama, model, embedding model, index, CUDA) kiểm ở `src/app/preflight.py`. Câu chữ lỗi của `src/core/llm.py` được `explain_error` dùng để nhận loại lỗi: đổi câu ở đó thì `tests/app/test_preflight.py` báo
- Câu ví dụ chỉ lấy từ val (`src/app/examples.py`, có test). Text của tài liệu và model luôn qua `render.esc()`
- **Embedding model GreenNode bị khoá (gated, tác giả duyệt tay)**: máy này đã có sẵn, máy khác phải xin quyền + `hf auth login` trước khi dựng index
- Quyết định, hạn chế, việc để lại cho M8: `docs/design-decisions.md` mục 12. Test: `tests/app/` (LLM và retriever giả, không cần GPU)
- Xong khi: demo chạy được trên laptop ở cả hai chế độ, có README và ảnh cho báo cáo

### M8 — Báo cáo & tài liệu
- Phụ thuộc: song song, cập nhật sau mỗi module
- [ ] Ghi chú quyết định thiết kế + lý do vào `docs/`
- [ ] Bảng/hình kết quả xuất từ M6 dùng thẳng cho báo cáo
- [ ] Ghi nguồn và license các dataset

### Thứ tự đề xuất
`M0 → M1 → (M2 ∥ M3 ∥ M5) → M4 → M6 → M7`, với M8 làm xuyên suốt.

## Quản lý phiên bản (Git & GitHub)

- Repo GitHub là nguồn chính của code; `main` luôn ở trạng thái chạy được
- **Mỗi module một nhánh**: `feat/m2-retriever`, `feat/m3-planner`, `fix/m1-loader-schema`, `docs/m8-report`. Không code trực tiếp trên `main`
- Gộp vào `main` qua Pull Request (tự review diff trước khi merge, kể cả khi làm một mình); ưu tiên squash merge cho lịch sử gọn
- **Tên commit và tên PR**: `<Module> - <Nội dung thực hiện>`, module viết hoa, nội dung tiếng Việt viết hoa chữ đầu. Ví dụ: `M0 - Khởi tạo repo`, `M2 - Thêm chunking cho Vietnamese_RAG`, `M1 - Sửa tên cột loader`, `M8 - Ghi quyết định chọn embedding`. Áp dụng cho mọi commit (trên nhánh module và trên `main`) và mọi PR; với squash merge, tên PR thành commit trên `main`. Mỗi commit một việc nhỏ, chạy được- Khi một module đạt "Xong khi", gắn tag mốc: `m2-done`, `m4-done`... để dễ quay lại và dễ nêu trong báo cáo
- **Không commit**: `data/raw/`, `data/processed/`, checkpoint/adapter/model (`*.gguf`, `*.safetensors`, `*.bin`, `*.pt`), `outputs/logs/`, `.env`, token/API key. Có sẵn trong `.gitignore`; nếu cần chia sẻ checkpoint thì dùng Hugging Face Hub hoặc Google Drive và ghi link vào `docs/`
- Notebook Colab: commit bản đã xoá output (`nbstripout` hoặc Clear All Outputs) để diff nhỏ và không lộ dữ liệu
- Trước khi commit: chạy `git status` và xem lại file được stage; không dùng `git add .` bừa bãi
- Claude Code **không tự push, không tự merge, không dùng force push**; chỉ commit/push khi người dùng yêu cầu rõ
- Kết quả eval (bảng CSV nhỏ dùng cho báo cáo) có thể commit vào `docs/results/`; bản thô lớn thì không

## Quy ước làm việc với Claude Code

- Mỗi phiên chỉ làm trong **một module**; nói rõ module nào ở đầu phiên (ví dụ "làm M2") để tránh sửa lan sang module khác
- Không đổi interface của module đã xong (chữ ký hàm, schema) mà không hỏi, vì module sau phụ thuộc vào đó

- Khi không chắc về quyết định kiến trúc lớn (đổi framework, đổi hướng scope), hỏi lại trước khi code thay vì tự quyết
- Khi fine-tune xong trên Colab, luôn xác nhận lại đường dẫn checkpoint/adapter trước khi chỉnh code load model local
- Ưu tiên giải pháp đơn giản, dễ giải thích trong báo cáo hơn là giải pháp phức tạp khó trình bày
