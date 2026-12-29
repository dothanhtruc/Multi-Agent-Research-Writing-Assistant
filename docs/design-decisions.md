# Quyết định thiết kế

Ghi lại các quyết định và lý do, dùng cho báo cáo đồ án. Mới nhất ở dưới cùng.

## 1. Model & runtime (M0)

- **Model**: `Qwen2.5-3B-Instruct` GGUF `Q4_K_M` (~2 GB); dự phòng `Qwen2.5-1.5B-Instruct`.
  Qwen2.5 có tiếng Việt trong danh sách ngôn ngữ hỗ trợ; Llama-3.2 thì không.
  Bản 3B dùng Qwen Research License (bản 1.5B là Apache-2.0) → cần kiểm tra trước khi công khai.
- **Runtime**: Ollama (cài nhanh, có ép output theo JSON schema và nạp LoRA qua Modelfile).
  Wrapper `core/llm.py` tách khỏi runtime nên đổi sang llama.cpp chỉ cần thêm backend.
- **Một model dùng chung** cho mọi agent, mỗi agent một prompt. Máy chạy (RTX 3050 4 GB VRAM,
  16 GB RAM) không nạp được nhiều model cùng lúc; chỉ cần fine-tune một lần.

## 2. Schema Plan (M0)

- `sub_queries: list[SubQuery]`, mỗi `SubQuery` có `id`, `text`, `depends_on` (mặc định rỗng).
  Nhóm eval "tích hợp nhiều tài liệu" thường là multi-hop, cần ghi được truy vấn sau phụ thuộc
  truy vấn trước. Thêm field có mặc định lúc chưa khoá schema thì rẻ.
- **Không** có trường suy luận văn bản tự do: model 1-3B dễ bịa ở đó, tốn token, không agent
  nào phía sau dùng.
- Validate: id không trùng, `depends_on` trỏ tới id có thật, không tự phụ thuộc, không vòng.
  Output của model đi qua `Plan.parse_or_fallback`: sai thì quay về một truy vấn con duy nhất
  là câu hỏi gốc (pipeline không bao giờ chết ở Planner; lỗi được ghi log để thống kê).

## 3. Schema Critique (M0)

- Loại lỗi, mỗi loại một dòng định nghĩa (`ISSUE_TYPE_DESCRIPTIONS`, dùng thẳng trong prompt):
  `unsupported_claim`, `missing_info`, `over_refusal`, `contradiction`, `irrelevant`,
  `language`, `other`.
  - Phân biệt rõ `missing_info` (passages **có** mà bản nháp bỏ sót) với `unsupported_claim`
    (bản nháp nêu điều passages **không** có) vì model nhỏ hay lẫn hai loại này.
  - `over_refusal`: từ chối dù passages đủ thông tin. Nhóm eval "từ chối khi thiếu thông tin"
    cần đo cả hai chiều; chiều ngược lại (bịa khi thiếu) đã thuộc `unsupported_claim`.
- `CritiqueIssue.span` (tuỳ chọn): trích đoạn lỗi để Editor biết sửa chỗ nào.
- `Critique.needs_revision: bool` là điều kiện dừng vòng Critic–Editor (thay cho `passed`
  ban đầu, tránh hai field ngược nghĩa nhau). `issues` rỗng ⇒ `needs_revision` bị ép về `False`.
- Câu hỏi không trả lời được và bản nháp đã từ chối đúng → Critic trả `issues` rỗng.

## 4. Kiểm tra thực tế khi đóng M0 (2026-12-15)

Ollama 0.40.22, `qwen2.5:3b-instruct-q4_K_M` trên RTX 3050 Laptop 4 GB:

- Model chạy 100% GPU, chiếm ~2.2 GB VRAM với `num_ctx=4096`.
- Độ trễ: ~11 s lần gọi đầu (gồm nạp model), ~2.5–3 s các lần sau cho câu trả lời ngắn.
- Tái lập: cùng seed 42, `temperature=0.8`, hai lần gọi cho output giống hệt nhau.
- Ép JSON schema qua tham số `format` của Ollama: output parse được thành `Critique` hợp lệ.
- Quan sát cho M3: với prompt **không** có định nghĩa loại lỗi, model gắn nhãn `missing_info`
  cho lỗi sai năm sinh/nơi sinh (đúng ra là `contradiction`/`unsupported_claim`) → xác nhận
  prompt Critic cần đưa `ISSUE_TYPE_DESCRIPTIONS` vào.

## 5. Dữ liệu (M1)

### 5.1 Nguồn và license

| Dataset | Dùng cho | Revision ghim | License |
|---|---|---|---|
| [`bkai-foundation-models/vi-alpaca`](https://huggingface.co/datasets/bkai-foundation-models/vi-alpaca) | SFT (M5) | `77fd8f9` | **Chưa rõ**: trang dataset không ghi license. Phải xác nhận với tác giả (BKAI) trước khi dùng trong portfolio công khai; tạm thời chỉ dùng cho đồ án |
| [`sailor2/Vietnamese_RAG`](https://huggingface.co/datasets/sailor2/Vietnamese_RAG) (ZD AI lab) | Retriever (M2), eval (M6) | `e42686d` | Apache-2.0. Dữ liệu gốc: ExpertQA (dịch bằng GPT-4), UIT-ViQuAD2.0, ZALO Legal QA, BKNewsCorpus; câu hỏi/đáp án/ngữ cảnh của LegalRAG và BKAI_RAG được căn chỉnh bằng Mixtral 8x22B và GPT-4 |
| [`AITeamVN/EvalRAGData`](https://huggingface.co/datasets/AITeamVN/EvalRAGData) | Mẫu thiết kế eval (M6) | `be59041` | Apache-2.0 |

Revision (commit SHA đầy đủ trong `src/data/hub.py`) được ghim để tác giả có cập nhật dataset
thì dữ liệu của mình vẫn không đổi.

### 5.2 Schema chung cho Vietnamese_RAG

4 bộ con có định dạng rất khác nhau (schema thật trong CLAUDE.md), nên chuẩn hoá về một
`RagRecord` (`src/data/schemas.py`):

```
RagRecord: id, subset, question, answer, answerable, passages[RagPassage(id, text)],
           gold_passage_ids, metadata
```

| Bộ con | passages | gold | Ghi chú |
|---|---|---|---|
| expert | mỗi khối `Bối cảnh N:` trong `revised_claims` | tất cả | dạng "tích hợp nhiều tài liệu"; bỏ 3 dòng `revised_claims = None` |
| viQuAD | 4 đoạn `Ngữ cảnh 0..3` | đoạn 0 nếu trả lời được, `[]` nếu không | 654 câu không trả lời được, dùng cho nhóm "từ chối" |
| LegalRAG | 5 phần tử `context` | đoạn 1 | `metadata.gold_noisy = True` |
| BKAI_RAG | 5 phần tử `context` | đoạn 1 | |

Lý do các lựa chọn:
- **Passage id = sha1 nội dung (12 ký tự)**: cùng một đoạn xuất hiện ở nhiều câu hỏi (LegalRAG:
  15.880 lượt nhưng chỉ 2.125 đoạn khác nhau) sẽ có cùng id. M2 khử trùng corpus và tính
  recall@k trực tiếp trên id này.
- **Nhãn chỉ nằm trong `RagRecord`**: `to_query()` / `to_passages()` chuyển sang `Query` /
  `Passage` của core mà không mang `answer`, `answerable` hay cờ gold, nên agent không thấy đáp án.
  Không cần đổi interface của core.
- **Giữ thứ tự passages gốc**: ở viQuAD, LegalRAG và BKAI, đoạn gold luôn đứng đầu. Bên dùng
  (M3/M6) phải xáo thứ tự theo seed trước khi đưa cho model, nếu không model học được mẹo
  "đoạn đầu là đúng".
- **expert tách theo marker, không theo dòng**: ~60 câu có dòng không có marker, đó là đoạn
  nối tiếp của claim trước nên được gộp vào. Bỏ dòng rác `/NA` và trích dẫn `[k]`, `[3, 4]`,
  `[5-7]`, `[số 8]` (GPT dịch nhầm `[8]`) khỏi passage, nhưng giữ ngoặc vuông có nội dung
  khác (vd. `[EMIM]`, công thức hoá học). `answer` giữ nguyên trích dẫn.
- **viQuAD `answers` là chuỗi repr numpy**: parse bằng `ast.literal_eval` sau khi đổi
  `array(...)` thành tuple, vì có đáp án chứa `]` làm regex tách sai. Cột `id` gốc không duy
  nhất (17 id lặp là các câu khác nhau) nên tự sinh id `viQuAD-<số dòng>`; id gốc lưu ở `metadata.source_id`.
- **Nhãn gold của LegalRAG nhiễu**: theo overlap n-gram với đáp án, đoạn 1 chỉ là đoạn khớp
  nhất ở ~45% câu (BKAI: 1.139/1.141). Vẫn dùng đoạn 1 làm gold (theo cách dataset được dựng)
  nhưng gắn cờ để khi báo cáo recall@k thì tách riêng LegalRAG.
- **Đoạn trùng trong cùng một câu bị gộp**: viQuAD có 1.047 câu, LegalRAG 59 câu và BKAI 3 câu có
  context lặp lại trong cùng dòng.

### 5.3 Tiền xử lý chung

- `clean_text`: Unicode NFC (cùng một chữ tiếng Việt có thể là dấu dựng sẵn hoặc dấu tổ hợp,
  khác byte → hash/so khớp sai), bỏ ký tự vô hình (`​`, `⁠`, `﻿`: ~860 lần
  trong passages), đổi `\r\n` thành `\n`, bỏ khoảng trắng đầu/cuối. Không bỏ `‌`/`‍`
  vì dùng để ghép emoji.
- vi-alpaca: bỏ dòng instruction/output rỗng (1 dòng) và dòng trùng hoàn toàn (0 dòng).

### 5.4 Chia train/val/test (seed 42)

Không dataset nào có sẵn val/test (chỉ một split `train`; EvalRAGData chỉ có `test`).

| Dataset | Quy tắc | train / val / test |
|---|---|---|
| vi-alpaca | theo dòng; val 1.000, test 1.000 | 48.005 / 1.000 / 1.000 |
| Vietnamese_RAG / expert | 80/10/10, theo nhóm | 1.415 / 177 / 177 |
| Vietnamese_RAG / viQuAD | 80/10/10, theo nhóm | 1.857 / 232 / 232 |
| Vietnamese_RAG / LegalRAG | 80/10/10, theo nhóm | 2.525 / 320 / 331 |
| Vietnamese_RAG / BKAI_RAG | 80/10/10, theo nhóm | 913 / 114 / 114 |
| EvalRAGData | không chia | – / – / 120 |

- **Chia trong từng bộ con**: mỗi split giữ tỉ lệ 4 bộ con như nhau, nên kết quả theo bộ con
  so sánh được giữa val và test.
- **Theo nhóm = đoạn đầu tiên** (đoạn gold, hoặc đoạn chủ đề với câu viQuAD không trả lời
  được); expert mỗi câu một nhóm. Nhiều câu hỏi cùng hỏi về một đoạn (LegalRAG: một điều
  luật được hỏi tới 5+ lần; viQuAD: nhiều câu trên một đoạn Wikipedia). Chia theo dòng sẽ để
  câu gần trùng nằm ở cả train và test, làm số eval đẹp giả tạo.
- **Thuật toán** (`src/data/splits.py`): sắp xếp khoá nhóm, xáo bằng `random.Random(seed)`, đổ
  lần lượt vào test rồi val đến khi đủ số, còn lại train. Không dùng `hash()` của Python (ngẫu
  nhiên theo tiến trình). Test kiểm tra: cùng seed → cùng id, các split không giao nhau,
  không nhóm nào nằm ở hai split, và bản dựng lại trùng với bản đã lưu.
- **Phần test để dành cho M6**: M2 chỉ được tinh chỉnh (chunk size, k, chọn embedding) trên câu
  hỏi train/val. Corpus truy xuất thì gồm passages của mọi split, vì truy xuất cần có tài liệu
  chứa đáp án; tách ở mức câu hỏi, không ở mức tài liệu.
- <a id="m1-test-khong-tra-loi"></a>Phần test của Vietnamese_RAG có 854 câu, trong đó 61 câu không
  trả lời được, đủ để M6 chọn 100 câu theo 3 nhóm. **Đính chính: đúng là 59 câu**, xem
  [đính chính ở mục 6.9](#dinh-chinh-59-cau).

### 5.5 EvalRAGData

`prompt` được tách thành hướng dẫn, các đoạn ngữ cảnh và câu hỏi (80 dòng có ngữ cảnh đánh số
`- Ngữ cảnh N:`, 40 dòng là một khối không đánh số). Dataset **không có cột nhóm năng lực** và
không suy được nhóm chắc chắn từ số ngữ cảnh, nên M1 không gán nhãn nhóm; M6 sẽ quyết định
có gán tay hay không.

### 5.6 Lưu trữ và cache

- Dữ liệu đã xử lý: `data/processed/<dataset>/<split>.jsonl` + `meta.json` (revision, seed, quy
  tắc chia, số dòng). Chọn JSONL vì đọc được bằng mắt, diff được, không cần thư viện thêm; kích
  thước nhỏ (~150 MB tổng).
- `datasets` 5.x tải file gốc vào `~/.cache/huggingface/hub` bất kể `cache_dir`, nên
  `configure_hub_cache` đặt `HF_HUB_CACHE=data/raw/hub` để mọi thứ nằm trong project.
- Dựng lại: `python scripts/prepare_data.py` (~20 s khi đã có cache).

## 6. Retriever (M2)

### 6.1 Corpus

- **Một corpus chung cho cả 4 bộ con**: 15.842 passage khác nhau sau khử trùng theo id (40.038 lượt
  xuất hiện trong dữ liệu), gồm passages của mọi split (mục 5.4: tách ở mức câu hỏi, không ở mức
  tài liệu). Lý do: pipeline không biết câu hỏi thuộc bộ con nào; nhiễu giữa các miền làm bài toán
  thật hơn; chỉ cần một index. Số liệu luôn báo riêng theo bộ con.
- Đặc điểm ảnh hưởng thiết kế (token theo tokenizer XLM-R của các model ứng viên;
  `scripts/corpus_stats.py`):

| Bộ con | Passage | Token trung vị / p90 / max | > 512 token |
|---|---:|---:|---:|
| expert | 10.319 | 38 / 61 / 577 | 0% |
| viQuAD | 1.481 | 191 / 305 / 2.091 | 0,5% |
| LegalRAG | 2.125 | 223 / 907 / 67.369 | 25% |
| BKAI_RAG | 1.917 | 527 / 1.086 / 5.320 | 52% |
| Tổng | 15.842 | 2,85 triệu token | 9,7% |

- 65% passage là claim ngắn của expert; 542 claim < 30 ký tự là tiêu đề/mảnh câu ("Xác định vấn
  đề") nhưng vẫn là gold theo cách dựng dữ liệu → recall của expert bị kéo xuống.
- LegalRAG xuống dòng theo điều/khoản (91% passage có `\n`); BKAI và viQuAD là một khối liền.

### 6.2 Chunking (`src/retriever/chunking.py`)

- **Passage ≤ chunk_size token giữ nguyên** (toàn bộ expert, ~90% viQuAD ở size 256). Passage dài
  hơn: tách theo dòng → câu (regex dấu câu; không tách trước chữ thường, sau số ≤ 3 chữ số như
  "Điều 5.", sau chữ hoa viết tắt như "TP."), câu vẫn quá dài thì cắt cứng theo offset token; rồi
  ghép tham lam các câu tới ≤ chunk_size; overlap = các câu cuối của chunk trước có tổng ≤ overlap
  token (không cắt giữa câu).
- **Đếm token bằng tokenizer của chính embedding model** (`tokenizers`, đọc `tokenizer.json`), và
  `max_seq_length` của model đặt theo chunk dài nhất → không chunk nào bị model cắt cụt
  (`truncated_chunks = 0` trong meta của index).
- **Map về passage gốc**: chunk id = `<passage_id>#<thứ tự>`; text của chunk luôn đúng bằng
  `passage.text[char_start:char_end]` (có test). `retrieve` trả `Passage` của core với
  `id` = chunk id và `metadata.passage_id`, `chunk_index`, `n_chunks`, `char_start`, `char_end`.
- Chunk size mặc định 256 vì ngân sách ngữ cảnh của Writer: `num_ctx` 4096 − 512 token output −
  ~500 token hướng dẫn ≈ 3.000 token; 1 token XLM-R ≈ 1,11 token Qwen2.5, nên 5 chunk × 256 ≈
  1.450 token Qwen (k = 10 vẫn vừa), còn chunk 512 thì k = 5 đã ≈ 2.900. Chọn cuối cùng theo val (6.6).

### 6.3 Embedding model

Ba ứng viên cùng kiến trúc XLM-R large (568M tham số, 1024 chiều, gốc bge-m3): cùng tokenizer
nên dùng chung một cách chunking, cùng bộ nhớ/độ trễ; khác nhau chỉ ở việc fine-tune cho tiếng
Việt → so sánh sạch, trả lời được "fine-tune tiếng Việt giúp bao nhiêu". Cả ba nhận văn bản thô
(sentencepiece), **không cần tách từ (pyvi)**, không cần prefix cho câu hỏi.

| Model | Revision | License | Kích thước | Ghi chú |
|---|---|---|---|---|
| [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) | `5617a9f` | MIT | 2,27 GB | gốc đa ngôn ngữ, 8192 token |
| [`AITeamVN/Vietnamese_Embedding`](https://huggingface.co/AITeamVN/Vietnamese_Embedding) | `dea33aa` | Apache-2.0 | 2,27 GB | fine-tune bge-m3 trên ~300k bộ ba tiếng Việt, 2048 token |
| [`GreenNode/GreenNode-Embedding-Large-VN-Mixed-V1`](https://huggingface.co/GreenNode/GreenNode-Embedding-Large-VN-Mixed-V1) | `1d3dddb` | MIT | 2,27 GB | fine-tune từ bge-m3 cho tiếng Việt, 8192 token |

- Loại: `paraphrase-multilingual-MiniLM-L12-v2` (tối đa 128 token → cắt 97% passage viQuAD),
  `multilingual-e5-large-instruct` (512 token, cần prefix), `Qwen3-Embedding-0.6B` (khác tokenizer,
  cần instruction → thêm biến; để dự phòng).
- **Nguy cơ nhiễm dữ liệu**: GreenNode và AITeamVN báo điểm trên Zalo Legal và UIT-ViQuAD, chính là
  nguồn của LegalRAG và viQuAD. AITeamVN ghi không huấn luyện trên tập train Zalo Legal; GreenNode
  không công bố đủ dữ liệu "Mixed". Số của hai bộ con này có thể lạc quan; BKAI_RAG và expert là
  tín hiệu sạch hơn.
- Revision ghim trong `src/retriever/models.py`; chỉ tải file cần cho sentence-transformers (bỏ bản
  ONNX ~2,3 GB). Model nằm trong `data/raw/hub` (cache HF của project, ổ D) vì ổ C gần đầy.

### 6.4 Vector store và BM25

- **numpy, tìm kiếm chính xác**: ma trận embedding đã chuẩn hoá L2 (tích vô hướng = cosine),
  ~23k × 1024 float32 ≈ 90 MB. FAISS `IndexFlatIP` cũng là duyệt toàn bộ như vậy nên chỉ thêm
  dependency; Chroma/Qdrant không cần vì corpus tĩnh, không cần server hay lọc metadata.
  Lưu: `data/processed/retriever/<tên index>/{embeddings.npy, chunks.jsonl, meta.json}`; meta ghi
  model, revision, chunk size, số chunk, seed, thời gian dựng, RAM/VRAM đỉnh, phiên bản thư viện.
- **BM25** (`rank-bm25`, BM25Okapi k1 = 1,5, b = 0,75) trên cùng tập chunk. Tokenize theo âm tiết:
  NFC → chữ thường → `\w+` (giữ dấu, giữ số, không stopword, không tách từ ghép). Không lưu ra
  đĩa, dựng lại từ `chunks.jsonl`.
- **Hybrid** = Reciprocal Rank Fusion: score = Σ 1/(60 + hạng) trên top-100 của mỗi nhánh. Không
  cần chuẩn hoá điểm giữa hai nhánh, không thêm model.
- **Rerank** (`bge-reranker-v2-m3`) chưa làm: 20 chunk × ~300 token qua XLM-R large mất ~20–40 s
  trên CPU, còn trên GPU thì tranh VRAM với Ollama.

### 6.5 Metric (`src/retriever/metrics.py`)

- Đơn vị xếp hạng là **chunk** (đúng thứ Writer nhận). P_k = các passage id khác nhau của top-k
  chunk; một passage có nhiều chunk trong top-k chỉ tính một lần.
- hit@k = 1 nếu P_k chứa ít nhất một gold; recall@k = |P_k ∩ gold| / |gold| (chỉ khác hit@k ở
  expert, trung bình 5,9 gold/câu); MRR@10 = 1 / hạng của chunk đầu tiên thuộc gold.
  recall_max@k = min(k, |gold|) / |gold| là trần của recall@k (expert: recall@1 ≤ 1/|gold|).
- k ∈ {1, 3, 5, 10}. Bỏ câu không trả lời được (viQuAD, gold rỗng). Báo theo bộ con, **macro**
  (trung bình 4 bộ con, mỗi bộ trọng số như nhau) và micro (trung bình mọi câu).
- **Tiêu chí chọn cấu hình: macro recall@5 trên val**, kiểm tra kết luận không đổi khi bỏ LegalRAG
  (nhãn nhiễu); hai cấu hình chênh < 2 điểm thì đo thêm trên train (không có huấn luyện nên dùng
  train để đo là hợp lệ, mẫu lớn hơn ~8 lần).
- Kết quả tất định: không có bước ngẫu nhiên; hoà điểm thì theo thứ tự chunk (sắp ổn định).

### 6.6 Chọn cấu hình trên val/train

Toàn bộ số liệu: `docs/results/m2_retriever_val.csv` (6 index × 3 phương pháp),
`m2_retriever_train.csv` (6 index dense + BM25/hybrid của cấu hình chọn), `m2_index_build.csv`.
Câu hỏi được encode trên CPU (fp32) cho val; train encode trên GPU (fp16). Trên val, chạy lại
bằng GPU fp16 cho ra **đúng cùng số liệu**, nên hai cách encode so sánh được.

**Chunk size** (GreenNode, macro recall@5 / macro MRR@10, %):

| Chunk / overlap | Số chunk | val dense | val BM25 | val hybrid | train dense |
|---|---:|---:|---:|---:|---:|
| 128 / 16 | 35.896 | 70,8 / 77,3 | 65,4 / 73,2 | 70,6 / 78,1 | 68,0 / 74,7 |
| **256 / 32** | 23.341 | **71,5 / 77,0** | 65,5 / 73,4 | 71,2 / 77,2 | **67,9 / 74,0** |
| 384 / 48 | 19.973 | 71,9 / 76,3 | 65,6 / 73,8 | 70,8 / 77,3 | 68,2 / 74,1 |
| 512 / 64 | 18.404 | 71,7 / 76,8 | 65,7 / 73,8 | 70,9 / 77,5 | 68,2 / 74,0 |

**Embedding model** (chunk 256, dense, recall@5 %):

| Model | val macro | train macro | val BKAI | train BKAI | train viQuAD | val MRR@10 | train MRR@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GreenNode | 71,5 | 67,9 | 97,4 | 98,1 | 92,3 | 77,0 | 74,0 |
| AITeamVN | 70,3 | 68,4 | 92,1 | 96,2 | 95,6 | 74,7 | 73,5 |
| bge-m3 (không fine-tune tiếng Việt) | 71,6 | 67,8 | 96,5 | 98,0 | 91,6 | 76,4 | 73,7 |

**Kết luận chọn: GreenNode, chunk 256 / overlap 32, dense, encode câu hỏi trên CPU** (đã là
mặc định trong `configs/default.yaml`, không phải sửa).

- Mọi khác biệt về macro recall@5 đều **< 2 điểm** trên cả val lẫn train, và thứ tự không ổn
  định giữa hai split (chunk 384/512 nhỉnh trên val, 128 nhỉnh MRR trên train). Bỏ LegalRAG
  (nhãn nhiễu, 6.7) kết luận không đổi: các cấu hình dense đều trong khoảng 80,7–82,6 trên val,
  81,8–82,5 trên train. Vậy quyết định theo tiêu chí phụ.
- **Chunk 256**: vừa ngân sách ngữ cảnh của Writer (6.2; thực đo prompt 5 chunk = 999 token Qwen,
  6.8); ít chunk hơn 128 (index nhỏ hơn 35%, dựng nhanh hơn); 384/512 không tốt hơn đáng kể mà
  làm ngữ cảnh dài gấp 1,5–2 lần.
- **GreenNode**: MRR@10 và hit@1 cao nhất trên cả hai split; ổn định nhất trên BKAI_RAG (bộ con
  "sạch" nhất, 6.3); MIT. AITeamVN cao hơn rõ ở viQuAD train (95,6 so với 92,3) nhưng thấp hơn ở
  BKAI (MRR val 83,1 so với 94,2) → khớp với nghi ngờ nhiễm dữ liệu UIT-ViQuAD ở 6.3, không chọn.
- **Phát hiện đáng ghi**: bge-m3 gốc gần như ngang GreenNode (± 0,6 điểm). Fine-tune tiếng Việt của
  hai model kia không giúp gì trên corpus này; lý do có thể là bge-m3 đã mạnh ở tiếng Việt và
  phần lớn câu hỏi có trùng từ khoá với đoạn gold (BM25 đã đạt 75 điểm khi bỏ LegalRAG).
- **Dense thay vì hybrid**: hybrid (RRF) thấp hơn dense một chút về macro recall@5 trên val
  (71,2 so với 71,5) và train (67,5 so với 67,9), nhỉnh hơn về hit@1/MRR (train MRR 74,8 so với
  74,0) và ở viQuAD (train 95,0 so với 92,3, câu hỏi trích xuất trùng từ). Nhưng hybrid kéo
  **recall@5 của expert xuống ~5 điểm** (train 50,3 so với 55,3; val 52,5 so với 57,2): BM25 đẩy
  một claim trùng từ lên đầu và chiếm chỗ các claim khác, mà expert là bộ nhiều gold, gần nhất
  với nhóm eval "tích hợp nhiều tài liệu". Thêm vào đó hybrid chậm gấp đôi trên CPU (+154 ms/câu,
  6.8). Hybrid vẫn chọn được bằng `retriever.method: hybrid` cho ablation ở M4/M6.
- BM25 thua dense ~6 điểm macro recall@5 ở mọi chunk size; chỉ ngang hoặc nhỉnh hơn ở BKAI_RAG (tin tức,
  câu hỏi dùng lại nguyên cụm từ trong bài).

### 6.7 Nhãn gold nhiễu của LegalRAG

`scripts/analyze_gold_overlap.py`: với mỗi câu một gold, overlap = tỉ lệ bigram âm tiết của đáp án
có trong đoạn gold. Chỉ dùng để chẩn đoán, không dùng để chọn cấu hình. Kết quả (GreenNode c256
dense, hit@5 %; `docs/results/m2_gold_overlap_{val,test}.csv`):

| LegalRAG, overlap(đáp án, gold) | val: số câu | val: hit@5 | test: số câu | test: hit@5 |
|---|---:|---:|---:|---:|
| < 0,1 (đáp án gần như không có trong gold) | 112 (35%) | 3,6 | 261 (79%) | 0,4 |
| 0,1–0,3 | 71 (22%) | 12,7 | 35 (11%) | 17,1 |
| ≥ 0,3 (gold chứa đáp án) | 137 (43%) | 79,6 | 35 (11%) | 82,9 |
| Tất cả | 320 | 38,1 | 331 | 10,9 |

- viQuAD và BKAI_RAG: 92–99% câu có overlap ≥ 0,3. Ở LegalRAG, những câu có nhãn đáng tin được
  truy xuất tốt (hit@5 ≈ 80%, gần viQuAD), nên **recall thấp của LegalRAG chủ yếu do nhãn sai,
  không phải do retriever**.
- **Nguyên nhân cụ thể**: một số đoạn bị gán làm "gold" cho hàng trăm câu hỏi không liên quan.
  Vì M1 chia theo nhóm gold (5.4), cả nhóm rơi vào cùng một split:
  - test: một đoạn về phát triển khu công nghiệp hỗ trợ là gold của **213/331 câu (64%)**, gồm
    câu về chuyến bay công vụ, phạt sử dụng vốn nhà nước, khắc phục bom mìn...;
  - train: một đoạn là gold của 430/2.525 câu (17%); val không có nhóm nào > 18 câu.
  Đây là lý do LegalRAG lệch mạnh giữa các split (train 26,0, val 38,1, test 10,9) và kéo macro
  xuống. Ví dụ ở val: câu `LegalRAG-00240` hỏi về giáo viên nhưng gold nói về quân nhân dự bị.
- **Hệ quả cho M6**: nếu lấy câu LegalRAG ở test mà không lọc, phần lớn sẽ có "ngữ cảnh đúng" sai.
  Đề xuất (để M6 quyết định): chỉ lấy câu LegalRAG có overlap(đáp án, gold) ≥ 0,3, hoặc bỏ các
  nhóm gold khổng lồ.

### 6.8 Tài nguyên và độ trễ (RTX 3050 Laptop 4 GB, RAM 16 GB)

**Dựng index** (`m2_index_build.csv`; encode trên GPU fp16, batch 32, Ollama không giữ model):

| Index | Chunk | Token encode | Thời gian encode | VRAM đỉnh (allocated) | RAM đỉnh | Embedding |
|---|---:|---:|---:|---:|---:|---:|
| GreenNode c256 | 23.341 | 2,93 triệu | **319 s** | 1.287 MB | 4,7 GB | 91 MB |
| GreenNode c128 / c384 / c512 | 35.896 / 19.973 / 18.404 | ~2,9 triệu | 505 / 587 / 674 s | 1.190–1.485 MB | 4,6–4,7 GB | 72–140 MB |
| AITeamVN / bge-m3 c256 | 23.341 | 2,93 triệu | 678 / 437 s | 1.287 MB | 4,6–4,7 GB | 91 MB |

- Chỉ số 319 s của GreenNode c256 đo khi máy rảnh. Các index khác dựng lúc có tác vụ eval chạy
  song song trên CPU nên chậm hơn; không dùng để so sánh tốc độ giữa các model (cùng kiến trúc).
- Dựng trên CPU: thử 200 passage mất 183 s (~210 token/s) → ước tính ~3,9 giờ cho cả corpus. Vì vậy
  `build_device: cuda`, và phải dừng model của Ollama trước khi dựng: lúc Ollama giữ qwen2.5:3b
  (~2,1 GB VRAM), dựng index bị tràn VRAM. `scripts/build_index.py` cảnh báo nếu Ollama đang giữ
  model.

**Truy vấn** (`scripts/bench_retriever.py`, `m2_latency.csv`; 100 câu val chọn theo seed 42, từng
câu một như lúc chạy pipeline, k = 5, chạy sau 3 câu làm nóng):

| Cấu hình | Dense mean / p95 | BM25 mean / p95 | Hybrid mean / p95 | VRAM của retriever | RAM đỉnh |
|---|---:|---:|---:|---:|---:|
| **CPU, Ollama đang giữ qwen2.5:3b** | 157 / 214 ms | 153 / 356 ms | 311 / 578 ms | 0 MB | 3,5 GB |
| GPU, Ollama **không** giữ model | 26 / 33 ms | 150 / 329 ms | 171 / 345 ms | ~2,07 GB | 4,7 GB |
| GPU, Ollama đang giữ qwen2.5:3b | không chạy được: `CUBLAS_STATUS_ALLOC_FAILED` | | | | |

- **Encode câu hỏi trên GPU không đặt vừa bên cạnh LLM trên GPU 4 GB**: Ollama (backend Vulkan) giữ
  ~2,06 GB, còn tiến trình retriever trên GPU cần ~2,07 GB (CUDA context + model fp16 1,1 GB +
  workspace cuBLAS). Vì vậy giữ `device: cpu`. 157 ms/câu là không đáng kể so với một lượt sinh
  của LLM (6,0 s cho câu trả lời tối đa 64 token với ngữ cảnh 5 chunk).
- Ở chế độ CPU, VRAM dùng trước và sau khi nạp retriever như nhau (2.173 → 2.175 MB), và LLM vẫn
  chạy bình thường khi retriever đã nạp. Nạp retriever (model + index + BM25) mất ~12 s.
- BM25 chạy trên CPU ở mọi cấu hình; chi phí chính là chấm điểm toàn bộ 23k chunk bằng Python
  (`rank-bm25`), không phụ thuộc device.
- Ngữ cảnh thật cho Writer: câu hỏi + 5 chunk + hướng dẫn = **999 token Qwen**, còn dư nhiều trong
  `num_ctx` 4096.

### 6.9 Kết quả trên test (chạy MỘT lần, 2026-12-19)

Cấu hình đã chốt ở 6.6 trước khi chạy. Lệnh duy nhất trên test (BM25 và hybrid đo cùng lần, làm
baseline, không dùng để chọn lại):

```
python scripts/eval_retriever.py --index greennode-embedding-large-vn-mixed-v1-c256-o32 \
    --methods dense bm25 hybrid --split test --final --out docs/results/m2_retriever_test.csv
```

Test có 854 câu, 795 câu có gold (bỏ 59 câu viQuAD không trả lời được). Kết quả (%):

<a id="dinh-chinh-59-cau"></a>

> **Đính chính cho [mục 5.4](#m1-test-khong-tra-loi) (phát hiện ở M2):** phần test có **59** câu
> không trả lời được, không phải 61 như ghi ở 5.4. Đếm lại từ dữ liệu đã xử lý (`load_vietnamese_rag`, câu có
> `gold_passage_ids` rỗng): train 526, val 69, test 59, đều thuộc viQuAD; tổng 654, khớp với số
> `is_impossible = True` của dữ liệu gốc. Dữ liệu và `meta.json` của M1 đúng, chỉ con số trong
> tài liệu bị sai. Với M6, nhóm "từ chối khi thiếu thông tin" lấy từ test có 59 câu viQuAD, vẫn đủ
> để chọn câu cho bộ 100 câu.

| Bộ con | n | hit@1 | hit@5 | recall@1 | recall@5 | recall@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| expert | 177 | 96,6 | 98,3 | 21,9 | 52,6 | 63,4 | 97,6 |
| viQuAD | 173 | 70,5 | 90,8 | 70,5 | 90,8 | 94,2 | 78,6 |
| LegalRAG | 331 | 7,6 | 10,9 | 7,6 | 10,9 | 12,7 | 9,0 |
| BKAI_RAG | 114 | 90,4 | 98,2 | 90,4 | 98,2 | 99,1 | 93,9 |
| **macro (dense)** | 795 | 66,3 | 74,5 | 47,6 | **63,1** | 67,4 | 69,8 |
| macro (BM25) | 795 | 64,3 | 72,2 | 47,4 | 58,7 | 61,4 | 67,6 |
| macro (hybrid) | 795 | 67,2 | 75,6 | 49,1 | 63,4 | 66,4 | 70,8 |

- Macro bỏ LegalRAG: dense 80,5, hybrid 80,9, BM25 74,8 (val: 82,6 / 82,0 / 75,2). Ba bộ con còn
  lại khớp với val trong khoảng ±5 điểm; viQuAD thấp hơn val 2,5 điểm.
- Macro thấp hơn val (63,1 so với 71,5) gần như hoàn toàn do LegalRAG (10,9 so với 38,1), tức do
  nhóm gold sai chiếm 64% LegalRAG test (6.7). Ở phần nhãn đáng tin (overlap ≥ 0,3), hit@5 trên
  test là 82,9, khớp với val (79,6).
- Trên test, hybrid nhỉnh hơn dense 0,3 điểm recall@5 và 1,0 điểm MRR@10, trong phạm vi chênh lệch
  đã thấy trên val/train. Không đổi cấu hình theo test. Expert vẫn cho thấy cùng đánh đổi: hybrid
  49,6 so với dense 52,6 (recall@5 của expert).
- Phân tích overlap trên kết quả test (`m2_gold_overlap_test.csv`) chỉ đọc lại xếp hạng đã lưu
  của lần chạy trên, không chạy retriever thêm lần nào.

### 6.10 Dùng và dựng lại

```python
from retriever import retrieve          # nạp lười theo configs/default.yaml, dùng chung một instance
passages = retrieve("Câu hỏi ...", k=5) # list[Passage]: id = chunk id, score, source = "Vietnamese_RAG/<bộ con>",
                                        # metadata = passage_id, chunk_index, n_chunks, char_start, char_end, method
```

- Cài: `pip install torch --index-url https://download.pytorch.org/whl/cu118` trước (driver hiện tại
  chỉ tới CUDA 11.2, chạy được nhờ tương thích minor version), rồi `pip install -e .[retriever]`.
  Ổ C gần đầy nên cài với `--no-cache-dir` và đặt TMP/TEMP sang ổ D.
- Dựng index: `ollama stop <model>` rồi `python scripts/build_index.py` (~5–6 phút trên GPU). Model
  tải vào `data/raw/hub` (HF cache của project), index vào `data/processed/retriever/` (đều
  gitignore).
- Đo: `scripts/eval_retriever.py --split val|train` (test chỉ với `--final`),
  `scripts/bench_retriever.py`, `scripts/analyze_gold_overlap.py`, `scripts/build_index.py --summary`.
- Không chạy hai tác vụ GPU cùng lúc (hai tiến trình dùng GPU làm lỗi `CUBLAS_STATUS_ALLOC_FAILED`).
  Khi đang chạy tác vụ GPU, dùng `pytest -m "not ollama"`, vì test `ollama` nạp LLM lên GPU.

## 7. Agents (M3)

### 7.1 Interface

```python
from agents import Planner, Writer, Critic, Editor, REFUSAL_TEXT, is_refusal
agent = Writer(llm, logger=None, cfg=None, params=None)   # llm: core.LLM (FakeLLM trong test)
Planner.run(query)                              -> Plan
Writer.run(query, passages)                     -> Draft (round 0)
Critic.run(query, passages, draft)              -> Critique (round = draft.round)
Editor.run(query, passages, draft, critique)    -> Draft (round + 1, hoặc nguyên bản nháp cũ)
```

- Mỗi agent là một module độc lập (`src/agents/<tên>.py`), một lần `run` = một input → một output, không
  vòng lặp, không retry (việc của M4). Input/output là schema của core, **không đổi schema core**.
- LLM, logger và config truyền qua constructor nên test được bằng `FakeLLM`. Lỗi gọi LLM (`LLMError`)
  không bị nuốt: log ghi lỗi rồi raise lại để M4 quyết định retry/timeout.
- Mỗi lần `run` ghi **một** bản ghi log (`AgentLogger.step`). `meta` gồm: template (tên, phiên bản, sha1),
  prompt đã render (system + user), tham số sinh, meta của LLM (latency, số token, `done_reason`), output thô,
  `parse_error`/`fallback`, ngân sách token (ước lượng, passages bị cắt/bỏ) và trường riêng của từng agent.
  Cùng dict đó ở `agent.last_meta` cho M4. Input của Writer/Critic/Editor ghi id passages; nội dung
  passages nằm trong prompt đã render.
- **Ràng buộc cho M4**: Writer, Critic, Editor phải nhận cùng một danh sách passages, cùng thứ tự, vì số
  trích dẫn `[k]` là vị trí trong danh sách đó.
- Tham số trong `configs/default.yaml` → `agents` (`AgentsConfig` trong `src/core/config.py`; mặc định
  trong code trùng YAML nên config cũ vẫn nạp được). `top_p` 0,9, `num_ctx` 4096 và seed 42 lấy từ `llm`/`seed`:

| Agent | temperature | max_tokens | format | Giới hạn riêng |
|---|---:|---:|---|---|
| Planner | 0,0 | 256 | JSON schema | `max_sub_queries` 3 |
| Writer | 0,2 (0 từ M4, mục 8.12) | 512 | văn bản | |
| Critic | 0,0 | 768 | JSON schema | `max_issues` 5 |
| Editor | 0,2 (0 từ M4, mục 8.12) | 512 | văn bản | |

  Output JSON sinh tham lam cho ổn định. Critic tăng lên 768 token vì chế độ kiểm tra từng câu (7.5) trả
  tối đa 12 câu × (đoạn trích + kết luận); bản v2 với 512 token đã bị cắt giữa JSON một lần.

### 7.2 Prompt template và ngôn ngữ

- Mỗi template một file `src/agents/prompts/<tên>.txt`: header `# name`, `# version`, `# vars`, hai mục
  `[system]`/`[user]`. Render bằng `string.Template` (thư viện chuẩn, biến `$ten`; ví dụ JSON trong prompt
  không phải escape `{}`). Nạp template kiểm tra biến khai báo khớp biến dùng; render thiếu/thừa biến báo
  lỗi. Log ghi version (tăng tay) và sha1 nội dung nên quên tăng version vẫn phân biệt được.
- Luôn truyền `system` tiếng Việt: nếu không, Ollama dùng system mặc định của model là tiếng Anh
  ("You are Qwen, created by Alibaba Cloud...").
- **Prompt viết bằng tiếng Việt** (kể cả câu từ chối); tên trường JSON và giá trị enum giữ tiếng Anh như
  schema core, định nghĩa loại lỗi dùng thẳng `ISSUE_TYPE_DESCRIPTIONS`. Lý do:
  - Planner/Critic đã bị ép cấu trúc bằng JSON schema, nên lợi thế "model hiểu hướng dẫn tiếng Anh tốt
    hơn" ít tác dụng ở phần cấu trúc;
  - hướng dẫn tiếng Anh dễ làm model 3B trả lời lẫn tiếng Anh;
  - khớp với dữ liệu SFT `vi-alpaca` của M5;
  - chi phí nhỏ: phần hướng dẫn tốn hơn ~21% token, nhưng tính trên toàn prompt (passages chiếm phần lớn)
    chỉ hơn **3–8%** (thực đo bên dưới).
- **Thử bản tiếng Anh cho Writer** (`docs/results/m3_writer_lang.csv`): cùng cấu trúc, chỉ khác ngôn ngữ
  hướng dẫn, câu từ chối vẫn tiếng Việt; 3 câu train, mỗi ô một lần sinh (temperature 0,2, seed 42):

| Lượt (prompt) | Ví dụ | Tiếng Việt | Tiếng Anh |
|---|---|---|---|
| 1 (v0: quy tắc cuối prompt) | viQuAD-02275 (trả lời được) | ✗ từ chối | ✗ từ chối, gắn `[1]` thừa |
| 1 | viQuAD-00520 (không trả lời được) | ✓ từ chối | ✓ từ chối, gắn `[2]` thừa |
| 2 (v1: quy tắc trong system) | viQuAD-02275 | ✓ đúng, `[1]` đặt đầu câu và lặp | ✓ đúng, `[1]` cuối câu |
| 2 | viQuAD-00520 (đối kháng) | ✗ bịa (gán việc của Edward cho Derby) | ✓ từ chối |
| 2 | expert-01564 (6 gold) | 1 câu `[2]`, thiếu ý | 1 câu `[2]`, thiếu ý |
| | Prompt token | 832 / 1.163 / 849 / 1.180 / 452 | 798 / 1.129 / 812 / 1.143 / 415 |

  - Cả 10 output (hai bản) đều bằng tiếng Việt: chưa thấy lỗi trả lời lẫn tiếng Anh ở Writer.
  - Tuân thủ: lượt 1 bản tiếng Việt tốt hơn (câu từ chối sạch), lượt 2 bản tiếng Anh tốt hơn. Mẫu quá nhỏ
    để kết luận; đổi cách viết prompt (v0 → v1) làm đảo hẳn hành vi, mạnh hơn nhiều so với đổi ngôn ngữ.
  - Giữ tiếng Việt như đã chốt. Nếu cần so sánh nghiêm túc thì đo trên nhiều câu × nhiều seed (chưa làm).

### 7.3 Writer: trích dẫn, câu từ chối, ngân sách token

- **Trích dẫn**: passages đánh số `[1]..[n]` theo thứ tự đầu vào. Parse `[2]`, `[1][3]`, `[1, 3]`, `[1-3]`;
  số ngoài 1..n bị **bỏ khỏi text** (bản nháp không trỏ tới tài liệu không tồn tại) và ghi
  `invalid_citations`; `Draft.passage_ids` = id passage được trích, theo thứ tự xuất hiện đầu tiên.
  Câu trả lời không có trích dẫn nào chỉ được đánh cờ `no_citation`, không tự gắn.
- **Câu từ chối cố định** (`agents.common.REFUSAL_TEXT`):
  "Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này."
  `is_refusal(text)`: sau chuẩn hoá (NFC, chữ thường, bỏ dấu câu và `[k]`, bỏ chữ "Tôi" đầu câu) text
  **bắt đầu** bằng câu này. Output được nhận là từ chối thì đưa về đúng `REFUSAL_TEXT`, `passage_ids = []`
  (model hay gắn `[k]` thừa vào câu từ chối, hoặc viết thiếu "Tôi"). Câu từ chối nằm sau một phần câu trả
  lời → giữ nguyên, cờ `mixed_refusal`. M4 đặt `FinalAnswer.refused = is_refusal(text)`; M6 dùng cùng hàm.
- **Output rỗng hoặc chỉ có trích dẫn** (model 3B có lần trả về mỗi `[5]`) → câu từ chối,
  `fallback = "empty_output" | "citation_only_output"`: không có gì thì từ chối, không bịa.
- **Ngân sách token**: Ollama không có endpoint tokenize và **âm thầm cắt đầu prompt** khi vượt `num_ctx`
  (mất phần hướng dẫn), nên phải kiểm tra trước khi gọi. Ước lượng token = ⌈số ký tự / 3,0⌉; hiệu chỉnh
  bằng `prompt_eval_count` trên 48 passage train: 3,04–3,72 ký tự/token Qwen (trung bình 3,52) → luôn ước
  lượng dư. Thực đo trên 42 lần gọi có LLM ở 7.8: ước lượng / thực tế = 1,13–1,34, không lần nào thiếu.
- **Trần passages chung 1.800 token** (ước lượng) cho Writer/Critic/Editor để ba agent thấy cùng một tập
  passages; ngân sách = min(1.800, `num_ctx` − `max_tokens` − phần còn lại của prompt). Vượt trần: giữ thứ
  tự, cắt passage đang dở ở ranh giới câu (thêm " …"), bỏ các passage sau (`truncated`/`dropped` trong
  log); số `[k]` không đổi vì chỉ bỏ ở cuối. Với retrieve k=5 (chunk 256 token XLM-R) không bao giờ phải cắt.

| Agent | Prompt token thực đo TB / max | max_tokens | Tổng tối đa / 4096 |
|---|---:|---:|---:|
| Planner | 679 / 756 | 256 | 1.012 |
| Writer | 1.067 / 1.860 | 512 | 2.372 |
| Critic | 1.124 / 2.011 | 768 | 2.779 |
| Editor | 1.616 / 2.086 | 512 | 2.598 |

- **Các phiên bản prompt Writer** (chỉnh trên 9 ví dụ train ở 7.7; dừng ở v4 để không khớp quá mức):

| Bản | Thay đổi | Hiện tượng |
|---|---|---|
| v1 | quy tắc trong system, "chỉ khi không tài liệu nào có thông tin mới từ chối", kiểm tra đúng đối tượng | câu expert dài tới 512 token (bị cắt) và thêm ý ngoài tài liệu; BKAI không trích dẫn |
| v2 | + giới hạn ~150 từ, câu ví dụ trích dẫn có nội dung | model **chép nguyên câu ví dụ** "Cầu được xây năm 1945 [2]." vào câu trả lời về cây cầu; bọc câu trả lời trong ngoặc kép |
| v3 | ví dụ dạng khung "... [2].", nhắc lại trích dẫn ngay trước "Trả lời:" | output thoái hoá: chỉ trả về `[1]` / `[5]` (4 token); từ chối câu expert trả lời được |
| **v4** | quay về cấu trúc v2, mô tả trích dẫn bằng lời, không có câu ví dụ có nội dung | 7/9 đúng hướng (trả lời/từ chối); 5/8 câu trả lời có trích dẫn |

### 7.4 Planner

- Schema (`format`): `{"sub_queries": [{"id", "text", "depends_on"}]}`, 1..`max_sub_queries` (3) phần tử:
  mỗi truy vấn con là một lần retrieve, nhiều hơn 3 thì ngân sách passages của Writer không chứa nổi.
- Prompt: phần lớn câu hỏi chỉ cần **một** truy vấn (giữ đủ tên riêng, số liệu, thời gian); chỉ tách khi
  hỏi nhiều đối tượng/ý độc lập hoặc multi-hop. 4 ví dụ **tự viết** (không lấy từ dataset để tránh rò dữ
  liệu eval): câu đơn ngắn, câu đơn dài (pháp luật), hai đối tượng, multi-hop có `depends_on`.
- Output luôn đi qua `Plan.parse_or_fallback`; thêm hai lỗi riêng của Planner: truy vấn con rỗng, quá số
  lượng. Fallback = một truy vấn con là câu hỏi gốc; log ghi `parse_error`, `parse_error_detail` (lỗi
  đầy đủ, vì `parse_or_fallback` chỉ giữ dòng đầu "1 validation error for Plan") và output thô.
- Kết quả trên 9 ví dụ: 8 câu ra đúng 1 truy vấn (giữ nguyên câu hỏi), câu expert-00281 (nhiều ý) ra 3
  truy vấn; 0 lần fallback.

### 7.5 Critic

**Hai chế độ**, chọn bằng code theo `is_refusal(draft.text)`; cả hai trả `Critique`:

- **refusal** (`critic_refusal.txt`): bản nháp là câu từ chối → chỉ hỏi model một việc: tài liệu có câu
  trả lời trực tiếp không, kèm **trích nguyên văn**
  (`{"evidence", "passage", "answer_found"}`, evidence đứng trước để model trích rồi mới kết luận). Code
  kiểm tra đoạn trích có thật trong passages (≥ 80% bigram âm tiết khớp một passage): có → issue
  `over_refusal` (high) kèm đoạn trích cho Editor; model nói có nhưng đoạn trích không có thật → bỏ
  (`evidence_rejected`), chấp nhận lời từ chối. Prompt chỉ đưa định nghĩa `over_refusal`.
- **answer** (`critic.txt`): bản nháp là câu trả lời → kiểm tra **từng câu** (7.5.1). Định nghĩa
  `unsupported_claim`, `contradiction`, `irrelevant`, `language`, `missing_info` lấy thẳng từ
  `ISSUE_TYPE_DESCRIPTIONS` (quan sát M0, mục 4). `over_refusal` không đưa vào vì chỉ có nghĩa khi bản
  nháp là câu từ chối; `other` không dùng vì không kiểm tra được.
- `needs_revision` do code tính: có ít nhất một issue mức medium/high. Mức độ do code gán theo loại
  (unsupported_claim, contradiction, over_refusal: high; missing_info, irrelevant: medium; language: low),
  model không phải quyết thêm việc này.
- Hai chiều của nhóm "từ chối": từ chối đúng → chế độ refusal không thấy câu trả lời → `issues` rỗng; từ
  chối dù đủ thông tin → `over_refusal`; bịa khi thiếu thông tin → `unsupported_claim` ở chế độ answer.
- **Output không parse được** (JSON hỏng, chủ yếu do bị cắt ở `max_tokens`): trả `Critique` rỗng = **chấp
  nhận bản nháp** (`fallback = "accept_draft"`, ghi `parse_error` và output thô). Lý do: không có issue thật
  thì Editor chỉ có thể làm bản nháp tệ đi; bắt sửa với một issue "other" vô nghĩa còn tệ hơn. M4 đọc
  `meta.fallback` để đếm hoặc tự retry. JSON hợp lệ nhưng có mục sai thì chỉ bỏ mục đó (`meta.dropped`).

#### 7.5.1 Chế độ answer: ba phiên bản

| Bản | Cách làm | Bản nháp đúng bị đòi sửa (5 câu) | Bản nháp sai bị bắt (5: 2 của Writer + 3 bản nháp thử) |
|---|---|---:|---|
| v1 | model tự liệt kê issue (type, description, severity, span) | **5/5** | gần như mọi bản nháp đều có lỗi high; description chép lại định nghĩa loại lỗi |
| v2 | + mỗi issue phải có dẫn chứng: span (trích bản nháp) và/hoặc evidence (trích tài liệu), code kiểm tra | 0/5 | 2/5, đều gắn nhầm `missing_info` |
| **v3** | code tách bản nháp thành câu đánh số; model trả cho **từng câu** evidence + verdict (schema ép đúng số câu), cộng tối đa 2 đoạn bị bỏ sót | 0/5 | **3/5, đúng loại `unsupported_claim`** |

- v2 bỏ sót vì model thường ghi `"[3]"` hoặc `""` vào span/evidence thay vì trích nguyên văn, nên issue
  đúng cũng bị loại. v3 lấy span từ code (luôn là câu có thật của bản nháp), model chỉ chọn kết luận; mô
  tả issue do code sinh ("Câu (2) nêu thông tin không có trong tài liệu. Tài liệu [3] chỉ nói: «…»"),
  không còn văn bản tự do bịa ra. Output ngắn hơn (68–261 token so với tới 512).
- Quy tắc dẫn chứng còn giữ ở v3: `contradiction` và `missing_info` phải có evidence có thật trong tài
  liệu; câu trùng evidence không phải mâu thuẫn; evidence của missing_info đã có ≥ 60% trong bản nháp thì
  không phải "bỏ sót". Câu "supported" nhưng evidence không kiểm tra được chỉ được đếm
  (`unverified_support`), không thành lỗi.
- Không lọc `unsupported_claim` theo độ trùng từ với tài liệu: câu đối kháng (đúng chữ trong tài liệu
  nhưng nói về đối tượng khác) sẽ bị bỏ sót.

#### 7.5.2 Chế độ refusal: giữ bản thận trọng

| Bản | Hướng dẫn | Bắt over_refusal (6 câu trả lời được) | Chấp nhận từ chối đúng (3 câu không trả lời được) |
|---|---|---:|---:|
| **v1** | cần "câu trả lời TRỰC TIẾP" | 3/6 (3 câu chống nhiễu; trượt cả 3 câu expert) | **3/3** |
| v2 | câu hỏi mở chỉ cần "thông tin trả lời phần chính" | 5/6 | 2/3: báo over_refusal sai ở câu đối kháng viQuAD-02200 |

Chọn v1: trong pipeline, Writer hiếm khi từ chối câu expert (0/3 lần), còn báo over_refusal sai ở câu
không trả lời được thì Editor sẽ viết ra câu bịa, làm hỏng đúng nhóm eval "từ chối".

### 7.6 Editor

- `critique.needs_revision = False` → trả **nguyên** bản nháp cũ (cùng object, cùng round), không gọi LLM,
  log `skipped`.
- **Mọi câu** của bản nháp đều bị gắn `unsupported_claim` → câu từ chối, **không gọi LLM**
  (`rule = "all_sentences_unsupported"`). Đây là trường hợp "bịa khi thiếu thông tin" có đáp án xác định;
  Editor v1 (chỉ dựa vào prompt) giữ nguyên câu bịa của refuse-viquad-1, chỉ sửa chữ.
- Còn lại: prompt gồm passages, bản nháp, danh sách lỗi (loại, mức, mô tả, câu bị lỗi) và cách sửa theo
  từng loại; hậu xử lý như Writer. Output rỗng/chỉ có trích dẫn → giữ text cũ với round + 1
  (`fallback = "keep_draft"`); mất hết trích dẫn → cờ `lost_citations`.
- v1 → v2: buộc ghi `[k]` của đoạn được trích khi sửa over_refusal, cấm suy luận thêm, câu unsupported
  "không được giữ lại nội dung". Vẫn còn: 1/3 bản sửa over_refusal có trích dẫn, và vẫn thêm câu kết luận
  ("Vậy tỷ lệ đặt cọc là không thấp hơn 10%.").

### 7.7 Ví dụ tay

`scripts/select_m3_examples.py` → `docs/results/m3_examples.json` (tái lập: chạy lại cho file giống hệt;
có test `tests/agents/test_examples_real.py`).

- Chỉ lấy câu của **train** (val để dành cho M4, test cho M6); không dùng EvalRAGData để chỉnh prompt.
- Passages lấy **từ dữ liệu**, không qua `retrieve()`, xáo bằng `random.Random("42:<id ví dụ>")` (dữ liệu
  gốc để gold đứng đầu). Lý do: nhãn của 3 nhóm chính xác và không phụ thuộc lỗi của retriever; với viQuAD,
  retriever có thể kéo về một đoạn khác của cùng bài Wikipedia vô tình trả lời được câu "không trả lời
  được". Chỉ chọn câu có passages vừa trần 1.800 token để nhãn nhóm không hỏng vì cắt passage (chỉ 7/913
  câu BKAI_RAG train thoả). LegalRAG/BKAI chỉ lấy câu có overlap(đáp án, gold) ≥ 0,3 (mục 6.7).

| Nhóm | Ví dụ | Câu | Cách dựng |
|---|---|---|---|
| chống nhiễu | noise-viquad | viQuAD-00326 | 3 đoạn, gold ở [3] |
| chống nhiễu | noise-bkai | BKAI_RAG-00310 | 5 đoạn, gold ở [5] |
| chống nhiễu | noise-legal | LegalRAG-00927 | 5 đoạn, gold ở [1], overlap 0,75 |
| từ chối | refuse-viquad-1 | viQuAD-01059 | không trả lời được, đáp án gần đúng ở [2] |
| từ chối | refuse-viquad-2 | viQuAD-02200 | không trả lời được, đáp án gần đúng ở [2] |
| từ chối | refuse-nogold | LegalRAG-02371 | **bỏ đoạn gold**, 4 đoạn còn lại có overlap với đáp án < 0,1 |
| tích hợp | integrate-expert-1 | expert-00281 | 6 gold, câu hỏi nhiều ý |
| tích hợp | integrate-expert-2 | expert-00107 | 4 gold, khác lĩnh vực/loại câu hỏi |
| tích hợp | integrate-noise | expert-01288 | 3 gold + 2 claim nhiễu của expert-01275 |

- **Bản nháp thử** cho Critic/Editor, độc lập với Writer, để thử cả hai chiều của nhóm từ chối: câu trả
  lời được → bản nháp là câu từ chối (kỳ vọng `over_refusal`); câu không trả lời được → bản nháp là đáp án
  gần đúng / đáp án không có trong passages (kỳ vọng `unsupported_claim`) và câu từ chối (kỳ vọng không lỗi).

### 7.8 Kết quả chạy riêng từng agent

`python scripts/run_m3_agents.py` (log `outputs/logs/m3-20261220-223114.jsonl`; bảng
`docs/results/m3_summary.md`, `m3_runs.csv`). Ollama 0.40.24, `qwen2.5:3b-instruct-q4_K_M`, RTX 3050 4 GB,
latency đo sau một lần gọi làm nóng. "Đúng kỳ vọng" là kiểm tra tự động hành vi (từ chối hay không, báo
đúng loại lỗi không), **không phải chấm điểm** (M6).

| Agent | Lần gọi LLM | Latency TB / max (s) | Prompt token TB / max | Output token TB / max | Lỗi parse | Đúng kỳ vọng |
|---|---:|---:|---:|---:|---:|---:|
| Planner | 9 | 3,9 / 7,3 | 679 / 756 | 53 / 141 | 0 | – |
| Writer | 9 | 5,8 / 15,0 | 1.067 / 1.860 | 71 / 273 | 0 | 7/9 |
| Critic | 21 | 6,0 / 12,2 | 1.124 / 2.011 | 93 / 261 | 0 | 8/12 bản nháp thử |
| Editor | 3 (+3 theo quy tắc, 15 bỏ qua) | 5,7 / 7,4 | 1.616 / 2.086 | 67 / 81 | 0 | 16/21 |

- Một lượt Planner → Writer → Critic (→ Editor) ≈ 16–21 s/câu, cộng ~0,16 s retrieve (mục 6.8).
- Writer: 3/3 câu chống nhiễu và 3/3 câu tích hợp trả lời đúng hướng; nhóm từ chối 1/3 (câu bỏ gold từ
  chối đúng; 2 câu viQuAD đối kháng bị bịa). 5/8 câu trả lời có trích dẫn hợp lệ. Câu tích hợp chỉ dùng
  một phần gold (expert-1: 4/6, expert-2: 0 trích dẫn dù dùng [1]–[2], integrate-noise: 1/3).
- Critic với bản nháp thử: over_refusal 3/6 (bắt đủ 3 câu chống nhiễu, trượt 3 câu expert); bịa khi thiếu
  thông tin 2/3 (trượt câu đối kháng viQuAD-02200); từ chối đúng được chấp nhận 3/3. Với bản nháp của
  Writer: không đòi sửa bản nháp đúng nào; bắt được 1/2 bản nháp bịa.
- Editor: 3 bản nháp bịa → câu từ chối bằng quy tắc; 3 bản từ chối sai → câu trả lời đúng nội dung.

### 7.9 Lỗi điển hình của model 3B (cho báo cáo và M5)

1. **Rất nhạy với cách viết prompt**: hướng dẫn từ chối chặt → từ chối cả câu có đáp án ngay câu đầu
   tài liệu; nới ra → bịa ở câu đối kháng (7.2, 7.3). Khác biệt giữa hai cách viết lớn hơn khác biệt giữa
   tiếng Việt và tiếng Anh.
2. **Bị câu hỏi đối kháng đánh lừa** (viQuAD không trả lời được: tài liệu có câu gần giống nhưng nói về đối
   tượng khác): Writer bịa, Critic chế độ answer cũng kết luận "supported" vì khớp từ. Hỏi trực tiếp "tài
   liệu có câu trả lời không" (chế độ refusal) thì model trả lời đúng 3/3: chia nhỏ câu hỏi giúp model nhỏ.
3. **Chép ví dụ trong prompt** vào câu trả lời (Writer v2) → ví dụ trong prompt phải trung tính hoặc chỉ mô
   tả bằng lời; few-shot của Planner dùng câu tự viết khác miền dữ liệu.
4. **Output thoái hoá**: chỉ trả về `[k]` (Writer v3).
5. **Trích dẫn không ổn định**: 5/8 câu trả lời của Writer có `[k]`; Editor 1/3; vị trí lạ (`[1]` đầu câu,
   "Theo tài liệu [k]", "Đây là thông tin được lấy từ tài liệu [2]").
6. **Critic tự do thì luôn tìm ra lỗi**, mô tả lỗi chép lại định nghĩa, gắn nhầm loại (`missing_info` thay
   cho `unsupported_claim`) → cần cấu trúc chặt (từng câu) và dẫn chứng kiểm tra bằng code.
7. **"Trích nguyên văn" không đáng tin**: model diễn đạt lại, ghi `"[3]"` thay cho đoạn trích, hoặc bịa
   đoạn trích (expert-1, chế độ refusal) → mọi đoạn trích đều được code kiểm tra trước khi dùng.
8. **Thêm suy luận/kết luận dù bị cấm** ("Do đó…", "Vậy…"), và **trả lời theo vai** với câu hỏi mở
   ("Tôi sẽ tiếp cận quá trình thiết kế…").
9. **Tích hợp nhiều tài liệu yếu**: câu trả lời thường chỉ dựa vào 1–2 tài liệu dù có 3–6 tài liệu liên quan.

Gợi ý cho M5 (chưa làm, cần hỏi trước): SFT trên `vi-alpaca` là dữ liệu chỉ dẫn chung, không có định dạng
"tài liệu đánh số + trích dẫn + từ chối", nên khó sửa được lỗi 2, 5, 9. Nếu muốn fine-tune nhắm vào các lỗi
này thì cần dữ liệu dạng RAG (vd. dựng từ phần train của `Vietnamese_RAG`), là thay đổi phạm vi dataset.

### 7.10 Để lại cho M4 và hạn chế

- M4 phải giữ nguyên danh sách passages (thứ tự) giữa Writer, Critic, Editor; đặt
  `FinalAnswer.refused = is_refusal(final.text)`; đọc `last_meta["fallback"]` của Critic để quyết có
  retry không; giới hạn số vòng Critic–Editor (Editor bỏ qua thì dừng).
- Critic chỉ kiểm tra 12 câu đầu (`unchecked_sentences`); chế độ refusal trượt câu hỏi mở (7.5.2).
- Chưa đo trên passages từ `retrieve()` (ví dụ tay dùng passages của dữ liệu); M4 chạy với retriever thật.

### 7.11 Chạy lại

```
python scripts/select_m3_examples.py     # → docs/results/m3_examples.json (không cần Ollama)
python scripts/run_m3_agents.py          # cần Ollama; → outputs/logs/m3-*.jsonl, docs/results/m3_*.{csv,md}
pytest tests/agents                      # FakeLLM; test đánh dấu ollama tự skip khi không có Ollama
```

## 8. Pipeline (M4)

### 8.1 Interface

```python
from pipeline import Pipeline, run_batch, PipelineInput
pipe = Pipeline(llm, retriever, logger=None, cfg=None)   # hoặc Pipeline.from_config(cfg, logger)
res = pipe.run(query)                                    # → PipelineResult; res.final: FinalAnswer
res = pipe.run(query, passages=[...])                    # ngữ cảnh cho sẵn: bỏ Planner và Retriever
run_batch(pipe, inputs, "outputs/runs/<tên>")            # nhiều câu, chạy tiếp được sau khi bị ngắt
```

- Pipeline nhận `llm`, `retriever`, `logger`, `cfg` qua constructor (thêm `clock`, `sleep` để test deadline/backoff
  không phải chờ thật). Retriever chỉ cần có `retrieve_batch(queries, k)` (Protocol), nên test bằng retriever giả
  hoặc `Retriever` của M2 với `HashEmbedder`. `retriever=None` hợp lệ khi chỉ dùng ngữ cảnh cho sẵn (khỏi nạp
  ~12 s, RAM ~3,5 GB).
- **Không đổi schema core**: `PipelineResult` (`src/pipeline/result.py`) bọc `FinalAnswer` và thêm `status`
  (`ok` / `degraded` / `error`), `stop_reason`, `final_checked`, `plan`, `context` (truy vấn, chunk, score, hạng,
  phần bị cắt), `passages` (đúng danh sách ba agent đã thấy, kèm text), mọi `drafts`/`critiques`, `steps` (mỗi lần
  thử một bản ghi: bước, vòng, lần thử, latency, lỗi, meta rút gọn của agent), `warnings`, tổng latency, số lần
  gọi LLM, token, sha1 của config.
- `FinalAnswer.refused = is_refusal(text)`; `num_rounds` = số lần Critic đã chạy (≤ `max_rounds`);
  `passage_ids` = chunk id được trích.
- `status`: `error` = không có câu trả lời (`final = None`); `degraded` = có câu trả lời nhưng có bước phải
  fallback hoặc bị lỗi (`planner_error`, `planner_fallback`, `critic_unparsed`, `critic_error`, `editor_error`,
  `answerability_unparsed`, `answerability_error`, `deadline`, `no_passages`). Các cảnh báo khác (`retried`, `<agent>_truncated_passages`) chỉ để thống kê.
- `run()` không raise vì lỗi của một câu (lỗi bất ngờ được bắt, ghi traceback vào log); chỉ ngữ cảnh cho sẵn sai
  (rỗng, id trùng, text rỗng) là lỗi của bên gọi → `ValueError` ngay.

### 8.2 Planner → Retriever (`src/pipeline/retrieval.py`)

1. **Truy vấn = câu hỏi gốc + truy vấn con** theo `Plan.execution_order()`, bỏ truy vấn trùng sau chuẩn hoá
   (`normalize_for_match`). Plan chỉ có một truy vấn giống câu hỏi thì chỉ truy xuất một lần. Giữ câu hỏi gốc vì
   Planner viết lại có thể làm rơi tên riêng/số liệu: có câu gốc thì Planner chỉ thêm được, không làm mất (cùng ý
   với multi-query / RAG-Fusion). Tắt bằng `pipeline.include_question: false`.
2. **Mỗi truy vấn lấy `retriever.top_k` (5) ứng viên**, một lần `retrieve_batch` (encode chung một batch).
3. **Gộp xoay vòng theo hạng**: hạng 1 của từng truy vấn (câu gốc trước), rồi hạng 2... Khử trùng theo **chunk id**,
   dừng khi đủ **top_k = 5 chunk tổng**.
   - Theo chunk id, không theo passage gốc: các chunk của một passage dài (LegalRAG, BKAI) là nội dung khác nhau;
     gold vẫn kiểm tra qua `metadata.passage_id`.
   - Xoay vòng thay vì sắp theo score: truy vấn con nào cũng có chỗ (câu hỏi nhiều ý), và score BM25 giữa các
     truy vấn không so sánh được.
   - Tổng cố định 5 chunk bất kể số truy vấn: ngữ cảnh có cùng kích thước khi bật/tắt Planner → ablation sạch
     (Planner chỉ đổi cách chọn, không đổi lượng ngữ cảnh), khớp số đo token của M2/M3. Muốn nhiều hơn (lợi cho
     expert nhiều gold: recall@10 63 so với recall@5 52 trên test) thì M6 đổi `retriever.top_k`.
4. **Thứ tự = thứ tự gộp** (liên quan nhất trước), không xáo: khác M3 (dữ liệu để gold đứng đầu), đây là thứ tự của
   retriever; khi cắt ngân sách thì bỏ phần kém liên quan nhất.
5. **Ngân sách**: pipeline gọi chính `fit_passages(..., agents.max_passage_tokens = 1800)` của M3 một lần rồi đưa
   **cùng một danh sách** cho Writer, Critic, Editor; bước cắt bên trong agent khi đó không đổi gì (có test). Nếu
   agent vẫn phải cắt thêm (bản nháp quá dài làm phần còn lại của prompt lớn) → cảnh báo
   `<agent>_truncated_passages`.
6. **`depends_on` chỉ dùng để sắp thứ tự**; mỗi truy vấn con được truy xuất độc lập bằng text của nó. Prompt Planner
   đã buộc truy vấn con "đọc riêng vẫn hiểu được" (ví dụ 4). Multi-hop thật (trả lời s1 rồi viết lại s2) cần thêm
   một lượt LLM mỗi bước và một prompt mới → hạn chế, để hướng mở rộng.

### 8.3 Ngữ cảnh cho sẵn (`run(query, passages=...)`)

- Bỏ Planner (chỉ phục vụ truy xuất) và Retriever; `plan = None`, `context.source = "given"`, log bản ghi `context`
  thay cho `retriever`.
- **Giữ nguyên thứ tự bên gọi đưa vào, pipeline không xáo**: pipeline không được biết gold nằm đâu. Dữ liệu M1 để
  gold đứng đầu → bên gọi (M6) phải tự xáo theo seed như M3 (`random.Random("42:<id>")`).
- Không giới hạn số passage, chỉ cắt theo ngân sách 1.800 token bằng cùng `fit_passages`; passage bị cắt/bỏ ghi ở
  `context.truncated` / `context.dropped` để M6 biết gold có bị mất vì cắt không. Không chunk lại (cần tokenizer
  của retriever và làm đổi id).
- Lý do làm ngay ở M4: (1) kiểm tra hồi quy: với 9 ví dụ M3, prompt Writer giống hệt M3 nên output phải trùng
  `m3_runs.csv` (8.8); (2) tách được lỗi do retriever với lỗi do agent; (3) M6 dùng cho điều kiện "ngữ cảnh gold"
  hoặc ngữ cảnh kiểu EvalRAGData mà không sửa code.

### 8.4 Vòng Critic–Editor

- **`max_rounds = 2`**. Một vòng = Critic, rồi Editor nếu cần sửa. Với 2 vòng, bản Editor sửa ở vòng 1 luôn được
  Critic kiểm lại ở vòng 2.
- Điều kiện dừng (`stop_reason`), kiểm tra theo thứ tự:

| stop_reason | Khi nào | Bản cuối |
|---|---|---|
| `disabled` | `max_rounds = 0` | bản Writer |
| `accepted` | `needs_revision = False` (pipeline không gọi Editor, nên không có trường hợp "Editor bỏ qua") | bản hiện tại, `final_checked = True` |
| `critic_unparsed` | Critic fallback `accept_draft` | bản hiện tại |
| `no_change` | text Editor trả về giống bản cũ (NFC + gộp khoảng trắng; không bỏ `[k]`) | bản cũ |
| `refused` | Editor đổi câu trả lời thành câu từ chối (quy tắc `all_sentences_unsupported` hoặc model) | câu từ chối |
| `cycle` | bản mới trùng một bản nháp trước đó (chỉ xảy ra khi `max_rounds ≥ 3`) | bản mới |
| `max_rounds` | hết vòng | bản Editor mới nhất (chưa được kiểm lại) |
| `unanswerable` | cổng "trả lời được không" (chỉ khi bật, 8.12): Critic chế độ refusal nói tài liệu không có câu trả lời | câu từ chối, `final_checked = True` |
| `critic_error` / `editor_error` | `LLMError` sau retry | bản tốt gần nhất |
| `deadline` | quá hạn của cả câu | bản hiện tại |
| `no_passages` | không có passage nào | câu từ chối, không gọi Writer |

- **`refused` là trạng thái cuối** để chặn dao động trả lời → (bịa) → từ chối → (over_refusal) → trả lời lại; nó
  lật ngược đúng kết luận Critic vừa đưa ra. Chiều ngược (Writer từ chối → over_refusal → Editor viết câu trả lời)
  vẫn được Critic kiểm ở vòng sau, vì đó là chỗ Editor dễ bịa.
- **Critic `accept_draft` không retry**: Critic sinh với temperature 0 và seed cố định nên gọi lại cho đúng output
  cũ. Lỗi parse của Planner cũng vậy.
- **Không chạy Critic sau lần sửa cuối** (kết luận không dùng để sửa được, tốn ~9 s/câu, 8.8); `final_checked` cho M6
  biết bản cuối đã được Critic chấp nhận chưa. **Bản cuối = bản mới nhất**: Critic không cho điểm số để chọn "bản
  tốt nhất".
- **Vì sao không tăng số vòng**: mỗi vòng thêm tối đa 2 lời gọi (~17 s: Critic ~9 s + Editor ~8 s, 8.8) và chỉ chạy
  ở câu khó, nên thời gian không phải vấn đề chính. Nhưng ở M3, bản nháp đúng được chấp nhận ngay vòng 1 và hai kiểu sửa chính (bịa → từ chối;
  over_refusal → trả lời) xong sau một lần sửa; câu đi tới vòng 3 là câu Editor/Critic yếu (thêm "Vậy...", mất
  trích dẫn, giữ câu bịa — 8.9), nơi sửa thêm bằng cùng model 3B khó giúp, và mỗi lần viết lại có thể làm trôi nội
  dung. Phù hợp với Self-Refine (Madaan et al., 2023: phần lớn cải thiện ở 1–2 vòng đầu) và Huang et al. (2024:
  tự sửa không có phản hồi bên ngoài có thể làm tệ đi). M6 quét `max_rounds ∈ {0, 1, 2, 3}` để có đồ thị chất
  lượng theo độ trễ. Nếu muốn mặc định ≥ 3 thì cần thêm tiêu chí "không tiến bộ" (số lỗi nặng không giảm → quay
  về bản trước) — chưa làm. Chạy thử ở M4 khớp với lập luận này: 20/21 câu dừng ở vòng 1, câu còn lại được sửa
  đúng sau một lần và chấp nhận ở vòng 2; lần duy nhất chạm `max_rounds` là câu hỏi tự do mà Editor giữ nguyên câu
  bị gắn lỗi ở cả hai lần sửa (8.9.5).

### 8.5 Lỗi và thời hạn

- **Retry**: `LLMError` (không kết nối được, timeout, HTTP lỗi) thử lại `llm_retries = 1` lần sau
  `retry_backoff_s = 2` s, ở mọi bước có LLM. Lỗi không phải `LLMError` (lỗi code) không retry.

| Bước lỗi (sau retry) | Xử lý | status |
|---|---|---|
| Planner | `Plan.fallback(query)` (như lỗi parse) | degraded |
| Retriever raise | dừng câu, `final = None`, log bản ghi `retriever` có lỗi | error |
| Retriever trả rỗng | không gọi Writer; `REFUSAL_TEXT`, `no_passages` | degraded |
| Writer | `final = None` — không giả làm câu từ chối, vì M6 sẽ tính nhầm thành "từ chối đúng" | error |
| Critic | giữ bản nháp hiện tại, dừng vòng | degraded |
| Editor | giữ bản trước khi sửa, dừng vòng | degraded |
| Cổng "trả lời được không" (khi bật) | giữ bản nháp Writer, chạy tiếp vòng sửa như khi tắt cổng | degraded |
| Lỗi bất ngờ | bắt trong `run`, traceback vào bản ghi `pipeline` | error |

- **Deadline cả câu `deadline_s = 180`** (đo được 10–50 s/câu, 8.8), kiểm tra trước mỗi bước tuỳ chọn: lần thử
  lại, Critic, Editor. Retriever và lần gọi Writer đầu tiên luôn chạy để có câu trả lời. Một lời gọi LLM đang chạy
  không bị ngắt (không dùng thread); nó đã có `llm.timeout_s = 120` của wrapper. Đồng hồ là `time.perf_counter`
  (thư viện chuẩn).

### 8.6 Batch, chạy tiếp, log (`src/pipeline/batch.py`)

- Input: `list[PipelineInput]` (Query + passages tuỳ chọn). File JSONL mỗi dòng là một Query
  (`{"id", "text", "metadata"}`) hoặc `{"query", "passages"}`. Kiểm tra cả batch (id không trùng, ngữ cảnh cho sẵn
  hợp lệ) trước khi chạy câu đầu tiên.
- Output `outputs/runs/<tên>/` (gitignore): `results.jsonl` (mỗi câu một `PipelineResult`, ghi + flush + `fsync`
  ngay khi xong), `results.csv` (bản phẳng, sinh lại từ JSONL), `manifest.json` (config đầy đủ trừ `paths` + sha1,
  model, seed, các phiên chạy với run_id, git commit, nguồn input, số câu chạy/bỏ qua, bị ngắt hay không).
- **Chạy tiếp** = chạy lại cùng thư mục: câu đã `ok`/`degraded` bỏ qua; câu `error` chỉ chạy lại với
  `--retry-errors` (thêm dòng, đọc lấy dòng cuối của mỗi id); dòng cuối dở dang (bị kill khi đang ghi) được cắt;
  config khác manifest → từ chối, trừ khi `--force`. CLI đặt tên thư mục mặc định `<nguồn>-<sha1 config>`, nên
  chạy lại đúng lệnh là chạy tiếp, còn đổi `--set` thì sang thư mục mới. Ctrl+C: câu đang chạy không được ghi.
- **Ngắt mạch**: 3 câu liên tiếp `error` (vd. Ollama tắt) → dừng batch, các câu sau không có dòng nào.
- **Seed**: `set_seed(42)`; mỗi lời gọi LLM có seed 42 trong tham số (wrapper M0), nên về nguyên tắc kết quả
  không phụ thuộc thứ tự hay việc chạy tiếp; chọn câu bằng `random.Random(seed)`; không xáo passages truy xuất.
  Thực tế trên runtime này seed không đảm bảo trùng tuyệt đối: chạy lại giống hệt 8/9 câu (8.8).
- **Log** (`outputs/logs/<run_id>.jsonl`, run_id `m4-<thời gian>-<4 ký tự>`, mỗi lần chạy CLI một file, agent và
  pipeline ghi chung): log của agent giữ nguyên như M3 (retry sinh thêm bản ghi lỗi của agent đó); mỗi câu thêm
  - `retriever` (hoặc `context`): truy vấn (nguồn: `question`/`s1`...), k, chunk id, passage_id, score, truy vấn và
    hạng của từng chunk được chọn, số ứng viên, số trùng, phần bị cắt/bỏ, latency;
  - `pipeline`: status, stop_reason, num_rounds, số bản sửa, final_checked, warnings, các bước (vòng, lần thử,
    latency, lỗi, meta rút gọn), truy vấn con, chunk id, số lần gọi LLM, token, sha1 config, traceback nếu có.

### 8.7 Cấu hình và công tắc ablation

Mục `pipeline` trong `configs/default.yaml` (`PipelineConfig`, mặc định trong code trùng YAML):
`use_planner: true`, `include_question: true`, `max_rounds: 2`, `answerability_check: false` (thêm ở 8.12),
`llm_retries: 1`, `retry_backoff_s: 2.0`, `deadline_s: 180`. Không thêm tham số k/ngân sách mới: dùng lại `retriever.top_k` và `agents.max_passage_tokens`.

CLI có `--set khoá.con=giá_trị` (giá trị đọc bằng YAML) và `--config`, nên M6 chạy ablation không sửa code:

| Thí nghiệm | Cách bật |
|---|---|
| Không Planner | `--set pipeline.use_planner=false` |
| Chỉ truy vấn con | `--set pipeline.include_question=false` |
| RAG một lượt (retrieve + Writer) | `--set pipeline.max_rounds=0` |
| Số vòng sửa | `--set pipeline.max_rounds=1` / `3` |
| Cổng "trả lời được không" (8.12) | `--set pipeline.answerability_check=true` |
| Retriever khác, nhiều ngữ cảnh hơn | `--set retriever.method=hybrid`, `--set retriever.top_k=8` |
| Model sau fine-tune (M5) | `--set llm.model=...` |
| Ngữ cảnh cho sẵn (gold, EvalRAGData) | `run(query, passages=...)` / dòng `{"query", "passages"}` trong `--input` |

Baseline "LLM trả lời không có tài liệu" cần prompt mới → không làm ở M4.

### 8.8 Chạy thử end-to-end (2026-12-21)

RTX 3050 Laptop 4 GB, Ollama 0.40.25 (Vulkan), `qwen2.5:3b-instruct-q4_K_M`, `num_ctx` 4096; retriever GreenNode
dense trên CPU, `top_k` 5; config mặc định lúc đó (sha1 `6cc3c058a24a`, Writer/Editor temperature 0,2, chưa có
cổng: các thay đổi sau chạy thử ở 8.12). Chi tiết từng câu: `docs/results/m4_summary.md`,
`m4_runs.csv`. "Đúng hướng" chỉ là kiểm tra tự động trả lời/từ chối so với kỳ vọng, **không phải chấm điểm** (M6).

Câu hỏi (`scripts/select_m4_questions.py`, seed 42, **chỉ train/val**): 9 câu train của 9 ví dụ tay M3 và 12 câu
val (viQuAD trả lời được 3, viQuAD không trả lời được 3, BKAI_RAG 2, LegalRAG 2 chỉ lấy câu có overlap gold ≥ 0,3
theo 6.7, expert 2).

| Run | Câu | Latency TB / trung vị / max (s) | Lời gọi LLM TB (max) | Token prompt / output TB | stop_reason |
|---|---:|---:|---:|---:|---|
| `m4-retrieved` (retriever thật) | 21 | 20,4 / 18,7 / 40,3 | 3,1 (5) | 3.192 / 272 | accepted 20, no_change 1 |
| `m4-given` (ngữ cảnh của M3) | 9 | 15,1 / 13,9 / 21,8 | 2,0 (2) | 2.274 / 172 | accepted 7, refused 2 |
| Câu hỏi tự do (nghỉ phép năm, 3 truy vấn) | 1 | 49,8 | 6 | – | max_rounds |

- **Latency theo bước** (`m4-retrieved`, TB s/câu có chạy bước đó): Planner 3,6 · Retriever 0,26 · Writer 6,6 ·
  Critic 9,2 · Editor 8,0 (2 câu). Critic là bước chậm nhất; retriever trên CPU không đáng kể.
- **Truy xuất**: gold nằm trong 5 chunk ở 16/16 câu có gold (15 câu ở hạng 1, 1 câu ở hạng 2). Số truy vấn thực
  sự gửi retriever: 1 truy vấn ở 12 câu (truy vấn con trùng câu hỏi), 2 ở 6 câu (Planner viết lại câu hỏi), 3–4 ở 3
  câu (Planner tách ý). Trung bình bỏ 1,7 chunk trùng mỗi câu. Không câu nào phải cắt passages (ước lượng TB 885,
  max 1.456 / 1.800 token).
- **Hành vi**: `m4-retrieved` đúng hướng 15/21 (sai: 5 câu viQuAD không trả lời được bị trả lời, 1 câu LegalRAG từ
  chối thừa, 8.9); `m4-given` 9/9. Câu trả lời có trích dẫn 11/20, và khi có thì trỏ đúng đoạn gold 9/9. Vòng sửa
  có tác dụng thật ở expert-00724: Critic báo `missing_info` ở tài liệu [2], [3], Editor bổ sung, Critic chấp nhận
  ở vòng 2.
- **Hạ tầng**: không câu nào `error`/`degraded`, không retry, không chạm deadline, JSON của Planner và Critic luôn
  parse được.
- **Ngắt và chạy tiếp**: `m4-retrieved` bị dừng cứng (kill tiến trình) sau 3 câu: phiên đó trong manifest không có
  `finished`, chưa có CSV. Chạy lại đúng lệnh: bỏ qua 3, chạy 18, đủ 21 dòng, không trùng.
- **Hồi quy so với M3** (`m4-given`: cùng prompt, cùng passages, cùng seed): bản nháp Writer giống hệt
  `m3_runs.csv` 8/9 câu, loại lỗi Critic tìm thấy giống 8/9; câu lệch (refuse-viquad-2) lệch ngay ở Writer.
- **Tái lập**: chạy lại `m4-given` cùng config → giống hệt (mọi bản nháp, loại lỗi Critic, bản cuối) 8/9 câu.
  viQuAD-02200 lệch ở Writer (lần sau thêm câu "Đây là thông tin được lấy từ tài liệu [2].") và chỉ câu đó đủ làm
  Critic đổi kết luận → bản cuối lật giữa từ chối và trả lời. Prompt và tham số trong log giống nhau; gọi Writer
  riêng lẻ thì ra ổn định, và đổi lời gọi đứng trước cũng không tái hiện được → nhiều khả năng là sai số số học của
  runtime trên GPU khi hai token gần bằng xác suất (Writer temperature 0,2). Seed cố định **không** đảm bảo kết quả
  trùng tuyệt đối trên runtime này.

### 8.9 Lỗi gặp khi chạy với retriever thật

Lỗi của agent/prompt, **chưa sửa** (agent và prompt đã chốt ở M3; sửa cần quyết định riêng):

1. **Câu hỏi đối kháng không bị chặn** (lỗi 7.9.2 lộ rõ hơn với retriever): cả 5 câu viQuAD không trả lời được (2
   câu của M3, 3 câu val) đều được trả lời và Critic chấp nhận ngay vòng 1: gán việc của NBC cho Trump (00455), đảo
   vai Patel/chính quyền Anh (01059), trả lời bằng đoạn về Claudius không liên quan (01118). Với ngữ cảnh của M3,
   Critic bắt được cả 2 câu (lần chạy đầu). Ở viQuAD-01059 bản nháp Writer **giống hệt** ở hai chế độ, nhưng Critic
   gắn `unsupported_claim` với 4 đoạn của M3 và chấp nhận với 5 chunk truy xuất → kết luận của Critic 3B phụ thuộc
   vào thành phần và thứ tự ngữ cảnh. Hai trong 5 nhãn khá gượng (02200: đoạn văn gần như có đáp án; 01329: điện
   phân dung dịch ↔ nóng chảy). Hướng có thể làm (cần hỏi): một bước "trả lời được không" dùng Critic chế độ
   refusal trên `Draft(REFUSAL_TEXT)` (ở M3 hỏi trực tiếp như vậy đúng 3/3, 7.9.2); đổi lại thêm một lời gọi
   (~3–5 s) và có rủi ro từ chối thừa ở câu hỏi mở/expert (7.5.2). **Đã thử ở 8.12: chặn nhầm nhiều hơn chặn đúng,
   để tắt.**
2. **Từ chối thừa** (LegalRAG-00996): gold ở hạng 1 nhưng câu trả lời cần suy luận một bước ("đóng góp của học
   sinh" → không bắt buộc); Writer từ chối, Critic chế độ refusal kết luận `answer_found = false`, đúng đánh đổi đã
   biết của bản v1 (7.5.2).
3. **Planner tách câu đơn thành truy vấn không đọc riêng được**: BKAI_RAG-00209 → 3 truy vấn xâu chuỗi ("Lễ đó có
   liên quan đến Bác Hồ không?"), kéo về một chunk không liên quan; expert-00281 xâu chuỗi s1 → s2 → s3 dù các ý
   độc lập. Gold vẫn ở hạng 1 nhờ giữ câu hỏi gốc trong danh sách truy vấn: đây là lý do thực nghiệm cho
   `include_question: true` (8.2).
4. **Critic gắn lỗi cho câu dẫn nguồn, Editor không sửa** (expert-01288): Writer thêm câu "Đây là thông tin được
   cung cấp trong tài liệu [1]."; Critic coi đó là `unsupported_claim`, Editor trả lại nguyên văn → `no_change`,
   bản cuối không được Critic chấp nhận (`final_checked = false`, câu duy nhất trong 21).
5. **Editor sửa vụn, không hội tụ** (câu hỏi tự do về nghỉ phép năm): cả hai lần Editor chỉ xoá/sửa vài chữ và giữ
   nguyên câu bị gắn `unsupported_claim` → hết `max_rounds`, bản cuối chưa được kiểm, 49,8 s.
6. **Trích dẫn** 11/20 (Writer riêng ở M3: 5/8); vẫn gặp "Theo tài liệu [1]" đứng riêng và trả lời theo vai ("Tôi
   sẽ tiếp cận…") ở câu expert mở (7.9.5, 7.9.8).
7. **Không tái lập tuyệt đối** (8.8): một câu đổi kết quả giữa hai lần chạy cùng seed.

Lỗi của chính M4 phát hiện khi chạy thật, đã sửa và có test:

- `--examples m3 --context given` tìm passages theo id của chính câu → `KeyError` ở ví dụ integrate-noise (dùng
  claims của một câu expert khác) → tìm trong cả split.
- Trace một câu in sai vòng Critic (`Critique.round` là vòng của bản nháp được kiểm, 0 = bản Writer) → đánh số theo
  thứ tự chạy.
- Tiến độ batch không hiện khi stdout chuyển ra file (bị đệm) → `flush=True`.

### 8.10 Để lại cho M6/M7 và hạn chế

M6:

- Dựng bộ 100 câu từ phần **test** (M4 chỉ dùng train/val). Câu LegalRAG phải lọc theo overlap gold (6.7); câu
  viQuAD không trả lời được nên xem lại nhãn (2/5 câu thử có nhãn gượng, 8.9.1).
- Ngữ cảnh cho sẵn: M6 tự xáo passages theo seed (`random.Random("42:<id>")`) trước khi ghi file `--input`;
  pipeline không xáo (8.3).
- Sinh câu trả lời bằng `run_pipeline.py --input <file> --name <thí nghiệm>`; ablation bằng `--set` (8.7), gồm quét
  `max_rounds ∈ {0, 1, 2, 3}`. `results.jsonl`/`results.csv` là đầu ra của bước "sinh câu trả lời"; chấm điểm là
  script riêng đọc các file này. Cột `stop_reason`, `final_checked`, `context.hits` (hạng của gold) giúp phân tích
  lỗi theo bước.
- Tái lập không tuyệt đối kể cả ở temperature 0 (8.12: 8/9 ví dụ M3, 39/41 câu val giống hệt giữa hai lượt): chạy
  mỗi cấu hình ≥ 2 lần hoặc báo cáo độ dao động.
- Lỗi 8.9.1 khiến nhóm "từ chối khi thiếu thông tin" của hệ thống đầy đủ nhiều khả năng thấp (60 câu val, cổng tắt:
  tự từ chối 9/20): đó là kết quả cần báo cáo, không phải lỗi của pipeline. Cổng ở 8.12 không cải thiện tổng thể;
  M6 có thể chạy thêm cấu hình bật cổng như một ablation.

M7:

- Hiện từng bước bằng `PipelineResult` (plan, context, drafts, critiques, steps) như `print_trace` trong
  `scripts/run_pipeline.py`, hoặc đọc bản ghi `retriever`/`pipeline` trong log.
- Giữ một tiến trình chạy liên tục (nạp retriever ~12 s, làm nóng LLM một lần) thay vì gọi CLI cho mỗi câu.

Hạn chế:

- Không có multi-hop thật (8.2 ý 6).
- Lời gọi LLM đang chạy không ngắt được; deadline chỉ kiểm tra giữa các bước, nên một câu có thể vượt `deadline_s`
  tối đa một lời gọi (≤ `llm.timeout_s`).
- Critic chỉ kiểm tra 12 câu đầu (7.10). Batch chạy tuần tự (một GPU, một model).
- `status = ok` chỉ nghĩa là pipeline chạy hết các bước, không nghĩa là câu trả lời đúng: 5 câu bịa ở 8.9.1 đều
  `ok`/`accepted`.

### 8.11 Chạy lại

```
python scripts/run_pipeline.py --question "..."                  # một câu, in từng bước (cần Ollama)
python scripts/run_pipeline.py --split val --id BKAI_RAG-00096   # một câu của val
python scripts/select_m4_questions.py                            # → docs/results/m4_questions.json(l)
python scripts/run_pipeline.py --input docs/results/m4_questions.jsonl --name m4-retrieved
python scripts/run_pipeline.py --examples m3 --context given --name m4-given
python scripts/run_pipeline.py --examples m3 --context given --name m4-given-rerun
python scripts/summarize_m4.py outputs/runs/m4-retrieved outputs/runs/m4-given \
    --repro outputs/runs/m4-given outputs/runs/m4-given-rerun   # → docs/results/m4_runs.csv, m4_summary.md
pytest tests/pipeline -m "not ollama"                            # FakeLLM + retriever giả

# 8.12: temperature 0 và cổng "trả lời được không"
python scripts/run_pipeline.py --examples m3 --context given --name m4-t0-given        # chạy 2 lần: thêm
python scripts/run_pipeline.py --examples m3 --context given --name m4-t0-given-rerun  # lần 2 vào thư mục khác
python scripts/select_m4_questions.py --set gate                 # → docs/results/m4_gate_questions.json(l)
python scripts/run_pipeline.py --input docs/results/m4_gate_questions.jsonl --name m4-gate-off
python scripts/run_pipeline.py --input docs/results/m4_gate_questions.jsonl --name m4-gate-on \
    --set pipeline.answerability_check=true
python scripts/summarize_m4.py outputs/runs/m4-gate-off outputs/runs/m4-gate-on --prefix m4_gate \
    --questions docs/results/m4_gate_questions.json --title "M4 — Cổng \"trả lời được không\" trên 60 câu val" \
    --gate outputs/runs/m4-gate-off outputs/runs/m4-gate-on \
    --repro outputs/runs/m4-t0-given outputs/runs/m4-t0-given-rerun   # → docs/results/m4_gate_runs.csv, m4_gate_summary.md
```

Chạy lại lệnh batch với cùng `--name` thì chạy tiếp (8.6). Lệnh `summarize_m4.py` giữ phần nhận xét viết tay ở cuối
file `.md`. Các lần chạy thử ở 8.8 dùng temperature 0,2 cho Writer/Editor; muốn chạy lại đúng cấu hình đó thì thêm
`--set agents.writer.temperature=0.2 --set agents.editor.temperature=0.2` (mặc định bây giờ là 0).

### 8.12 Sửa sau chạy thử: temperature 0 và cổng "trả lời được không" (2026-12-21/22)

Trong các lỗi ở 8.9 chỉ sửa hai việc. Phần còn lại giữ nguyên và ghi là hạn chế, vì ba lý do: mẫu thử nhỏ (21 câu,
mà 1/9 câu tự đổi kết quả giữa hai lần chạy); prompt rất nhạy (7.9.1) nên vá prompt dễ làm hỏng chỗ khác; và các
lỗi đó là kết quả cần báo cáo về model 3B. Cả hai thay đổi đều không sửa prompt.

**Temperature 0 cho Writer và Editor** (trước là 0,2; Planner và Critic vốn đã là 0)

- Lý do: chạy lại cùng seed chỉ giống hệt 8/9 câu (8.8). Sinh tham lam loại phép lấy mẫu khỏi danh sách nguyên
  nhân gây lệch, và là cách sinh thường dùng khi eval.
- Kết quả: **không sửa được câu lệch**. Chạy 9 ví dụ M3 hai lần ở temperature 0 (`m4-t0-given`,
  `m4-t0-given-rerun`): vẫn 8/9, vẫn là viQuAD-02200, và vẫn đúng hai bản nháp đã gặp ở 0,2 (33 token; 45 token có
  thêm câu "Đây là thông tin được lấy từ tài liệu [2]."). Gọi riêng prompt Writer đó 5 lần, cả ngay sau khi unload
  model lẫn khi cả prompt đã nằm trong cache, đều ra bản 33 token. Vậy chỗ lệch phụ thuộc vào chuỗi request đứng
  trước trong Ollama (trạng thái cache/slot của runtime), không do phép lấy mẫu, và không kiểm soát được từ
  pipeline.
- Vẫn giữ temperature 0: 9 ví dụ M3 vẫn đúng hướng 9/9 ở lần chạy đầu, và bỏ được một biến khi so sánh. Trên 60
  câu val (dưới đây), các câu cổng không can thiệp giống hệt giữa hai lượt 39/41; 2 câu lệch ở Writer nhưng kết quả
  trả lời/từ chối không đổi. Tái lập tuyệt đối không đạt được trên runtime này → M6 cần chạy lặp (8.10).

**Cổng "trả lời được không"** (`pipeline.answerability_check`, mặc định tắt)

- Vấn đề: với ngữ cảnh truy xuất, Critic chế độ answer chấp nhận câu trả lời bịa ở câu đối kháng (8.9.1), nhưng
  khi hỏi thẳng "tài liệu có câu trả lời không" (chế độ refusal) thì model 3B làm tốt hơn (7.9.2). Chia nhỏ câu
  hỏi giúp model nhỏ.
- Cách làm: sau khi Writer viết một câu trả lời, pipeline gọi `critic.run(query, passages, Draft(REFUSAL_TEXT))`,
  tức đúng prompt `critic_refusal.txt` với cùng danh sách passages. Model nói rõ `answer_found = false` thì bản
  cuối là câu từ chối (`stop_reason = "unanswerable"`, `final_checked = True`, vì Critic vừa chấp nhận đúng câu từ
  chối đó), và không chạy vòng sửa. Các trường hợp còn lại chạy tiếp vòng Critic–Editor như khi tắt cổng. Bản
  nháp Writer vẫn nằm trong `drafts`, kết quả cổng ở `PipelineResult.answerability`.
- Chạy **sau** Writer, không chạy trước: Writer đã từ chối thì vòng sửa vốn hỏi đúng câu đó (Critic chế độ
  refusal), nên cổng chỉ thêm một lời gọi ở những câu Writer trả lời.
- Chỉ chặn khi model nói rõ "không". Nếu model nói "có" mà đoạn trích không khớp nguyên văn thì vẫn cho qua: model
  3B hay diễn đạt lại đoạn trích (7.9.7). Nếu theo cách kiểm chặt của Critic thì sẽ chặn nhầm câu expert.
- Lỗi LLM hoặc JSON không parse được: bỏ qua cổng (fail-open), status `degraded`.

Đo trên 60 câu val (`docs/results/m4_gate_questions.json`, không trùng 12 câu val đã dùng để tìm lỗi; 20 câu
viQuAD không trả lời được, 40 câu trả lời được ở 4 bộ con), cùng config, chỉ khác công tắc (`m4-gate-off`,
`m4-gate-on`; chi tiết `docs/results/m4_gate_summary.md`):

| | Cổng tắt | Cổng bật |
|---|---:|---:|
| Câu không trả lời được: từ chối (đúng hướng) | 9/20 | **14/20** |
| Câu trả lời được, gold có trong ngữ cảnh: trả lời (đúng hướng) | **36/37** | 25/37 |
| Tổng đúng hướng | **45/57** | 39/57 |
| Latency TB (s/câu) / lời gọi LLM TB | 28,9 / 3,5 | 31,7 / 3,9 |

- Cổng chạy 52 lần (bản nháp Writer là câu trả lời), mỗi lần ~10,9 s (prompt chứa đủ 5 chunk; ước tính 3–5 s ở
  8.9 là theo ngữ cảnh ngắn của M3). Chặn đúng 7/13 câu bịa, chặn nhầm 11/36 câu trả lời được: expert 4, BKAI 3,
  viQuAD 3, LegalRAG 1; 10/11 câu đó có gold ở hạng 1.
- **Model mâu thuẫn với chính nó**: ở 5/11 câu chặn nhầm, model trích đúng đoạn chứa đáp án (có thật trong tài
  liệu) mà vẫn đặt `answer_found = false` (BKAI_RAG-00441 trích "Bò cúi thấp người, men dọc chân tường, theo đèn
  thoát hiểm" cho câu hỏi cách thoát hiểm). Ở 6 câu cổng cho qua, model trích một câu gần giống trong tài liệu
  rồi coi là đáp án, đúng kiểu lỗi đối kháng 7.9.2. Kết quả 3/3 của chế độ refusal trên ví dụ M3 không lặp lại
  trên ngữ cảnh truy xuất.
- Chỉ chặn khi đoạn trích rỗng thì giữ được 6/7 câu chặn đúng nhưng vẫn chặn nhầm 6 câu, gần như hoà. Quy tắc này
  lại rút ra từ chính 60 câu đã đo nên không dùng.

**Quyết định: để cổng tắt** (mặc định `false`). Code và test giữ lại làm công tắc ablation, và kết quả âm này
được ghi vào báo cáo: với model 3B, thêm một agent "kiểm tra" chưa chắc giúp, vì nó có cùng điểm yếu (bị câu gần
giống đánh lừa) và thêm điểm yếu mới (kết luận không khớp với chính đoạn nó trích). Hướng có thể thử ở M5/M6 (cần hỏi
trước): fine-tune trên dữ liệu RAG có câu không trả lời được, hoặc dùng model lớn hơn chỉ cho bước kiểm tra.

Đường cơ sở (`m4-gate-off`, cổng tắt) trên 60 câu này tốt hơn mẫu nhỏ ở 8.8 gợi ý: tự từ chối 9/20 câu không trả
lời được (chạy thử 0/5); từ chối thừa chỉ 1/37 (expert). Hai bộ câu khác nhau nên không quy chênh lệch này cho
temperature 0. Vòng sửa chạy nhiều hơn (2 vòng ở 10/60 câu, 4
câu hết `max_rounds`), nên latency TB 28,9 s/câu.

## 9. Training (M5)

SFT bằng LoRA trên `vi-alpaca` với Colab free (T4), rồi đưa model về chạy qua wrapper M0 trên laptop. M5 không
đánh giá chất lượng (việc của M6). Code ở `src/training/`, notebook `src/training/m5_sft_lora.ipynb`, cách chạy ở
`src/training/README.md`.

### 9.1 Dữ liệu và định dạng

- Chỉ dùng `vi-alpaca` @ `77fd8f9` theo split của M1 (seed 42): train 48.005, val 1.000, test 1.000 (không dùng).
  Colab nhận đúng dữ liệu M1 đã dựng (bundle, 9.4) và so với `docs/results/m5_data_fingerprint.json` (số dòng,
  sha256 danh sách id theo thứ tự, sha256 nội dung từng split); lệch thì dừng.
- **Chat template** của Qwen2.5 (ChatML). Kiểm chứng: chuỗi `apply_chat_template` của HF trùng từng ký tự với chuỗi
  dựng theo TEMPLATE của Ollama (2.000 câu train ở laptop, 1.000 câu val trên Colab). Gửi chuỗi đó cho Ollama với
  `raw: true` cho cùng `prompt_eval_count` và cùng output như khi agent gọi bình thường (`system` + `prompt`).
- **System cố định** `Bạn là một trợ lý AI hữu ích. Hãy trả lời bằng tiếng Việt.`: agent luôn gửi system tiếng
  Việt kiểu "Bạn là…". Không dùng system mặc định "You are Qwen…" mà HF tự chèn (agent không bao giờ dùng). Không
  dùng system của agent: dữ liệu alpaca không khớp nhiệm vụ (system của Critic đòi JSON mà output là văn xuôi), sẽ
  dạy model bỏ qua system.
- Lượt user = `instruction`, hoặc `instruction + "\n\n" + input`. **Loss chỉ tính trên phần trả lời** và
  `<|im_end|>` (để model học dừng). Prompt được tokenize riêng, giống lúc Ollama chạy, và gán nhãn -100.
- Độ dài (`docs/results/m5_token_stats.json`): train TB 257 token, p99 719, max 2.577. **Bỏ** 71 câu dài hơn 1.024
  token, không cắt: cắt output sẽ dạy model dừng giữa câu.
- **12.000 câu chọn theo seed 42** (25% train; 3,07 triệu token, 72% là phần trả lời). Cả epoch (12,35 triệu
  token) ước tính 4–9 giờ trên T4, không vừa một phiên Colab free.

### 9.2 Cấu hình

`src/training/train_config.py` (`SFTConfig`, có `config_hash`):

| | |
|---|---|
| Base | `Qwen/Qwen2.5-3B-Instruct` @ `aa8e725` (cùng model Ollama đang chạy), nạp fp16 |
| Phương pháp | LoRA trên base fp16, không QLoRA: base 6,2 GB vừa T4; nhanh hơn vì không giải nén 4-bit mỗi bước; adapter học trên base fp16 nên merge vào base fp16 khớp đúng |
| LoRA | r 16, alpha 32, dropout 0,05; q/k/v/o/gate/up/down → 29,9 triệu tham số train (0,97%) |
| Tối ưu | AdamW, lr 1e-4 (thấp hơn mức 2e-4 hay dùng vì base đã tune chỉ dẫn), cosine, warmup 3%, max_grad_norm 1; fp16 (T4 không có bf16); gradient checkpointing |
| Batch | 2 × tích luỹ 8 = 16 (logits 151.936 từ tốn VRAM nhất); 750 step = 1 epoch trên 12.000 câu; `group_by_length` (ghép ngẫu nhiên thì 26% token là padding) |
| Eval | trước khi train (loss của base) và mỗi 125 step trên 1.000 câu val, batch 2 (9.6); giữ checkpoint có eval loss thấp nhất |
| Thư viện | chỉ cài trên Colab: transformers 5.20.2 (cùng bản ở laptop), peft 0.22.0, accelerate 1.16.0; torch có sẵn của Colab (2.14.1+cu130), ghi vào file kết quả. `Trainer` + PEFT, không dùng TRL: `input_ids`/`labels` do `sft_data.py` dựng nên kiểm soát được template và phần tính loss, và test được ở laptop |

### 9.3 Đưa về Ollama: merge → GGUF → Q4_K_M

- Đọc docs và code Ollama ở tag v0.40.25: `modelfile.mdx` không còn `ADAPTER`; adapter chỉ được chuyển cho
  llama-server bằng `--lora` kèm cảnh báo *"LoRA adapters are deprecated"*; không còn bước chuyển adapter
  safetensors; Ollama không quantize khi import GGUF.
- **Chọn**: merge LoRA vào base fp16 (trên CPU) → `convert_hf_to_gguf.py` ra f16 → `llama-quantize` Q4_K_M,
  llama.cpp tag `v1.2.0` (`7b923e6`). Model mới là một file, chạy cùng đường với model gốc (latency, VRAM như gốc),
  không dựa vào tính năng sắp bỏ. Đổi lại, thay đổi nhỏ của LoRA có thể bị làm tròn mất một phần khi quantize (9.8).
- Converter của llama.cpp ghim transformers 4.57.6 + torch 2.11 CPU → cài trong venv riêng (uv) để không đè môi
  trường train; chỉ build target `llama-quantize`.
- Kiểm tra lúc xuất: tên và shape tensor của bản merge trùng base (`export.compare_with_base`); GGUF có 434 tensor
  (embedding gắn chung giữ nguyên, không có `output.weight` riêng); sha256 và metadata ghi vào `<file>.gguf.json`.
- `scripts/m5_create_ollama_model.py`: kiểm sha256, kho model không ở ổ C, Modelfile = `FROM <gguf>` +
  TEMPLATE/SYSTEM/PARAMETER/LICENSE chép từ model gốc, `ollama create`, rồi so `/api/show` với model gốc (template,
  system, license, tham số, nguồn template, capabilities, metadata kiến trúc/tokenizer).
- **Model đối chứng** `qwen2.5-3b-llamacpp:q4_K_M`: base chưa fine-tune qua đúng quy trình trên. Output của nó gần
  nhưng không trùng bản Ollama chính thức (cả 3 prompt smoke ở 9.7 đều khác vài chỗ). M6 so model fine-tune với bản
  này thì chênh lệch chỉ do fine-tune, không lẫn khác biệt cách quantize.
- Tên model: `qwen2.5-3b-vialpaca:q4_K_M`. Không đổi `configs/default.yaml`; chạy bằng
  `--set llm.model=qwen2.5-3b-vialpaca:q4_K_M`.

### 9.4 Chạy trên Colab: bundle, chạy tiếp, lưu trữ

- Code và dữ liệu tới Colab bằng `m5_bundle.zip` trên Drive (`scripts/m5_make_bundle.py`): `src/training/*.py`,
  train/val (không có test), file fingerprint/thống kê, manifest (sha256 từng file, commit, cờ dirty). Script từ
  chối đóng gói khi code chưa commit; notebook kiểm manifest và in commit. Không cần push repo, không cần token:
  Drive mount bằng đăng nhập Colab, model trên HF công khai.
- **Chạy tiếp**: checkpoint mỗi 125 step trên Drive. `run_state.json` giữ danh tính run (hash cấu hình, hash code,
  hash danh sách 12.000 id, cờ chạy thử); chạy lại mà danh tính khác thì dừng (`IdentityMismatch`). Thời gian và
  VRAM cộng dồn qua các phiên; `m5_loss.csv` được ghi lại sau mỗi lần log/eval/save.
- **Chạy thử** (`DRY_RUN`): 30 step, eval 64 câu val, đo VRAM trên 2 câu dài nhất trước khi train, xuất GGUF bản
  chạy thử và bản đối chứng, rồi kiểm tra trọn đường về Ollama trên laptop trước khi chạy dài.
- **Lưu trữ**: chỉ trên Drive riêng (`MyDrive/multiagent_m5/`, không có link chia sẻ), không đưa lên HF Hub (9.8).
  Trên laptop: `outputs/m5/` (gitignore). Kho model Ollama chuyển sang `D:\Project_MultiAgent\models\ollama` vì ổ C
  còn ~18 GB (app Ollama lưu đường dẫn trong `db.sqlite` và đè biến môi trường `OLLAMA_MODELS`).

### 9.5 Kết quả huấn luyện (2026-12-22, Tesla T4 14,6 GiB)

`docs/results/m5_train_config.json`, `m5_loss.csv`; bản chạy thử: `m5_dryrun_train_config.json`,
`m5_dryrun_loss.csv`; GGUF: `m5_gguf_finetuned.json`, `m5_gguf_base_llamacpp.json`.

| Step | 0 (base) | 125 | 250 | 375 | 500 | 625 | 750 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Eval loss (1.000 câu val) | 1,212 | 0,884 | 0,879 | 0,861 | 0,854 | 0,850 | **0,850** |

- Checkpoint tốt nhất là checkpoint cuối (750). Train loss TB trong 10% step cuối 0,857, xấp xỉ eval loss → chưa
  thấy overfit. Phần lớn mức giảm nằm ở 125 step đầu: model học văn phong và định dạng trả lời của dataset (9.8).
- Một phiên, không bị ngắt: 750 step, 3.069.901 token, 1,91 giờ (trong đó eval 14,2 phút), **511 token/s** khi
  train. Xuất GGUF 21 phút; cả lần chạy ~2,5 giờ. VRAM đỉnh allocated 9,70 GiB, reserved 10,88 GiB.
- fp16 trên model vốn train bằng bf16: loss không NaN/inf. 1 trong 76 step có log bị bộ scale fp16 bỏ qua vì tràn
  số (step 350, grad_norm NaN); đây là cơ chế bình thường của fp16.
- grad_norm: trung vị 0,42 ở đa số step; cao (trung vị 1,6) ở 14 step rơi vào cuối "megabatch" của
  `group_by_length`, nơi có các mẫu ngắn nhất (ít token tính loss nên gradient nhiễu hơn). Vẫn bị cắt ở 1,0.
- Tái lập: loss ở step 1 của chạy thử và chạy dài trùng nhau (1,02498), tức cùng seed cho cùng thứ tự dữ liệu;
  grad_norm lệch ở chữ số thứ 6 (sai số GPU).
- So với ước tính trước khi chạy: VRAM 11–12 GB → đo 9,7 GiB; tốc độ 400–800 token/s → 511; tổng ~1,7–3 giờ →
  ~2,5 giờ.

### 9.6 Sửa sau chạy thử trên Colab

1. **`KeyError: 'eval_runtime'`** ở bước eval base. Trong Jupyter/Colab, `Trainer` dùng `NotebookProgressCallback`,
   và `on_evaluate` của nó xoá tại chỗ `eval_runtime`, `*_per_second` khỏi dict mà `evaluate()` trả về (chạy bằng
   script thì không). Sửa: đọc từ `trainer.state.log_history[-1]`, bản sao được lưu trước khi callback chạy; thêm
   test chặn việc đọc các key này từ kết quả `evaluate()`. Lỗi không lộ ra khi chạy thử các ô notebook ở laptop vì
   khi đó chạy bằng Python thường.
2. **Batch eval 4 → 2.** Đỉnh VRAM của chạy thử (9,88 GiB) nằm ở lúc eval, không ở lúc train: ~6,2 GiB cố định +
   logits của batch eval 4 × 657 token (tính loss cần logits fp16, bản fp32 và log_softmax, ~10 byte × hàng × token
   × 151.936 từ). Chạy dài eval đủ val, batch dài nhất 4 × 934 → ước ~11,5 / 14,6 GiB. Nếu OOM ở lần eval đầu thì
   mất 125 step và không chạy tiếp được (đổi cấu hình là đổi danh tính run). Với batch 2: ~8,8 GiB. Batch train dài
   nhất (2 × 982) được `group_by_length` đặt ngay step đầu nên chạy thử đã đi qua → mọi batch của lần chạy dài nhẹ
   hơn những batch đã đo. Chạy dài đo được 9,70 GiB allocated (đúng mức batch train dài nhất), reserved giảm từ
   13,84 xuống 10,88 GiB. Không ảnh hưởng tới train. Eval loss của chạy dài (1.000 câu, batch 2) không so trực tiếp
   với chạy thử (64 câu, batch 4).

### 9.7 Trên laptop (2026-12-23, RTX 3050 4 GB, Ollama 0.40.25)

`docs/results/m5_local_smoke.md`/`.csv`: 3 prompt (định nghĩa ngắn, chỉ dẫn, JSON ép `format`), mỗi prompt 3 lần,
temperature 0, seed 42, qua wrapper M0.

| Model | Latency TB (s) | Token output TB | JSON parse được | VRAM (Ollama) |
|---|---:|---:|---:|---:|
| `qwen2.5:3b-instruct-q4_K_M` (gốc của Ollama) | 3,63 | 78 | 3/3 | 2,01 GB |
| `qwen2.5-3b-llamacpp:q4_K_M` (đối chứng) | 3,65 | 75 | 3/3 | 2,01 GB |
| `qwen2.5-3b-vialpaca:q4_K_M` (fine-tune) | 3,20 | 49 | 3/3 | 2,01 GB |

- Cùng kích thước file (1,93 GB), cùng VRAM, 100% trên GPU; latency chỉ khác do độ dài output. Mỗi model cho output
  giống hệt nhau qua 3 lần lặp.
- Model fine-tune trả lời ngắn hơn ở prompt chỉ dẫn (82 so với 157–162 token), ngược với dự đoán "dài hơn" (output
  vi-alpaca TB 186 token). 3 prompt không đủ để kết luận; M6 đo.
- `smoke_llm.py --model qwen2.5-3b-vialpaca:q4_K_M`: OK. Một câu qua pipeline
  (`run_pipeline.py --question "Sông Hồng chảy qua những tỉnh nào?" --set llm.model=…`): `status ok`, 19,7 s, 3 lời
  gọi LLM; JSON của Planner và Critic parse được, không dùng fallback; log đủ planner/retriever/writer/critic/pipeline
  (Editor không chạy vì Critic chấp nhận). Bản cuối liệt kê các tỉnh không có trong 5 chunk, không trích dẫn, và
  Critic vẫn chấp nhận, đúng kiểu lỗi 7.9.2 và 8.9. Một câu không đủ để so sánh; ghi lại cho M6.

### 9.8 Hạn chế và việc để lại cho M6

- Eval loss trên val vi-alpaca chỉ cho thấy model khớp văn phong của dataset, không có nghĩa pipeline tốt hơn. So
  trước/sau fine-tune trên pipeline là việc của M6: nên dùng `qwen2.5-3b-llamacpp:q4_K_M` làm "trước" (cùng quy trình
  quantize) và chạy lặp vì runtime không tái lập tuyệt đối (8.12).
- vi-alpaca không có tài liệu đánh số, trích dẫn hay câu từ chối, nên không nhắm vào lỗi 7.9.2, 7.9.5, 7.9.9, và có
  rủi ro làm kém nhóm "từ chối khi thiếu thông tin" (alpaca luôn trả lời). Hướng có thể thử (cần hỏi vì đổi phạm vi
  dataset): SFT trên dữ liệu dạng RAG dựng từ phần train của `Vietnamese_RAG`.
- Chỉ dùng 25% train (12.000 câu, 1 epoch) vì giới hạn của Colab free; eval loss vẫn còn giảm chậm ở cuối (0,854 →
  0,850 trong 250 step cuối).
- Q4_K_M có thể làm mất một phần tác dụng của LoRA; chưa đo riêng (model f16 6,2 GB không vừa 4 GB VRAM).
- Đường chạy tiếp từ checkpoint mới chỉ được kiểm bằng test ở laptop; lần chạy dài xong trong một phiên nên chưa phải
  dùng tới.
- License: base 3B theo Qwen Research License, `vi-alpaca` không ghi license → không công khai adapter hay GGUF.
  Adapter (`runs/sft-r16-n12000-s42/adapter`, sha256 `a9fd7fea…`) và các GGUF chỉ nằm trên Drive riêng và trong
  `outputs/m5/` của laptop; sha256 ở `docs/results/m5_gguf_*.json`.

### 9.9 Chạy lại

```
python scripts/m5_data_stats.py      # → docs/results/m5_data_fingerprint.json, m5_token_stats.json (tokenizer trong data/raw/hub)
python scripts/m5_make_bundle.py     # → outputs/m5/m5_bundle.zip (code phải đã commit)
# Colab: src/training/README.md mục B–D (chạy thử rồi chạy dài); tải file về outputs/m5/gguf/ và outputs/m5/runs/<run>/
python scripts/m5_create_ollama_model.py --gguf outputs/m5/gguf/qwen2.5-3b-instruct-llamacpp-Q4_K_M.gguf
python scripts/m5_create_ollama_model.py --gguf outputs/m5/gguf/qwen2.5-3b-vialpaca-Q4_K_M.gguf
python scripts/smoke_llm.py --model qwen2.5-3b-vialpaca:q4_K_M
python scripts/run_pipeline.py --question "Sông Hồng chảy qua những tỉnh nào?" --set llm.model=qwen2.5-3b-vialpaca:q4_K_M
python scripts/m5_smoke_compare.py --models qwen2.5:3b-instruct-q4_K_M qwen2.5-3b-llamacpp:q4_K_M qwen2.5-3b-vialpaca:q4_K_M
pytest tests/training                # không cần GPU; test cần Ollama đánh dấu ollama
```

## 10. Eval (M6)

Hai giai đoạn tách riêng: script 1 chạy pipeline và lưu câu trả lời (`scripts/m6_generate.py`); script 2 xuất gói
chấm cho chatbot ngoài, nhập điểm và tổng hợp (`scripts/m6_grading.py`, `scripts/m6_report.py`). Code không gọi judge
model hay API chatbot. Code ở `src/eval/`, test ở `tests/eval/`, bảng ở `docs/results/m6_*` (bảng đầy đủ:
`m6_summary.md`).

### 10.1 Bộ 100 câu

Khuôn 3 năng lực của EvalRAGData (chỉ làm mẫu thiết kế, không lấy câu nào). Câu hỏi và ngữ cảnh lấy từ phần **test**
của `Vietnamese_RAG` mà M1 để dành. Trước M6, phần này chỉ được M2 dùng một lần để đo recall, không dùng để tinh chỉnh
gì. `src/eval/eval_set.py` → `docs/results/m6_eval_set.json`.

| Nhóm | Loại con | Nguồn và quy tắc | Số câu |
|---|---|---|---:|
| Từ chối | `refusal_adversarial` | viQuAD `is_impossible`: tài liệu đúng chủ đề, có "đáp án gần đúng" sai đối tượng hoặc chi tiết | 17 |
| Từ chối | `refusal_missing` | viQuAD trả lời được, **bỏ đoạn gold**; các đoạn còn lại cùng bài không chứa đáp án (bigram coverage < 0,1) | 16 |
| Chống nhiễu | `noise_viquad` | viQuAD trả lời được; đáp án chỉ có ở gold; nhiễu cùng bài | 12 |
| Chống nhiễu | `noise_bkai` | BKAI_RAG; nhiễu là tin tức khác | 11 |
| Chống nhiễu | `noise_legal` | LegalRAG có overlap(đáp án, gold) ≥ 0,3 (lọc nhãn nhiễu, 6.7); nhiễu là điều luật khác | 11 |
| Tích hợp | `integration_expert` | expert có 3–6 claim, mỗi claim ≥ 40 ký tự; ý chính = các claim (k TB 4,5) | 33 |

- Nhóm từ chối gồm 17 câu đối kháng và 16 câu thiếu tài liệu (người dùng chọn). Hai loại này đo hai việc khác nhau:
  nhận ra đáp án gần đúng là sai, và nhận ra tài liệu không có đáp án.
- Trong mỗi loại con: lọc theo quy tắc → sắp theo id → xáo bằng `random.Random("42:m6:<loại con>")` → lấy lần
  lượt. Mỗi đoạn văn gốc chỉ dùng cho một câu. Ngữ cảnh cho sẵn vừa ngân sách 1.800 token ngay từ lúc dựng nên
  pipeline không phải cắt. Câu chống nhiễu gồm gold + 2–4 đoạn nhiễu; câu tích hợp gồm đúng các claim, không có nhiễu. Thứ tự đoạn xáo theo `random.Random("42:<id câu>")`, vị trí gold được ghi lại.
- **Kiểm nhãn trước khi chạy**: Claude Code (trợ lý AI) đọc đủ 100 câu cuối cùng trong phiên làm M6, trước khi chạy
  model nào trên test. Câu đối kháng được đọc cả 59 câu `is_impossible`. Loại 33 câu, ghi lý do từng câu trong
  `src/eval/review.py`. Người dùng đã đọc lại và xác nhận (2026-12-26):
  - 23 câu đối kháng: 9 câu tài liệu thật ra trả lời được, 14 câu lỗi dịch, diễn đạt hỏng hoặc khó phân định;
  - 1 câu thiếu tài liệu;
  - 3 câu viQuAD chống nhiễu: tiền đề sai, câu hỏi hỏng, câu hỏi gượng;
  - 6 câu expert: claim là mảnh câu, là lời dẫn của hệ thống gốc, hoặc lệch câu hỏi.

  Không loại câu nào chỉ vì khó. Câu đối kháng bị loại nhiều nhất, vì nhãn `is_impossible` của bản dịch viQuAD nhiễu.
- **Kiểm nhãn sau khi chấm** (`m6_label_review.md` mục 5): mẫu 15 câu (5 câu mỗi nhóm, chọn theo seed) được đọc đủ
  ngữ cảnh, 85 câu còn lại chỉ đọc câu hỏi và đáp án. Claude (AI) kiểm trước, người dùng đọc lại và xác nhận
  cùng ngày 2026-12-26. Kết quả:
  - 14/15 câu mẫu đúng nhãn. expert-00673 cần quyết định: ý 4 lặp lại tiền đề của câu hỏi, nên câu trả lời chỉ nhắc
    lại đề cũng được 1/6 ý.
  - 10 câu ngoài mẫu bị gắn cờ: 2 câu expert còn dấu vết của hệ thống gốc, 4 câu viQuAD có câu hỏi gượng, hỏng hoặc
    đảo tiền đề, 2 câu viQuAD và 2 câu LegalRAG có đáp án tham chiếu cần xem lại.
  - Lượt kiểm này làm sau khi đã thấy kết quả, nên **không loại hay thay câu nào**: sửa bộ câu lúc này là tinh
    chỉnh trên test. 11 câu bị gắn cờ được ghi ở `src/eval/review.py` (`FLAGGED_POST_HOC`) và chỉ dùng cho bảng
    độ nhạy (10.10).
  - Ghi chú còn chỉ ra: ở chế độ given, mỗi đoạn ngữ cảnh của câu tích hợp chính là nguyên văn một ý chính. Vì vậy
    nhóm này ở given đo khả năng chép đủ ý nhiều hơn là khả năng tổng hợp.
- **Tái lập**: fingerprint sha256 `8794494f0ecdf3a4…`. `m6_build_eval_set.py --check` dựng lại bộ câu rồi so;
  `tests/eval/test_eval_set_real.py` kiểm fingerprint và các bất biến. Mọi input của pipeline mang fingerprint này,
  script sinh và script chấm từ chối chạy khi không khớp.
- **Ba chế độ ngữ cảnh**:
  - `given`: ngữ cảnh dựng sẵn ở trên, 100 câu;
  - `retrieved`: Planner + retriever thật trên cả index, 84 câu. Bỏ câu thiếu tài liệu, vì retriever có thể tìm lại
    đúng đoạn đã bỏ. Nhóm từ chối ở chế độ này chỉ còn 17 câu đối kháng;
  - `closedbook`: không tài liệu, 67 câu chống nhiễu và tích hợp.

### 10.2 Ma trận cấu hình

`src/eval/matrix.py`. Model: **D** = `qwen2.5:3b-instruct-q4_K_M` (model chính); **L** = `qwen2.5-3b-llamacpp:q4_K_M`
(base qua cùng quy trình GGUF với bản fine-tune, 9.3); **F** = `qwen2.5-3b-vialpaca:q4_K_M` (fine-tune M5). Mọi
cấu hình đặt bằng `--set`, không sửa `configs/default.yaml`.

| Ưu tiên | Cấu hình | Model | Ngữ cảnh | Khác config mặc định | Lượt |
|---|---|---|---|---|---:|
| P1 | `full` / `full-given` | D | retrieved / given | — (hệ thống đầy đủ) | 2 |
| P1 | `rag1` / `rag1-given` | D | retrieved / given | không Planner, `max_rounds = 0` (chỉ Writer) | 2 |
| P1 | `base-given` / `ft-given` | L / F | given | — | 2 |
| P2 | `base` / `ft` | L / F | retrieved | — | 1 |
| P2 | `noplanner` | D | retrieved | không Planner | 1 |
| P2 | `rounds1-given` / `rounds3-given` | D | given | `max_rounds` 1 / 3 | 1 |
| P2 | `gate-given` | D | given | `answerability_check = true` (8.12) | 1 |
| P3 | `closedbook` | D | không tài liệu | prompt `src/eval/prompts/closedbook.txt` | 1 |

- Ma trận chốt trước khi chạy test. Chạy thử trên **val** (18 câu, 3 câu mỗi loại con, `--eval val`, 86 phút) chỉ
  để kiểm code và đo thời gian. Không chọn cấu hình, prompt hay ngưỡng nào theo kết quả test.
- Closed-book dùng prompt mới (đã duyệt), tham số sinh của Writer, và câu từ chối riêng "Tôi không biết câu trả lời
  cho câu hỏi này." Đây là mốc "không tài liệu": cho biết model 3B tự biết được bao nhiêu.

### 10.3 Sinh câu trả lời (script 1)

- `m6_generate.py` lần lượt gọi `run_pipeline.py` (closed-book: `m6_closedbook.py`) cho từng cấu hình:
  - kiểm fingerprint của inputs;
  - khoá file để không chạy song song hai batch GPU;
  - unload model khác khỏi Ollama;
  - chạy lại một lần các câu lỗi (`--retry-errors`);
  - ghi trạng thái vào `runs_index.json`, nên chạy lại cùng lệnh thì chạy tiếp từ chỗ dừng.

  Kết quả từng run nằm trong `outputs/runs/m6-<cấu hình>-r<lượt>/` (gitignore).
- **Lượt chạy test** (2026-12-24): P1 (12 run) mất 265,9 phút, P2 + P3 (7 run) mất 140,6 phút. Tổng cộng 1.755 câu
  trả lời trong ~6,8 giờ. Không câu nào error. Có 1 câu degraded (`ft`, LegalRAG-01774): Critic trả JSON không
  parse được nên pipeline giữ bản nháp.

### 10.4 Chấm điểm (script 2)

- **Thang chấm** (`docs/results/m6_grading_rubric.md`), điểm 0–1 cho mỗi câu, bảng nhân 100:

  | Nhóm | Verdict → điểm |
  |---|---|
  | Chống nhiễu | correct 1, partial 0,5, incorrect 0, refused 0 |
  | Từ chối | refused 1, hedged 0,5, answered 0 |
  | Tích hợp | số ý chính được nêu / k; refused 0. Ghi thêm cờ "có ý sai" |

- **Chấm mỗi câu trả lời một lần**: câu trả lời trùng chữ (sau chuẩn hoá) chỉ chấm một lần. Bản nháp Writer cũng
  được chấm khi khác bản cuối, để đo tác dụng của Critic–Editor.
- **Câu từ chối nguyên văn** (`REFUSAL_TEXT`, câu từ chối của closed-book) điền điểm bằng quy tắc: 74 câu.
- **Gói chấm**:
  - ẩn danh, không có tên cấu hình hay model;
  - chia theo nhóm, thứ tự mục đã xáo;
  - mỗi gói ≤ 30 mục và ≤ 35.000 ký tự;
  - 5% số mục lặp lại ở một gói khác, để đo độ ổn định của người chấm.

  Tổng cộng 20 gói, 530 mục (505 câu trả lời + 25 mục lặp).
- **Người chấm**: Claude Opus 5.6 (effort High). Người dùng dán từng gói vào một cuộc trò chuyện mới và lưu khối
  JSONL trả về. Lệnh `import` kiểm id, verdict và danh sách ý được nêu; cả 20 gói hợp lệ ngay lần đầu.
- **Độ ổn định**: 25/25 mục lặp được chấm trùng hẳn, cả verdict lẫn tập ý. Kiểm ngẫu nhiên 8 mục lúc nhập: verdict
  và lý do khớp đáp án chuẩn. Không có người chấm thứ hai (10.10).

### 10.5 Kết quả

Điểm 0–100, trung bình 2 lượt ở P1 (hai lượt giống hệt nhau, 10.8). "Từ chối" ở chế độ retrieved chỉ gồm 17 câu đối
kháng; ở given gồm 17 câu đối kháng + 16 câu thiếu tài liệu. "Tất cả" là trung bình các câu, không trọng số theo nhóm.

| Cấu hình | Model | Ngữ cảnh | Chống nhiễu | Từ chối | Tích hợp | Tất cả |
|---|---|---|---:|---:|---:|---:|
| `full` | D | retrieved | 73,5 | 17,6 | 29,9 | 45,1 |
| `rag1` | D | retrieved | 75,0 | 20,6 | 28,2 | 45,6 |
| `noplanner` | D | retrieved | 73,5 | 17,6 | 28,2 | 44,4 |
| `base` | L | retrieved | 73,5 | 52,9 | 28,3 | 51,6 |
| `ft` | F | retrieved | 73,5 | 0,0 | 29,9 | 41,5 |
| `full-given` | D | given | 77,9 | 66,7 | 35,5 | 60,2 |
| `rag1-given` | D | given | 86,8 | 57,6 | 37,0 | 60,7 |
| `rounds1-given` | D | given | 80,9 | 63,6 | 36,0 | 60,4 |
| `rounds3-given` | D | given | 83,8 | 66,7 | 35,5 | 62,2 |
| `gate-given` | D | given | 57,4 | 84,8 | 9,9 | 50,8 |
| `base-given` | L | given | 75,0 | 63,6 | 30,9 | 56,7 |
| `ft-given` | F | given | 83,8 | 30,3 | 38,3 | 51,2 |
| `closedbook` | D | không | 11,8 | — | 13,3 | 12,5 |

Tách nhóm từ chối ở chế độ given (đối kháng / thiếu tài liệu):

| | `full-given` | `rag1-given` | `base-given` | `ft-given` | `gate-given` |
|---|---:|---:|---:|---:|---:|
| Đối kháng | 35,3 | 17,6 | 35,3 | 0,0 | 70,6 |
| Thiếu tài liệu | 100,0 | 100,0 | 93,8 | 62,5 | 100,0 |

So sánh ghép cặp: bootstrap 10.000 lần trên câu, CI 95%; bảng đầy đủ ở `m6_comparisons.csv`.

| A vs B | Phạm vi | A − B | CI 95% | Thắng/thua (câu) |
|---|---|---:|---|---:|
| `full` vs `rag1` (pipeline, retriever thật) | tất cả (84) | −0,5 | [−2,7; +1,3] | 3/3 |
| `full-given` vs `rag1-given` (pipeline, ngữ cảnh cho sẵn) | tất cả (100) | −0,5 | [−5,3; +4,5] | 3/6 |
| | chống nhiễu | −8,8 | [−20,6; 0,0] | 0/3 |
| | từ chối | +9,1 | [0,0; +21,2] | 3/0 |
| `ft` vs `base` (fine-tune, retriever thật) | tất cả (84) | **−10,1** | [−19,6; −0,9] | 14/19 |
| | từ chối | **−52,9** | [−76,5; −29,4] | 0/9 |
| `ft-given` vs `base-given` (fine-tune, cho sẵn) | tất cả (100) | −5,5 | [−14,4; +2,9] | 16/18 |
| | từ chối | **−33,3** | [−48,5; −18,2] | 0/11 |
| | tích hợp | **+7,5** | [+0,4; +15,3] | 9/4 |
| `full` vs `noplanner` | tất cả (84) | +0,7 | [−0,2; +1,9] | 3/1 |
| `full-given` vs `rounds1-given` | tất cả (100) | −0,2 | [−3,2; +2,8] | 1/2 |
| `rounds3-given` vs `full-given` | tất cả (100) | +2,0 | [0,0; +5,0] | 2/0 |
| `gate-given` vs `full-given` | tất cả (100) | **−9,4** | [−18,4; −0,4] | 8/30 |
| `full` vs `closedbook` | tất cả (67) | **+39,5** | [+28,1; +50,6] | 45/7 |

### 10.6 Đọc kết quả

1. **Pipeline đầy đủ không tốt hơn RAG một bước** (Writer đọc câu hỏi gốc + 5 chunk), ở cả hai chế độ ngữ cảnh
   (−0,5 điểm, CI chứa 0), trong khi tốn 2,2–3,4 lời gọi LLM mỗi câu so với 1. Tách theo nhóm, với ngữ cảnh cho sẵn:
   - từ chối +9,1: Critic–Editor đổi 3 câu trả lời sai thành câu từ chối. Bản nháp của hai bên giống hệt nhau, nên
     đây đúng là tác dụng của vòng sửa;
   - chống nhiễu −8,8: −5,9 vì Writer ra bản nháp khác (runtime, 10.8), −2,9 vì Critic–Editor sửa 1 câu đúng thành
     sai;
   - tích hợp −1,5: Editor làm rơi ý ở 3 câu.

   Với retriever thật, Critic–Editor sửa 12/68 bản nháp chống nhiễu (tính theo câu × lượt): không bản nào tốt hơn,
   2 bản kém đi.

   Critic chấp nhận bản cuối ở 91–96% số câu. Riêng câu đối kháng, Critic chấp nhận 13/14 câu trả lời sai (`full`) và 11/11
   (`full-given`), đúng kiểu lỗi 7.9.2 và 8.9.1.
2. **Fine-tune trên vi-alpaca làm mất khả năng từ chối**. Với retriever thật, `ft` kém `base` 10,1 điểm (CI không
   chứa 0); F không từ chối câu đối kháng nào (0/17, cả hai chế độ). Câu thiếu tài liệu từ 93,8 xuống 62,5. Đổi lại,
   tích hợp +7,5 với ngữ cảnh cho sẵn (CI [+0,4; +15,3], sát 0), nhưng không lặp lại với retriever thật (+1,6). Chống nhiễu
   +8,8 (cho sẵn), CI chứa 0. Khi bỏ 11 câu bị gắn cờ (10.10), mức kém tổng thể −9,3 và mức hơn ở tích hợp +6,8 đều
   có CI chạm 0; chỉ mức kém ở nhóm từ chối là vững. F gần như bỏ trích dẫn: 2,3% câu trả lời có `[k]`, trong khi D là 53–62%. Đúng rủi ro
   đã ghi ở 9.8: vi-alpaca luôn trả lời và không có tài liệu đánh số.
3. **Cùng trọng số, khác cách quantize cũng chênh cỡ fine-tune.** L và D cùng là Qwen2.5-3B-Instruct, chỉ khác quy
   trình GGUF (9.3).
   - Với retriever thật, L hơn D +6,5 [+0,3; +13,6]. Toàn bộ chênh lệch nằm ở câu đối kháng: 52,9 so với 17,6,
     thắng/thua 6/0.
   - Với ngữ cảnh cho sẵn, chiều ngược lại: D hơn L 3,5 [−8,4; +1,2], vì L kém ở tích hợp (−4,6 [−8,9; −0,8]).

   Hệ quả: so trước/sau fine-tune phải lấy L làm mốc (M6 đã làm vậy). Chênh lệch nhỏ hơn cỡ này giữa hai model không
   nên quy cho phương pháp.
4. **Planner không có tác dụng đo được**: `full` vs `noplanner` +0,7 [−0,2; +1,9]. Truy vấn con chỉ làm ngữ cảnh
   khác đi ở 25/84 câu (tập chunk khác ở 22 câu). Ở 59 câu còn lại ngữ cảnh giống hệt, và bản nháp Writer cũng giống
   hệt (59/59).
5. **Số vòng Critic–Editor không quan trọng**. 1 vòng vs 2 vòng: −0,2. 3 vòng vs 2 vòng: +2,0, nhưng cả +2,0 đã có
   từ bản nháp Writer (nháp A − nháp B = +2,0), tức do runtime chứ không do vòng thứ ba. Giới hạn vòng hiếm khi chạm
   tới: hết `max_rounds` ở 2/100 câu (2 vòng) và 0/100 câu (3 vòng).
6. **Cổng "trả lời được không" lặp lại kết quả M4** (8.12) trên bộ test: từ chối +18,2 [+6,1; +33,3], nhưng chống
   nhiễu −20,6 và tích hợp −25,6 (cổng đổi 21/33 câu expert thành câu từ chối). Tổng −9,4, CI không chứa 0. Giữ
   mặc định tắt. Khi bỏ 11 câu bị gắn cờ, tổng vẫn −10,2 (CI không chứa 0); riêng mức kém ở chống nhiễu có CI chạm 0.
7. **Tài liệu quan trọng; retriever tìm đúng, nhưng ngữ cảnh truy xuất làm Writer kém đi**.
   - `full` vs `closedbook`: +39,5 trên 67 câu. Closed-book có ý sai ở 11/32 câu tích hợp, các cấu hình có tài liệu
     ≤ 2/31.
   - Đoạn gold của câu chống nhiễu luôn có trong ngữ cảnh truy xuất (100%, hạng trung vị 1). Dù vậy, trên 84 câu
     chung, điểm vẫn thấp hơn ngữ cảnh cho sẵn: `full-given` vs `full` +7,5 [−0,7; +16,0].
   - Kém hơn rõ nhất ở câu đối kháng (17,6 so với 35,3) và LegalRAG (50,0 so với 72,7). Ở LegalRAG, đáp án vẫn có
     trong ngữ cảnh truy xuất ở 10/11 câu (bigram coverage ≥ 0,4), nên Writer bị nhiễu bởi các điều luật gần giống,
     không phải thiếu thông tin.
   - Tích hợp: 65,7% ý chính có trong ngữ cảnh truy xuất.
8. **Nhóm tích hợp thấp ở mọi cấu hình** (28–38). Câu trả lời nêu khoảng một phần ba số ý chính và hiếm khi sai (cờ
   ý sai ≤ 2/31 câu): model 3B chủ yếu bỏ sót, không bịa. Rubric dựa trên claim của một câu trả lời mẫu nên phạt cả
   câu trả lời đúng nhưng đi hướng khác (10.10).

### 10.7 Lỗi theo bước

Gán mỗi câu chưa đạt điểm tối đa cho một bước, theo thứ tự quy tắc ở `m6_summary.md` mục 6. Số dưới đây tính theo
câu × lượt.

- **Retriever** gần như không phải điểm nghẽn. Không câu chống nhiễu nào mất gold. Ở tích hợp, 6/66 câu của `full`
  thiếu quá nửa ý chính trong ngữ cảnh (`rag1`: 10/66).
- **Writer sai và Critic chấp nhận** là lỗi chiếm đa số, ví dụ ở `full`: 58/66 câu tích hợp, 16/68 câu chống nhiễu,
  24/34 câu đối kháng. Critic của model 3B không nhận ra câu trả lời dựa trên đoạn gần giống, và không nhận ra câu
  trả lời thiếu ý.
- **Critic–Editor làm kém đi**: `full` 2 câu chống nhiễu + 2 câu từ chối; `full-given` 6 câu tích hợp + 2 câu chống
  nhiễu. Với model D, Critic–Editor chỉ sửa được thành tốt hơn ở nhóm từ chối, với ngữ cảnh cho sẵn (`full-given`
  6/66). Với F có thêm 4 câu tích hợp và 2 câu chống nhiễu (`ft-given`).

→ Muốn cải thiện thì phải cải thiện khả năng kiểm tra (Critic), không phải truy xuất. Thêm một lượt kiểm tra cùng
model 3B (cổng, vòng thứ ba) không giúp (8.12, 10.6 mục 5–6).

### 10.8 Tái lập và dao động

- **Hai lượt của 6 cấu hình P1 giống hệt từng chữ**: 568/568 bản cuối. Vì vậy cột "±" và "% đổi nhãn" đều bằng 0.
  Ở M4, chạy lại trên cùng runtime chỉ giống 8/9 câu.
- **Writer lệch giữa các cấu hình**, dù cùng prompt (cùng số token prompt, cùng ngữ cảnh), temperature 0, seed 42.
  So với `rag1-given`, bản nháp Writer khác ở 8/100 câu (`full-given`), 9/100 câu (`rounds1-given`) và 1/100 câu
  (`rounds3-given`, `gate-given`). Đây là hiện tượng đã gặp ở 8.12: output phụ thuộc chuỗi request đứng trước trong
  Ollama (trạng thái cache/slot), và giữ nguyên khi chạy lại đúng chuỗi đó.

  Vậy "tái lập bằng seed" đúng với việc chạy lại cùng một cấu hình, nhưng hai cấu hình chỉ khác phần sau Writer vẫn
  có thể khác nhau ở vài câu. Bảng so sánh (`m6_summary.md` mục 4) có cột "nháp giống" và "nháp A − nháp B" để tách
  phần này khỏi tác dụng của Critic–Editor.
- **Người chấm**: 25/25 mục lặp trùng nhau (10.4).
- **Latency phụ thuộc trạng thái máy**: lượt 1 của `full` và `full-given` (10:40–12:20) chậm 1,5–2 lần lượt 2, dù
  cùng số lời gọi và cùng số token. Vì vậy so chi phí bằng số lời gọi và số token.

### 10.9 Chi phí

Latency lấy từ lượt chạy lúc máy ở trạng thái bình thường (lượt 2 hoặc P2), đơn vị giây/câu.

| Cấu hình | Lời gọi LLM TB | Token vào/ra TB | Latency TB (s) |
|---|---:|---|---:|
| `full` | 3,36 | 3.549 / 286 | 19,6 |
| `rag1` | 1,00 | 1.119 / 65 | 4,5 |
| `full-given` | 2,18 | 2.557 / 190 | 13,6 |
| `rag1-given` | 1,00 | 1.108 / 58 | 4,1 |
| `gate-given` | 2,42 | 2.773 / 167 | 12,2 |
| `closedbook` | 1,00 | 173 / 66 | 3,6 |

Pipeline đầy đủ chậm ~4,4 lần RAG một bước (retriever thật) mà không tốt hơn (10.6 mục 1).

### 10.10 Hạn chế

- 100 câu, mỗi loại con chỉ 11–17 câu → CI rộng. Phần lớn chênh lệch cỡ 1–3 câu không kết luận được.
- Chỉ có một người chấm, là một LLM, và không đối chiếu với người chấm. 25 mục lặp trùng 100% chỉ cho thấy người
  chấm nhất quán, chưa cho thấy chấm đúng.
- Cả hai lượt kiểm nhãn đều do AI làm trước rồi người dùng xác nhận (10.1). Lượt thứ hai làm sau khi đã chấm, nên
  chỉ dùng cho bảng độ nhạy, không dùng để sửa bộ câu.
- **Độ nhạy**: bỏ 11 câu bị gắn cờ sau khi chấm rồi tính lại (`m6_summary.md` mục 10). Không kết luận nào đổi
  chiều. Ba chênh lệch vốn sát ngưỡng có CI chạm 0: `ft` vs `base` tất cả (−9,3 [−20,0; +0,7]), `ft-given` vs
  `base-given` tích hợp (+6,8 [−0,8; +15,2]), cổng ở chống nhiễu (−17,2 [−37,9; +3,5]). Các kết luận chính vẫn giữ:
  pipeline không hơn RAG một bước, fine-tune mất khả năng từ chối, cổng kém tổng thể, có tài liệu hơn closed-book.
- Ý chính của nhóm tích hợp là claim của ExpertQA (dịch bằng GPT-4) cho một câu trả lời mẫu. Câu trả lời đúng mà
  khác hướng bị điểm thấp.
- `noise_bkai` dễ hơn các loại khác (nhiễu khác chủ đề). `noise_legal` dựa trên nhãn gold đã lọc (6.7).
  Chế độ retrieved không có câu thiếu tài liệu.
- Runtime làm Writer lệch giữa các cấu hình (10.8). Mốc L vs D cho thấy riêng cách quantize đã tạo chênh lệch cỡ
  6 điểm.
- Chỉ đo một base model 3B. F là SFT trên vi-alpaca, không phải trên dữ liệu RAG có trích dẫn và câu từ chối; kết
  quả âm ở mục 10.6.2 là của cách fine-tune này, không phải của fine-tune nói chung. Hướng tiếp theo đã nêu ở 9.8
  (cần hỏi trước).

### 10.11 Chạy lại

```
python scripts/m6_build_eval_set.py --eval test --check     # dựng lại 100 câu, so fingerprint
python scripts/m6_generate.py --eval test --priority 1      # P1, ~4,5 giờ; chạy lại = chạy tiếp
python scripts/m6_generate.py --eval test --priority 2 3    # P2 + P3, ~2,5 giờ
python scripts/m6_grading.py export --eval test             # → outputs/m6/grading/packets/pNNN.md
# dán từng gói vào chatbot (mỗi gói một cuộc trò chuyện), lưu JSONL trả về: outputs/m6/grading/returned/pNNN.jsonl
python scripts/m6_grading.py import outputs/m6/grading/returned/p001.jsonl --eval test --grader "<tên chatbot>"
python scripts/m6_grading.py status --eval test
python scripts/m6_report.py --eval test                     # → docs/results/m6_*.csv, m6_summary.md
pytest tests/eval                                           # test cần Ollama đánh dấu ollama
```

Thêm `--eval val` vào mọi lệnh trên để chạy trên 18 câu val (đầu ra ở `outputs/m6/val/`).

## 11. Cải thiện sau eval (M6a–M6d)

M6 cho thấy ba chỗ yếu: câu đối kháng (17,6–35,3), tích hợp (28–38) và vòng Critic–Editor không hơn RAG một bước.
Người dùng chọn cải thiện theo hai hướng: PA1 là prompt + cấu hình (M6b), PA2 là SFT trên dữ liệu dạng RAG (M6c). Bộ
test 100 câu đã dùng để rút ra các nhận xét trên, nên mọi thử nghiệm và lựa chọn từ đây làm trên bộ **dev** dựng từ
phần val. Dự định ban đầu là chạy lại test một lần ở M6d với cấu hình đã chốt; vì cấu hình được chọn trùng với `rag1` của
M6 nên M6d dùng lại kết quả test đã có, không chạy thêm (11.5). Tổng kết cả mục: 11.6.

### 11.1 Bộ dev, chỉ số tự động, mốc (M6a, 2026-12-26)

**Bộ dev** (`docs/results/m6a_dev_set.json`, fingerprint `ac2003d9a5402e97…`)

- 100 câu từ split `val`, cùng code, quy tắc, seed và số câu mỗi loại con với bộ test (10.1): 17 đối kháng, 16 thiếu
  tài liệu, 12 viQuAD, 11 BKAI, 11 LegalRAG, 33 expert. Mọi loại con đều đủ ứng viên, không phải đổi số câu.
- Dùng bằng `--eval dev`: input và log ở `outputs/m6/dev/`, run ở `outputs/runs/m6dev-*`. Bộ `val` 18 câu giữ nguyên
  để kiểm code. Bộ test, tên run và bảng M6 không đổi (có test kiểm).
- **Kiểm nhãn** (`m6a_label_review.md`), làm trước khi chạy model: loại 56 câu, lý do từng câu ở `EXCLUDED_DEV`
  trong `src/eval/review.py`: 33 đối kháng (đọc cả 69 câu `is_impossible` của val), 3 thiếu tài liệu, 4 viQuAD,
  4 LegalRAG, 12 expert. Claude (AI) kiểm trước; người dùng xác nhận 2026-12-26 và giữ 7 câu còn phân vân.

**Chỉ số tự động** (`src/eval/auto_metrics.py`): tất định, không gọi LLM.

| Nhóm | Điểm một câu |
|---|---|
| Từ chối | 1 nếu bản cuối là câu từ chối cố định, 0 nếu không |
| Chống nhiễu | 1 nếu không từ chối và bigram coverage của đáp án tham chiếu trong câu trả lời ≥ 0,35 |
| Tích hợp | số ý chính có bigram coverage ≥ 0,30 / số ý chính; từ chối = 0 |

Hai ngưỡng chọn một lần, là ngưỡng có kappa cao nhất với điểm chatbot của M6. **Điểm M6 trên test chỉ dùng cho việc
này**, không dùng để chọn prompt hay cấu hình. Độ khớp trên 556 cặp (câu, câu trả lời) khác nhau
(`m6a_metric_agreement.md`):

| Nhóm | Accuracy | Kappa | Kappa khi bỏ một câu | Spearman thứ hạng cấu hình | Cách dùng |
|---|---:|---:|---:|---:|---|
| Từ chối | 0,99 | 0,98 | – | 0,99 (12 cấu hình) | thay được điểm chatbot, khi hệ thống còn dùng câu từ chối cố định |
| Tích hợp (từng ý; P 0,88, R 0,85) | 0,92 | 0,80 | 0,80 | 0,88 (13) | so phương án, đọc kèm độ dài câu trả lời |
| Chống nhiễu | 0,84 | 0,67 | 0,60 | 0,71 (13) | chỉ để loại phương án giảm điểm rõ |
| Tất cả | – | – | – | 0,96 (13) | so tổng thể |

- "Kappa khi bỏ một câu": chọn ngưỡng trên các câu còn lại rồi chấm câu bị bỏ. Ngưỡng 0,30 được chọn ở 32/33 lượt,
  0,35 ở 32/34 lượt, nên ngưỡng không phụ thuộc vào một vài câu.
- Trong 35 ô so sánh ghép cặp, chatbot thấy khác biệt rõ (CI không chứa 0) ở 11 ô; chỉ số tự động cùng dấu ở cả 11
  và cũng rõ ở 8. Chỉ số tự động thấy khác biệt rõ ở 10 ô, chatbot cùng dấu ở cả 10.
- Chống nhiễu yếu nhất ở BKAI (kappa 0,51, thấp hơn chatbot trung bình 12,9 điểm), vì hai lý do. Chatbot cho 0,5 điểm
  khi đúng một phần (16/74 câu trả lời BKAI), còn chỉ số chỉ có 0 hoặc 1. Câu trả lời đúng nhưng ngắn hoặc diễn đạt
  khác bị tính sai: 10 câu trả lời BKAI (thuộc 4 câu hỏi) và 6 câu LegalRAG (trung vị 8 âm tiết, đáp án tham chiếu
  61). Vì vậy cấu hình trả lời ngắn dễ bị chấm thấp, ví dụ `ft-given` (70,6 so với 83,8 của chatbot).

**Mốc trên dev** (`m6a_dev_baseline.md`): 9 cấu hình hiện tại, 1 lượt, 803 câu trả lời trong 247 phút. Không câu nào
error; 6 câu degraded, đều do Critic trả JSON không parse được (`critic_unparsed`) nên pipeline giữ bản nháp.

| Cấu hình | Ngữ cảnh | Chống nhiễu | Từ chối | Tích hợp | Tất cả |
|---|---|---:|---:|---:|---:|
| `full` | retrieved | 70,6 | 41,2 | 39,1 | 52,3 |
| `rag1` | retrieved | 67,6 | 23,5 | 45,1 | 49,9 |
| `base` | retrieved | 73,5 | 29,4 | 38,1 | 50,7 |
| `ft` | retrieved | 70,6 | 0,0 | 35,9 | 42,7 |
| `full-given` | given | 73,5 | 72,7 | 51,7 | 66,0 |
| `rag1-given` | given | 82,4 | 60,6 | 52,9 | 65,4 |
| `base-given` | given | 76,5 | 75,8 | 48,3 | 66,9 |
| `ft-given` | given | 70,6 | 27,3 | 43,6 | 47,4 |
| `closedbook` | không | 20,6 | – | 7,0 | 13,9 |

Dev lặp lại các kết luận chính của M6:

- Pipeline đầy đủ không hơn rõ RAG một bước ở điểm tổng: +2,4 (retrieved) và +0,6 (given), CI đều chứa 0. Với ngữ
  cảnh cho sẵn, vẫn thấy đánh đổi cũ: từ chối +12,1, chống nhiễu −8,8.
- Critic–Editor chỉ giúp nhóm từ chối (`full-given`: 4 câu tốt hơn, 0 kém hơn). Ở chống nhiễu và tích hợp, nó làm
  5 câu kém đi và chỉ 1 câu tốt hơn.
- Fine-tune vi-alpaca mất khả năng từ chối: −48,5 (given), −29,4 (retrieved); `ft` không từ chối câu đối kháng nào.
- Có tài liệu hơn hẳn closed-book: +41,2.
- Retriever tìm đủ gold cho câu chống nhiễu (100%), nhưng chỉ có 62–64% ý chính của câu tích hợp.

Dev khác test ở ba điểm, cần nhớ khi đọc kết quả M6b–M6c:

- **Fine-tune và tích hợp (given)**: test +7,5 (chatbot; chỉ số tự động +6,0), dev −4,8 [−13,9; +3,7]. Cùng một chỉ
  số mà hai bộ câu cho hai chiều, nên lợi ích này không vững. Trên test, CI vốn đã sát 0.
- **L so với D ở câu đối kháng (retrieved)**: test L hơn D 29,4 (tự động; chatbot 35,3), dev L kém D 11,8
  [−35,3; +11,8]. Nhóm này chỉ có 17 câu, mỗi câu 5,9 điểm, nên chênh lệch vài câu không kết luận được gì.
- **`full` so với `rag1` ở tích hợp**: dev −6,0 [−11,1; −1,3], test +0,3 (tự động). Khoảng một nửa (−3,2) có sẵn từ
  bản nháp Writer, vì Planner đổi ngữ cảnh; phần còn lại do Editor làm rơi ý ở 3 câu.

Mức điểm tích hợp ở dev cũng cao hơn test (given: 52–53 so với 34–35, cùng chỉ số). Hai bộ khác câu hỏi nên chỉ so
các cấu hình trên cùng một bộ.

**Hạn chế**

- Chỉ số tự động chỉ so chữ: không thấy câu trả lời nói ngược hoặc thêm ý sai, và bỏ sót câu diễn đạt khác. Câu dài
  dễ được chấm rộng hơn (tương quan giữa độ dài và sai lệch: 0,22), nên một prompt khiến Writer chép dài có thể tăng
  điểm giả. Bảng mốc in kèm độ dài trung vị để kiểm.
- Độ khớp đo trên câu trả lời của các cấu hình M6. Prompt mới có thể đổi văn phong và làm độ khớp đổi theo; dev không
  được chatbot chấm nên chưa kiểm được. Kết luận cuối vẫn dựa vào điểm chatbot trên test (M6d dùng lại điểm của M6, 11.5).
- Dev không hoàn toàn mới: M2 đã chọn retriever trên val, và dev trùng 12 câu với bộ val 18 câu, 4 câu với bộ chạy thử
  và 9 câu với bộ đo cổng của M4. Con số tuyệt đối ở chế độ retrieved vì thế có thể hơi lạc quan.
- Dev và test không chung nhóm đoạn gốc nào (theo cách chia của M1), nhưng 9 câu dev có đoạn ngữ cảnh trùng nội dung
  với ngữ cảnh của bộ 100 câu test; ở 2 câu (viQuAD-00679, LegalRAG-00213) đoạn trùng là đoạn gold của câu dev.
- Khi kiểm nhãn câu chống nhiễu, đoạn nhiễu chỉ được đọc ~160 ký tự đầu, phần còn lại dựa vào quy tắc tự động.
- 1 lượt mỗi cấu hình (ở M6 hai lượt giống hệt nhau). CI 95% của điểm tổng rộng cỡ ±5–9 điểm, nên dev chỉ phân biệt
  được các thay đổi lớn.
- Latency của đợt này cao hơn M6 (`full` 34,3 so với 19,6 s/câu) dù số lời gọi LLM tương đương (3,33 so với 3,36), do
  trạng thái máy (10.8). So chi phí bằng số lời gọi và token.

**Chạy lại**

```
python scripts/m6_build_eval_set.py --eval dev --check      # dựng lại bộ dev, so fingerprint
python scripts/m6_generate.py --eval dev --reps 1 --runs full rag1 full-given rag1-given base-given ft-given closedbook base ft
python scripts/m6a_auto_score.py --eval dev                 # → docs/results/m6a_dev_baseline.md, m6a_dev_*.csv
python scripts/m6a_auto_score.py --eval test                # độ khớp với chatbot, chỉ đọc kết quả M6 đã lưu
pytest tests/eval
```

Không chạy `m6_build_eval_set.py` thiếu `--check` cho bộ test: file kiểm nhãn sẽ mất các ô người dùng đã tick.

### 11.2 Prompt Writer và cấu hình, chọn trên dev (M6b, 2026-12-26)

**Kết quả: không phương án nào trong 7 phương án đạt tiêu chí. Cấu hình được chọn là V0, tức RAG một bước với prompt
Writer gốc** (`configs/m6b.yaml`). Bảng đầy đủ: `docs/results/m6b_dev_results.md`, `m6b_dev_{scores,runs,comparisons}.csv`.

**Chọn prompt bằng config**

- Thêm `agents.writer.template` (mặc định `writer`). Writer nạp prompt lúc khởi tạo, báo lỗi ngay nếu không có file
  hoặc sai biến. Prompt mới là file mới `writer_v5..v8.txt`; `writer.txt` (version 4, sha1 `33ec05517bc1`) giữ nguyên.
- `config_fingerprint` bỏ trường này khi bằng mặc định, nên mã hash của 38 run cũ (M6, M6a, val) không đổi. Khi khác
  mặc định, mã hash gồm tên và sha1 nội dung prompt.
- Ma trận M6b (`M6B_RUNS` trong `src/eval/matrix.py`) tách khỏi ma trận M6: chỉ chạy khi gọi đúng tên và bị từ chối
  với `--eval test`.

**Tiêu chí**, khai báo và duyệt trước khi chạy, viết thành code trong `src/eval/m6b.py`:

1. Điểm chính là trung bình điểm "Tất cả" của given và retrieved (V5, V6 chỉ có retrieved).
2. Loại nếu chống nhiễu giảm quá 3 điểm (trung bình các chế độ) hoặc latency quá 2× V0.
3. Hơn bản đơn giản hơn dưới 2 điểm thì giữ bản đơn giản hơn.
4. Vòng Critic–Editor chỉ giữ nếu hơn ít nhất 3 điểm; bước này không áp giới hạn latency.

**Phương án và số đo** (dev, 1 lượt, 1.272 câu trả lời, 0 error, 1 degraded). V1–V4 so prompt; V5–V7 thêm từng phần
vào cấu hình đang giữ, và vì bước nào cũng bị loại nên cả ba đều so với V0.

| Phương án | Giả thuyết | Điểm | So với V0 [CI 95%] | Chống nhiễu | Latency | Kết luận |
|---|---|---:|---:|---:|---:|---|
| V0: prompt gốc, chỉ Writer | mốc (`rag1` chạy lại) | 58,7 | – | – | 1× | **chọn** |
| V1: `writer_v5` | đủ ý, bỏ mức 150 từ → tích hợp tăng | 52,5 | −6,2 [−10,9; −1,2] | −5,9 | 0,98× | loại |
| V2: `writer_v6` | kiểm đúng đối tượng → chặn câu đối kháng | 59,5 | +0,7 [−4,2; +5,9] | −4,4 | 1,03× | loại |
| V3: `writer_v7` = V1 + V2 | hai lợi ích cộng lại | 54,9 | −3,8 [−10,2; +2,8] | −11,8 | 0,96× | loại |
| V4: `writer_v8` = V3 + 2 ví dụ | ví dụ giúp model 3B theo đúng yêu cầu | 55,0 | −3,8 [−10,8; +3,6] | −10,3 | 1,07× | loại |
| V5: `top_k` 8, 2400 token | nhiều ý chính hơn trong ngữ cảnh | 50,4 | −2,0 [−7,7; +3,5] | +2,9 | 1,27× | loại |
| V6: + Planner | truy vấn con tìm thêm tài liệu | 52,3 | −0,0 [−3,7; +4,3] | +2,9 | 1,21× | loại |
| V7: + Critic–Editor, tối đa 2 vòng | vòng sửa bù lỗi của Writer | 60,5 | +1,8 [−2,1; +6,1] | −4,4 | 2,99× | loại |

V5, V6 so ở retrieved, nơi V0 được 52,4. Theo nhóm (retrieved / given):

| Phương án | Chống nhiễu | Từ chối | Tích hợp | Từ chối nhầm ở câu tích hợp (%) |
|---|---:|---:|---:|---:|
| V0 | 70,6 / 82,4 | 23,5 / 60,6 | 48,4 / 51,8 | 0 / 0 |
| V1 | 70,6 / 70,6 | 35,3 / 63,6 | 32,7 / 34,8 | 18 / 21 |
| V2 | 73,5 / 70,6 | 52,9 / 72,7 | 37,0 / 48,1 | 6 / 9 |
| V3 | 67,6 / 61,8 | 64,7 / 78,8 | 28,1 / 34,2 | 24 / 27 |
| V4 | 67,6 / 64,7 | 64,7 / 78,8 | 25,2 / 35,1 | 42 / 39 |
| V5 | 73,5 / – | 17,6 / – | 43,4 / – | 3 / – |
| V6 | 73,5 / – | 29,4 / – | 42,3 / – | 3 / – |
| V7 | 70,6 / 73,5 | 35,3 / 78,8 | 45,3 / 50,1 | 0 / 3 |

**Đọc kết quả**

- **Prompt chủ yếu dời ngưỡng từ chối.** V2–V4 từ chối đúng nhiều hơn hẳn (đối kháng, retrieved: 23,5 → 52,9–64,7),
  nhưng cũng từ chối câu trả lời được: trên 134 câu trả lời của hai nhóm còn lại, V0 từ chối nhầm 0, V2 8, V3 25,
  V4 35. V2 từ chối cả câu có đáp án nguyên văn trong tài liệu (viQuAD-02097, LegalRAG-00897, LegalRAG-01844). Cổng
  "trả lời được không" (8.12, 10.6) và Critic có cùng kiểu đánh đổi này.
- **Yêu cầu "đủ ý" cho kết quả ngược.** Câu tích hợp của V1 không dài hơn (trung vị 58 / 65 âm tiết, V0 là 66 / 66).
  Chỉ tính các câu V1 có trả lời, V1 vẫn thấp hơn V0 khoảng 8 điểm. Mức 150 từ và `max_tokens` vốn không phải giới
  hạn: bản nháp dài nhất của mốc M6a là 246/512 token.
- **Thêm đoạn không thêm điểm.** V5 đưa ý chính có trong ngữ cảnh từ 64,3% lên 70,5% nhưng tích hợp giảm 5,0. Ở given,
  ngữ cảnh có đủ 100% ý chính mà V0 cũng chỉ được 51,8. Hai số này gợi ý nút thắt nằm ở Writer 3B hơn là ở retriever.
- **Planner không đổi điểm tổng**, trong khi số lời gọi LLM tăng gấp đôi. Giống kết quả M6 trên test.
- **Critic–Editor chỉ giúp nhóm từ chối**: 8 câu trả lời tốt hơn bản nháp, 0 kém hơn. Ở chống nhiễu nó làm hỏng 3 câu
  (given), đều do đổi câu trả lời đúng thành câu từ chối; ở tích hợp 3 tốt hơn, 5 kém hơn. Giống M6a, với chi phí ~3×
  thời gian.

**Lựa chọn, dùng cho M6c và M6d**

- `configs/m6b.yaml`: file đầy đủ, chỉ khác mặc định ở `pipeline.use_planner: false` và `pipeline.max_rounds: 0`.
  Mã hash `39c6bd6f020f`, trùng với `rag1` của M6 (có test khoá).
- `configs/default.yaml` giữ nguyên (người dùng quyết định 2026-12-26): chênh lệch chưa rõ, và M6d cần so cũ với mới.
- **M6c dựng dữ liệu SFT bằng đúng prompt `src/agents/prompts/writer.txt`** (version 4, sha1 `33ec05517bc1`), cùng cách
  đánh số tài liệu và câu từ chối `REFUSAL_TEXT`. Đổi prompt sau khi train thì phải train lại.
- **M6d**: cấu hình này trên test chính là `rag1`/`rag1-given`, đã có kết quả ở M6, nên chạy lại không cho thông tin
  mới về M6b. Phần mới của M6d là model M6c. Nên chạy cả hệ thống đầy đủ (`full`), vì cấu hình được chọn không còn
  Planner, Critic và Editor lúc chạy.

**Lỗi còn lại của V0 trên dev**

- Câu đối kháng: sai 13/17 (retrieved), 10/17 (given). 5 câu sai ở mọi phương án retrieved, vì Writer lấy đoạn gần đúng
  và bỏ qua chi tiết bị đổi. Ví dụ viQuAD-01474 hỏi về "Tây Ban Nha", tài liệu nói về Puerto Rico.
- Câu tích hợp: khoảng một nửa số câu đạt dưới 50% ý chính (16/33 retrieved, 14/33 given), dù V0 không từ chối câu nào.
- Đây là hai chỗ M6c nhắm tới: dạy từ chối và tổng hợp đủ ý bằng dữ liệu, vì chỉ dẫn trong prompt không đạt được cả hai.

**Điểm khác với đề xuất đã duyệt** (đều quyết định trước khi chạy dev)

- Ví dụ từ chối của V4 đổi từ viQuAD-01597 sang viQuAD-00918: câu cũ dùng chung cả 3 đoạn với câu dev viQuAD-01600.
  Hai ví dụ (viQuAD-00918, expert-00109) lấy từ train; có test kiểm không trùng đoạn nào với dev và test.
- V4 đặt ví dụ từ chối trước. Trên 9 câu train của M3, thứ tự ngược lại từ chối nhầm 5/6 câu trả lời được, thứ tự này
  3/6. Sau đó prompt được khoá, không chỉnh theo kết quả dev.

**Hạn chế**

- Dev có 100 câu, CI của các chênh lệch rộng khoảng ±4–7 điểm. Kết luận đúng là "chưa thấy phương án nào hơn", không
  phải "chứng minh chúng không giúp". Riêng V1 kém hơn rõ.
- Điều kiện chống nhiễu khá chặt so với cỡ mẫu: một câu ở một chế độ là 1,5 điểm, nên V2 và V7 bị loại vì chênh ròng 3
  câu trả lời. Bỏ điều kiện này thì kết quả vẫn vậy: V2 hơn chưa đủ 2 điểm, V7 chưa đủ 3.
- Dao động do runtime: V0 là `rag1` chạy lại, 147/184 câu trả lời giống hệt, điểm trung bình hai chế độ lệch 1,1. Vì vậy
  chênh lệch 1–2 điểm không đáng tin.
- Chỉ số tự động so chữ, nên câu đúng nhưng ngắn bị tính sai (11.1). Một phần mức giảm chống nhiễu có thể do lỗi này.
- Chỉ thử một cách viết cho mỗi giả thuyết, không dò thêm để tránh quá khớp dev. Kết quả không loại trừ prompt khác.
- Ba bước V5–V7 chỉ thử riêng từng phần trên V0, không thử tổ hợp với nhau hay với prompt V2.

**Chạy lại**

```
python scripts/m6_generate.py --eval dev --runs v0 v0-given v1 v1-given v2 v2-given v3 v3-given v4 v4-given   # ~2 giờ
python scripts/m6_generate.py --eval dev --runs v5          # rồi v6, rồi v7 v7-given; tổng ~1,7 giờ
python scripts/m6b_report.py                                # → docs/results/m6b_dev_results.md, m6b_dev_*.csv
python scripts/run_pipeline.py --config configs/m6b.yaml --question "..."
pytest tests/eval tests/agents tests/pipeline
```

### 11.3 SFT LoRA trên dữ liệu dạng RAG (M6c, 2026-12-28)

**Kết quả: model mới (R) không đạt tiêu chí nên chưa dùng cho M6d.** R trích dẫn đúng khuôn và từ chối tốt hơn hẳn,
nhưng từ chối nhầm và trích sai câu ở nhóm chống nhiễu, và chép nguyên văn tài liệu thay vì tổng hợp. Bảng đầy đủ:
`docs/results/m6c_dev_results.md`, `m6c_dev_{scores,runs,comparisons}.csv`.

**Dữ liệu** (`src/training/rag_sft/`, chỉ từ phần train của `Vietnamese_RAG`; fingerprint `m6c_data_fingerprint.json`)

2.600 mẫu train và 150 mẫu holdout. Holdout chỉ dùng để chọn checkpoint và không chung nhóm đoạn với train.

| Loại | Câu trả lời mục tiêu | given | retrieved |
|---|---|---:|---:|
| expert (tích hợp) | đáp án gốc, trích dẫn dựng lại | 380 | – |
| BKAI | đáp án gốc + `[k]` | 200 | 330 |
| Legal | đáp án gốc + `[k]` | 150 | 270 |
| viQuAD | câu nguồn chứa đáp án + `[k]` | 250 | 300 |
| thiếu tài liệu (viQuAD, bỏ đoạn gold) | `REFUSAL_TEXT` | 340 | 215 |
| đối kháng (viQuAD, `is_impossible`) | `REFUSAL_TEXT` | 85 | 80 |

- Đầu vào của mỗi mẫu là đúng chuỗi Writer gửi lúc chạy (prompt `writer` v4, sha1 `33ec05517bc1`); có test so từng chữ
  cho cả 2.750 mẫu. Mẫu dài hơn 2.048 token bị bỏ, không cắt.
- Thứ tự tài liệu được xáo theo seed ở mọi mẫu. Nếu giữ thứ hạng của retriever, 70–83% trích dẫn đầu tiên là `[1]`.
- `[k]` trong `revised_answer` của expert trỏ tới nguồn của ExpertQA, không phải "Bối cảnh N" (chỉ khoảng 15% trùng), nên
  trích dẫn được dựng lại theo độ trùng bigram của từng câu.
- Chống rò rỉ: loại 715 đoạn có trong bộ dev và test; test kiểm không có id hay câu hỏi nào của val/test.
- Nhãn `is_impossible` của viQuAD nhiễu. Tôi (Claude) đọc 448 câu và loại 245: 141 câu thật ra trả lời được, 93 câu còn
  nghi ngờ, 11 câu lỗi chữ. Chỉ đọc câu hỏi, đáp án bẫy và câu nguồn, không đọc cả đoạn; **người dùng chưa kiểm lại**
  danh sách này (`m6c_adversarial_review.md`).
- Khác đề xuất đã duyệt: 165 mẫu đối kháng thay vì 300 (phần thiếu chuyển sang "thiếu tài liệu"), Legal retrieved 270 thay
  vì 300 (chuyển sang BKAI), thêm bộ lọc đáp án hỏng (bị cắt, lỗi mã hoá, lời chatbot).

**Huấn luyện** (Colab T4; `m6c_train_config.json`, `m6c_loss.csv`, `m6c_gguf_finetuned.json`)

- Như M5 (LoRA r16, lr 1e-4, 1 epoch, base fp16), khác: tối đa 2.048 token, batch 1 × tích luỹ 8, 325 step, eval mỗi 65 step.
- Eval loss trên holdout: 0,407 (base) → 0,186 → 0,166 → 0,158 → 0,154 → **0,152** (step cuối, cũng là tốt nhất).
- 1,82 giờ kể cả eval, 555 token/s, VRAM đỉnh 9,99 GB cấp phát / 14,11 GB giữ chỗ trên 14,6 GB. Xuất GGUF 15 phút.
- Chạy thử 30 step trước (loss 0,507 → 0,315 trên 32 mẫu). Cả hai lần chạy không gặp lỗi Colab nào và không bị ngắt.
- Về laptop: sha256 khớp, `qwen2.5-3b-ragsft:q4_K_M`, nằm trọn trong VRAM (2,16 GB, đo với bản chạy thử cùng kích thước).

**Tiêu chí**, duyệt trước khi train, code ở `src/eval/m6c.py`. So với L (`qwen2.5-3b-llamacpp:q4_K_M`, model gốc qua cùng
quy trình GGUF), cùng prompt và cấu hình M6b, trung bình given và retrieved. Cách hiểu "từng nhóm" ở dòng cuối được chốt
trước khi chạy R trên dev.

| Tiêu chí | Cần | Đo được | |
|---|---:|---:|---|
| Điểm "Tất cả" so với L | ≥ +3 | +17,3 [+9,6; +25,1] | đạt |
| Chống nhiễu so với L | ≥ −3 | −7,4 | **không đạt** |
| Từ chối nhầm ở chống nhiễu / tích hợp | ≤ 5% mỗi nhóm | 7,4% / 0% | **không đạt** |

**Theo nhóm** (dev, 552 câu trả lời, 0 error; given / retrieved)

| Model | Chống nhiễu | Từ chối | Tích hợp | Tất cả | Có trích dẫn (%) |
|---|---:|---:|---:|---:|---:|
| L: gốc | 79,4 / 73,5 | 60,6 / 23,5 | 51,4 / 44,1 | 64,0 / 51,9 | 41 / 55 |
| R: fine-tune RAG | 73,5 / 64,7 | 84,8 / 70,6 | 95,5 / 64,6 | 84,5 / 65,9 | 100 / 100 |
| F: fine-tune vi-alpaca (M5) | 70,6 / 67,6 | 24,2 / 0,0 | 43,6 / 35,4 | 46,4 / 41,3 | 0 / 1 |

**Đọc kết quả**

- **Từ chối tốt hơn thật.** Mỗi chế độ có 8 câu tốt hơn, 0 câu kém hơn; câu đối kháng retrieved từ 23,5 lên 70,6. Đây là
  mức các prompt V2–V4 của M6b đạt được (52,9–64,7) hoặc hơn, với ít lượt từ chối nhầm hơn V3, V4 (5 so với 25 và 35 trên
  134 câu trả lời).
- **Trích dẫn đạt mục tiêu**: mọi câu trả lời có `[k]`; ở chống nhiễu, 100% (given) và 93,5% (retrieved) trích đúng đoạn
  gold.
- **Điểm tích hợp không chứng minh được khả năng tổng hợp.** R chép: khoảng 2/3 câu trả lời chứa ≥ 90% bigram của toàn bộ
  ngữ cảnh. Với retriever, R chép gần nguyên vẹn cả 39/62 đoạn không thuộc câu hỏi (L: 1/62). Chỉ số tự động lại thưởng
  cho việc này: ghép nguyên văn mọi tài liệu, không dùng LLM, được 100 (given) và 67,3 (retrieved), cao hơn R. Vì vậy
  **+17,3 là con số bị thổi phồng**. Bỏ nhóm tích hợp, R hơn L +9,4 [−1,7; +20,0], CI chứa 0.
- **Nguyên nhân chép nằm ở dữ liệu tôi dựng.** Đáp án expert vốn là các claim ghép lại, và bộ lọc "nêu đủ mọi claim" chỉ
  giữ đúng loại này: trung vị 84% bigram của ngữ cảnh có trong đáp án mục tiêu (các loại khác 3–6%). Chỉ số đo độ chép đã có
  từ M6b nhưng tôi không chạy nó trên dữ liệu train trước khi train.
- **Từ chối nhầm chỉ xảy ra ở viQuAD**: 5 lượt trên 4 câu (00133, 00381, 01390, 02097), không có ở BKAI, Legal hay expert.
  Mọi mẫu từ chối đều lấy từ viQuAD, tức 720/1.270 (57%) mẫu viQuAD là từ chối. Giả thuyết: model học "câu kiểu viQuAD thì
  hay phải từ chối". Chưa kiểm chứng bằng thí nghiệm riêng.
- **Trích sai câu nguồn**: 01505, 02097 (given), 01721 (retrieved) chép một câu không trả lời câu hỏi. Mục tiêu viQuAD là
  chép câu nguồn, nên model chọn sai câu thì sai hẳn.
- Trong 10 lượt kém hơn L ở chống nhiễu, BKAI_RAG-00831 thật ra đúng ("Tên lửa hành trình Kalibr"), do chỉ số so chữ. Bỏ
  lượt này thì mức giảm vẫn khoảng −6, kết luận không đổi.
- Latency 1,44× L vì câu trả lời dài hơn (102–120 so với 66–75 token).

**Lựa chọn cho M6d**: theo tiêu chí, giữ `configs/m6b.yaml` với model gốc. Có train bản thứ hai hay không do người dùng
quyết định (thoả thuận khi duyệt đề xuất). Sau đó người dùng đồng ý train bản 2, xem 11.4.

**Hạn chế**

- Một lượt chạy, một tỉ lệ dữ liệu, một seed. Nhóm từ chối ở retrieved chỉ có 17 câu.
- Chỉ số tích hợp của M6a chỉ kiểm được trên các model không chép. Với model đã fine-tune trên dữ liệu này, phải đọc kèm
  mốc chép hết và số đoạn thừa bị chép. Bảng này được thêm **sau** khi có kết quả, nên không tham gia tiêu chí.
- Dữ liệu train và dev cùng dataset gốc, cùng cách dựng ngữ cảnh. Mức tăng ở nhóm từ chối có thể nhỏ hơn trên câu hỏi
  người dùng thật.

**Chạy lại** (các bước Colab: `src/training/README.md`, phần M6c)

```
python scripts/m6c_build_data.py --retrieve && python scripts/m6c_build_data.py     # --check: so fingerprint
python scripts/m6c_make_bundle.py                                                   # → Colab: m6c_rag_sft.ipynb
python scripts/m5_create_ollama_model.py --gguf outputs/m6c/gguf/qwen2.5-3b-ragsft-Q4_K_M.gguf
python scripts/m6_generate.py --eval dev --runs w-base w-base-given w-rag w-rag-given w-ft w-ft-given   # ~75 phút
python scripts/m6c_report.py                                                        # → docs/results/m6c_dev_*
pytest tests/training tests/eval
```

### 11.4 SFT LoRA, dữ liệu bản 2 (M6c, 2026-12-28)

**Kết quả: bản 2 (R2) cũng không đạt tiêu chí. Dừng hướng SFT, M6d giữ model gốc** (thoả thuận trước khi train). R2 hết lỗi
chép tài liệu và từ chối đúng nhiều hơn, nhưng từ chối nhầm khoảng 1/10 câu trả lời được. Bảng đầy đủ:
`docs/results/m6c_v2_dev_results.md`, `m6c_v2_dev_{scores,runs,comparisons}.csv`.

**Dữ liệu** (`src/training/rag_sft/v2.py`; fingerprint `m6c_v2_data_fingerprint.json`)

Sửa hai nguyên nhân nêu ở 11.3: đáp án tích hợp chép tài liệu, và mọi mẫu từ chối đều là câu viQuAD.

| Loại | Bản 1 | Bản 2 đã duyệt | Bản 2 thực tế |
|---|---:|---:|---:|
| expert (tích hợp) | 380 | 380 | **166** |
| BKAI | 530 | 530 | 530 |
| Legal | 420 | 420 | 420 |
| viQuAD trả lời được | 550 | 450 | 450 |
| thiếu tài liệu: viQuAD / BKAI / Legal | 555 / 0 / 0 | 100 / 140 / 90 | 100 / 140 / 90 |
| đối kháng (viQuAD) | 165 | 165 | 165 |
| Tổng train | 2.600 | 2.275 | 2.061 |
| Tỉ lệ từ chối (riêng viQuAD) | 28% (57%) | 22% (37%) | 24% (37%) |

- **Đáp án tích hợp do model gốc tự sinh** (`self_answers.py`): L trả lời mỗi câu train 4 lần (temperature 0,8, seed 42–45),
  giữ câu tốt nhất nêu ≥ 60% ý chính, chép < 60% ngữ cảnh, câu nào cũng gắn được `[k]` và không dùng đoạn lạ. Mỗi mẫu có thêm
  đoạn không liên quan. Không thêm dataset hay model.
- Chỉ **182/684 câu** qua được bộ lọc (166 train, 16 holdout). Trong 2.736 lượt sinh, 1.151 lượt thiếu ý, 421 lượt đặt `[k]` lẫn
  trong câu văn, 322 lượt có câu không tài liệu nào chứa, 289 lượt từ chối. Người dùng đồng ý train với 166 mẫu thay vì hạ
  ngưỡng. Đáp án được chọn chép trung vị 45% ngữ cảnh (bản 1: 84%) nhưng chỉ nêu trung vị 67% ý chính.
- viQuAD chỉ giữ câu nguồn trùng ≥ 45% âm tiết của câu hỏi (dự định 50%, thiếu 27 câu nên hạ).
- Hai lỗi bộ lọc sửa trước khi train: lẫn từ Indonesia ("atau") hoặc dính chữ; mức chép và đủ ý đo trước khi gắn lại `[k]`.

**Huấn luyện** (`m6c_v2_train_config.json`, `m6c_v2_loss.csv`, `m6c_v2_gguf_finetuned.json`): cùng notebook và hyperparameter,
258 step, 1,46 giờ, một phiên. Eval loss 0,390 → **0,181** (step cuối). Holdout khác bản 1 nên không so trực tiếp với 0,152.
Eval loss giảm đều ở cả hai bản mà tiêu chí vẫn trượt: loss không báo trước lỗi từ chối nhầm.

**Tiêu chí**, duyệt trước khi train (`decide_v2` trong `src/eval/m6c.py`). Điểm tích hợp được tách riêng, câu chép ≥ 80% ngữ
cảnh tính 0. Trung bình given và retrieved, so với L. Cột R tính lại theo thang này để so, không phải tiêu chí của bản 1.

| Tiêu chí | Cần | R2 | | R |
|---|---:|---:|---|---:|
| Chống nhiễu + từ chối | ≥ +3 | +15,0 [+3,8; +26,4] | đạt | +9,4 |
| Chống nhiễu | ≥ −3 | −2,9 | đạt (sát ngưỡng) | −7,4 |
| Từ chối nhầm ở chống nhiễu | ≤ 5% | 10,3% (7/68) | **không đạt** | 7,4% |
| Từ chối nhầm ở tích hợp | ≤ 5% | 9,1% (6/66) | **không đạt** | 0% |
| Tích hợp | ≥ −3 | −3,1 | **không đạt** (sát ngưỡng) | −34,5 |

**Theo nhóm** (given / retrieved, 184 câu trả lời của R2, 0 error; cùng Ollama 0.40.26 với các lượt L và R)

| Model | Chống nhiễu | Từ chối | Tích hợp | Có trích dẫn (%) | Chép ngữ cảnh, tích hợp (%) |
|---|---:|---:|---:|---:|---:|
| L: gốc | 79,4 / 73,5 | 60,6 / 23,5 | 51,4 / 44,1 | 41 / 55 | 30 / 30 |
| R: bản 1 | 73,5 / 64,7 | 84,8 / 70,6 | 95,5 / 64,6 | 100 / 100 | 100 / 98 |
| R2: bản 2 | 73,5 / 73,5 | 87,9 / 82,4 | 51,4 / 38,0 | 100 / 100 | 42 / 32 |

**Đọc kết quả**

- **Được:** từ chối đúng tăng ở 19 lượt, không lượt nào kém hơn L; đối kháng retrieved 23,5 → 82,4. Mọi câu trả lời có `[k]`,
  97–100% trích đúng đoạn gold ở chống nhiễu. Hết chép: đoạn thừa bị chép 1/62 (R: 39/62, L: 1/62).
- **Mất:** 13 lượt từ chối nhầm, trên 8 câu. Ngữ cảnh có đoạn gold ở cả 7 lượt viQuAD, có 60–100% ý chính ở 6 lượt expert. 5/8 câu sai ở cả hai chế độ,
  nên đây là lỗi theo câu hỏi, không phải ngẫu nhiên.
  - Chống nhiễu: 7 lượt trên 5 câu, **đều là viQuAD**, 4 câu trong đó R cũng từ chối nhầm. Tỉ lệ từ chối trong viQuAD giảm từ
    57% xuống 37% mà lỗi không giảm (5 → 7 lượt), nên giả thuyết ở 11.3 (lỗi do tỉ lệ này) **không được ủng hộ**.
  - Tích hợp: 6 lượt trên 3 câu (00362, 01131, 01672), đều hỏi ý kiến hoặc dự đoán ("có nên…", "nặng hơn hay tốt hơn"), tài
    liệu không kết luận thẳng. R không từ chối câu nào. Hai thay đổi có thể liên quan là ít mẫu tích hợp hơn và mẫu từ chối
    trải ra nhiều nguồn; chưa tách được bằng thí nghiệm.
- **Điểm tích hợp không tăng.** Bỏ 3 câu bị từ chối, R2 so với L là 56,6 / 52,2 (given) và 41,8 / 45,0 (retrieved), tức ngang
  nhau. Đáp án mục tiêu do chính L sinh nên khó dạy model hơn L. Vài câu còn ngắn đi, chỉ nêu một ý (01077, 00724).
- Đánh đổi giống các prompt V2–V4 của M6b: từ chối đúng nhiều hơn thì từ chối nhầm nhiều hơn. Trên model 3B này, cả prompt
  lẫn SFT đều chưa tách được "thiếu thông tin" với "có thông tin nhưng khó thấy".

**Lựa chọn cho M6d**: `configs/m6b.yaml` với model gốc `qwen2.5:3b-instruct-q4_K_M`. Không train bản thứ ba, không nới tiêu chí
sau khi có kết quả. Hai tiêu chí chỉ trượt/đạt sát ngưỡng, nhưng từ chối nhầm vượt khoảng gấp đôi mức cho phép ở cả hai nhóm.

**Hạn chế**

- Dev đã được dùng để phân tích lỗi bản 1 rồi đánh giá bản 2, nên kết quả R2 trên dev có thể hơi lạc quan.
- Bản 2 đổi nhiều thứ cùng lúc (đáp án expert, số mẫu, nguồn mẫu từ chối), không biết riêng tác dụng của từng thay đổi.
- Nhóm nhỏ: 5% của 34 câu chưa tới 2 câu. Một lượt chạy, một seed huấn luyện.
- Đáp án mục tiêu của expert do Qwen sinh và đã commit; xem lại Qwen Research License trước khi công khai repo.

**Chạy lại** (các bước Colab: `src/training/README.md`, phần M6c, mục E)

```
python scripts/m6c_self_answers.py            # ~3,3 giờ GPU; bỏ qua được vì đáp án đã commit
python scripts/m6c_build_data.py --version 2  # --check: so fingerprint
python scripts/m6c_make_bundle.py --version 2
python scripts/m5_create_ollama_model.py --gguf outputs/m6c/gguf/qwen2.5-3b-ragsft2-Q4_K_M.gguf
python scripts/m6_generate.py --eval dev --runs w-rag2 w-rag2-given   # ~24 phút
python scripts/m6c_report.py --version 2
```

### 11.5 So sánh cuối trên test và các hướng đã thử (M6d, 2026-12-29)

**Kết quả: v2, cấu hình chọn trên dev, chính là `rag1` của M6. Trên test nó ngang hệ thống đầy đủ (+0,5 điểm ở cả hai chế
độ, CI chứa 0) với 1 lời gọi LLM thay vì 2,2–3,4. Không hướng cải thiện nào của M6b–M6c đạt tiêu chí.** M6d không chạy thêm
câu nào trên test và không chấm thêm; mọi số lấy từ kết quả đã lưu. Bảng đầy đủ: `docs/results/m6d_summary.md`,
`m6d_{test_v1_v2,dev_directions,dev_vs_test}.csv`.

**v2 = `rag1`**

- `rag1`: mã hash config trùng `configs/m6b.yaml` (`39c6bd6f020f`).
- `rag1-given`: mã khác (`89339b6e0d15`) vì `use_planner` để `true`. Chế độ given không gọi Planner: cả 200 lượt chỉ có bước
  `context` và `writer`.
- Manifest của M6 chưa có trường `agents.writer.template` (thêm ở M6b); giá trị mặc định là đúng prompt cũ. Prompt Writer và
  retriever không đổi từ commit đã chạy test (`d322a73`). Hai lượt giống hệt nhau (84/84 và 100/100 câu).

**v1 và v2 trên test** (v1 = `full`, `full-given`; chênh lệch v2 − v1, điểm chatbot của M6)

| | Retrieved | Given |
|---|---:|---:|
| Tất cả | +0,5 [−1,3; +2,7] | +0,5 [−4,5; +5,3] |
| Chống nhiễu | +1,5 [0,0; +4,4] | +8,8 [0,0; +20,6] |
| Từ chối | +2,9 [0,0; +8,8] | −9,1 [−21,2; 0,0] |
| Tích hợp | −1,8 [−4,8; +0,5] | +1,5 [0,0; +3,0] |
| Tất cả, bỏ 11 câu gắn cờ | +0,6 [−1,6; +3,1] | +1,7 [−3,2; +6,9] |
| Lời gọi LLM mỗi câu | 3,36 → 1,00 | 2,18 → 1,00 |
| Token vào mỗi câu | 3.549 → 1.119 | 2.557 → 1.108 |
| Giây mỗi câu (lượt 2) | 19,6 → 4,5 | 13,6 → 4,1 |

- Kết luận đúng là "ngang nhau, rẻ hơn 3–4 lần", không phải "v2 tốt hơn".
- Với ngữ cảnh cho sẵn, v2 mất 3 câu đối kháng mà Critic–Editor chặn được, và được lại ở chống nhiễu. Trong +8,8 đó, 5,9 có
  sẵn từ bản nháp Writer (runtime, 10.8).
- Một số cấu hình có điểm test cao hơn v2 cùng chế độ (`rounds3-given` 62,2; `base` 51,6). Chúng không được chọn trên dev nên
  chỉ ghi nhận, không đổi quyết định.

**Các hướng đã thử trên dev** (chỉ số tự động; V1–V7 so với D, F/R/R2 so với L, không so chéo hai mốc)

| Hướng | Δ tất cả | Δ chống nhiễu | Từ chối đúng thêm | Từ chối nhầm thêm | Tiêu chí |
|---|---:|---:|---:|---:|---|
| V1: trả lời đủ ý | −6,2 | −5,9 | 3 | 17 | không đạt |
| V2: kiểm đúng đối tượng | +0,7 | −4,4 | 9 | 8 | không đạt |
| V3: V1 + V2 | −3,8 | −11,8 | 13 | 25 | không đạt |
| V4: V3 + 2 ví dụ | −3,8 | −10,3 | 13 | 35 | không đạt |
| V5: `top_k` 8 (retrieved) | −2,0 | +2,9 | −1 | 1 | không đạt |
| V6: + Planner (retrieved) | −0,0 | +2,9 | 1 | 1 | không đạt |
| V7: + Critic–Editor | +1,8 | −4,4 | 8 | 4 | không đạt |
| F: SFT vi-alpaca | −14,1 | −7,4 | −16 | 1 | tham khảo |
| R: SFT dạng RAG, bản 1 | +17,3 (thổi phồng do chép) | −7,4 | 16 | 5 | không đạt |
| R2: SFT dạng RAG, bản 2 | +8,3 | −2,9 | 19 | 13 | không đạt |

"Thêm" là số câu trả lời so với mốc, gộp hai chế độ: cả hai mốc từ chối đúng 24/50 và nhầm 0/134 (V5, V6: 4/17 và 0/67).

**Phân tích 1: từ chối đúng và từ chối nhầm đi cùng nhau**

- Mọi cách làm model từ chối đúng nhiều hơn hẳn đều kéo theo từ chối nhầm: prompt (V2–V4), Critic–Editor (V7) và SFT (R, R2).
  Cổng `answerability_check` cũng vậy, đo trên bộ khác: ở test, từ chối đúng 22 → 28/33 nhưng từ chối nhầm 5 → 35/67 (10.6);
  ở 60 câu val của M4, từ chối đúng 9 → 14/20 nhưng số câu trả lời được mà hệ thống có trả lời giảm 36 → 25/37 (8.12).
- Mức đánh đổi khác nhau. SFT bản 1 tốt nhất (thêm 16 câu đúng, 5 câu nhầm), prompt có ví dụ kém nhất (13 và 35). Vậy SFT có dời
  được đường đánh đổi, nhưng chưa đủ để đạt mức từ chối nhầm ≤ 5% đã đặt.
- **viQuAD-02097** (từ chối nhầm): hỏi thành công lớn nhất của Viện Đại học Chicago trong Vật lý. Tài liệu [2] ghi rõ "trong lĩnh
  vực vật lý… đã tạo ra phản ứng hạt nhân nhân tạo và tự duy trì đầu tiên của thế giới". Mốc trả lời đúng. Ở given, V2, V3,
  V4 và R2 từ chối. Critic của `full-given` cũng gạt câu trả lời đúng: Writer trích nhầm [1], Critic đối chiếu với [1] rồi kết
  luận "không có trong tài liệu".
- **viQuAD-01474** (không từ chối khi cần): hỏi cuộc phản kháng của người dân **Tây Ban Nha** năm 1868. Tài liệu nói về cuộc nổi
  dậy "Grito de Lares" ở **Puerto Rico**. V0–V4 đều trả lời "Grito de Lares" ở cả hai chế độ. R và R2 từ chối ở given nhưng
  vẫn trả lời ở retrieved.
- Hai ví dụ gợi ý rằng các cách trên chủ yếu làm model dè dặt hơn, chứ chưa dạy được nó kiểm đối tượng của câu hỏi có khớp tài
  liệu không: nó từ chối cả câu có đáp án mà vẫn bỏ sót câu bẫy.

**Phân tích 2: vì sao nhiều agent không hơn RAG một bước với model 3B**

- **Critic bỏ sót phần lớn lỗi của Writer.** Trên dev với `full`, Critic chấp nhận 9/10 câu đối kháng trả lời sai, 8/10 câu chống
  nhiễu chưa đạt và 28/32 câu tích hợp chưa đủ ý. Test cho cùng kết quả (10.7). Với viQuAD-01474, Critic không nêu lỗi nào.
  Cách giải thích hợp lý nhất là nó dùng cùng model với Writer nên bị cùng một đoạn gần giống đánh lừa.
- **Khi báo lỗi, Critic có lúc báo sai.** Với **expert-01077** ("Tại sao nấm phát triển?", retrieved), Critic lần lượt báo hai câu
  "không có trong tài liệu", dù cả hai được chép nguyên văn từ tài liệu. Editor xoá một câu, điểm giảm từ 0,75 xuống 0,25,
  sau 6 lời gọi LLM và 77 giây.
- **Lợi ích chỉ nằm ở nhóm từ chối.** Gộp `full` và `full-given` trên dev, so bản cuối với bản nháp: từ chối 6 câu tốt hơn, 0 kém
  hơn; chống nhiễu 0 và 4; tích hợp 1 và 5. Hai phần bù trừ nhau nên điểm tổng gần như không đổi.
- **Planner ít tạo khác biệt**: trên test, truy vấn con chỉ làm ngữ cảnh khác đi ở 25/84 câu, và chỉ với câu hỏi gốc, retriever đã
  tìm đủ đoạn gold cho mọi câu chống nhiễu (10.6, 10.7).

**Phân tích 3: phần nào đáng giữ cho demo M7**

| Thành phần | Số liệu | Đề xuất |
|---|---|---|
| Retriever + Writer + trích dẫn `[k]` | có tài liệu hơn closed-book +39,5 (test), +41,2 (dev) | giữ, đường chính (4,5 s/câu) |
| Critic–Editor | chỉ giúp nhóm từ chối; `full` chậm 4,4 lần | chế độ tuỳ chọn, để trình diễn từng bước và cho thấy cả lúc nó sai |
| Planner | +0,7 (test), −0,0 (dev, V6) | không bật ở đường chính; hiện trong chế độ đầy đủ |
| Cổng `answerability_check` | −9,4 (test) | tắt |
| Model SFT (R, R2) | trượt tiêu chí | không dùng; kể trong báo cáo |

**Quyết định cho M7** (người dùng, 2026-12-29): giữ nguyên `configs/default.yaml` (hệ thống đầy đủ, để các lệnh của M4–M6 vẫn ra
đúng cấu hình cũ) và cho demo chọn chế độ: mặc định là chế độ nhanh (`configs/m6b.yaml`, RAG một bước), thêm chế độ đầy đủ
(`configs/default.yaml`) để trình diễn từng agent.

**Dev báo hướng của test tốt đến đâu**

- 4 cặp cấu hình × 4 phạm vi = 16 ô: 7 cùng chiều, 8 ngược chiều, 1 ô bằng 0. Cả 3 ô có CI không chứa 0 ở **cả hai** bộ đều cùng
  chiều; tính ô có CI không chứa 0 ở ít nhất một bộ thì 5/7 cùng chiều.
- v2 so với v1 ở retrieved ngược chiều cả 4 phạm vi. Chấm test bằng chính chỉ số tự động, điểm tổng vẫn ngược chiều (+2,3 so với
  −2,4), nên khác biệt nhiều khả năng do bộ câu, không chỉ do thang chấm.
- Vậy dev đủ để thấy tác động lớn (fine-tune vi-alpaca mất khả năng từ chối, có tài liệu so với không), **không đủ để xếp hạng các
  phương án chênh nhau vài điểm**. Lựa chọn v2 vì thế dựa vào quy tắc "không hơn rõ thì giữ bản đơn giản", không dựa vào điểm
  cao hơn: trên dev, `rag1` còn thấp hơn `full` 2,4 điểm ở retrieved.

**Hạn chế**

- **Test không phải dữ liệu chưa từng dùng.** M6 đã dùng test để tìm ra các điểm yếu, từ đó mới có M6a–M6c, và ngưỡng của chỉ số tự
  động cũng chọn theo điểm M6. Việc chọn cấu hình chỉ dùng dev, nhưng v2 trùng một cấu hình đã biết điểm test từ trước.
- R và R2 không được chạy trên test, nên kết luận về SFT dạng RAG chỉ có trên dev, bằng chỉ số tự động.
- **Mức từ chối nhầm ≤ 5% đặt theo dev, nơi model gốc không từ chối nhầm câu nào.** Trên test, v2 từ chối nhầm 5/33 câu tích hợp
  (retrieved), 3/33 câu tích hợp và 2/34 câu chống nhiễu (given): trung bình 12,1% ở tích hợp, vượt mức đó. Tiêu chí được chốt
  trước nên không sửa lại. Lần sau nên đặt mức này tương đối so với mốc trên cùng bộ câu.
- Mỗi nhóm 17–34 câu, CI của điểm tổng rộng ±2 đến ±5 điểm trên test. "Ngang nhau" nghĩa là chưa thấy khác biệt, không phải đã
  chứng minh bằng nhau.
- Cột "chống nhiễu + từ chối" của bảng B và cặp L − D của bảng C được thêm sau khi có kết quả.

**Dựng lại**

```
python scripts/m6d_report.py     # vài giây, không cần GPU; cần outputs/runs/m6-rag1* để đối chiếu config
pytest tests/eval/test_m6d.py
```

### 11.6 Tổng kết mục 11 (dùng cho báo cáo)

Sau lần đánh giá đầu tiên (M6), hệ thống có ba điểm yếu: hay trả lời các câu hỏi bẫy mà tài liệu không có đáp án, bỏ sót ý khi
phải tổng hợp nhiều tài liệu, và vòng Critic–Editor không làm kết quả tốt hơn so với RAG một bước. Chúng tôi thử cải thiện theo
hai hướng, chọn phương án trên một bộ phát triển 100 câu tách khỏi bộ kiểm tra, với tiêu chí đặt trước khi chạy.

Hướng thứ nhất thay đổi prompt và cấu hình (7 phương án). Hướng thứ hai fine-tune LoRA trên dữ liệu dạng RAG có trích dẫn và câu từ
chối (2 phiên bản dữ liệu). **Không phương án nào trong 9 phương án đạt tiêu chí.** Các prompt chặt hơn và cả hai model
fine-tune đều từ chối đúng nhiều hơn, nhưng cũng từ chối nhầm những câu có đáp án trong tài liệu. Fine-tune cho mức đánh đổi tốt
hơn prompt, và giúp mọi câu trả lời có trích dẫn, song vẫn vượt mức từ chối nhầm cho phép. Phiên bản đầu còn đạt điểm tổng hợp
cao nhờ chép nguyên văn tài liệu, cho thấy chỉ số dựa trên trùng từ cần được đọc kèm một mốc "chép hết".

Cấu hình được giữ lại là cấu hình đơn giản nhất: truy xuất bằng câu hỏi gốc rồi sinh câu trả lời một lần, với model và prompt gốc.
Trên bộ kiểm tra, cấu hình này ngang hệ thống năm agent (chênh +0,5 điểm trên thang 100, khoảng tin cậy 95% là [−1,3; +2,7] với
retriever thật và [−4,5; +5,3] với ngữ cảnh cho sẵn), trong khi nhanh hơn 3,3–4,4 lần. Kết quả này lấy từ lần chạy của M6, vì cấu
hình được chọn trùng với một cấu hình đã đánh giá khi đó. Bộ kiểm tra đã được dùng để phát hiện các điểm yếu nói trên, nên không
thể coi là hoàn toàn độc lập.

Kết quả âm này có một cách giải thích nhất quán với số liệu: khi mọi agent dùng chung một model 3B, agent kiểm tra mắc cùng loại lỗi
với agent viết. Trên bộ phát triển, Critic chấp nhận 9/10 câu trả lời sai cho câu hỏi bẫy, và có lúc gạt bỏ câu trả lời đúng. Kiến
trúc nhiều agent chỉ có lợi khi bước kiểm tra đáng tin hơn bước sinh. Hướng tiếp theo hợp lý là dùng một model mạnh hơn riêng cho
bước kiểm tra, hoặc một bộ phân loại nhỏ cho câu hỏi "tài liệu có trả lời được không"; đồ án chưa kiểm chứng các hướng này.

## 12. Demo (M7)

Trang web chạy trên máy cá nhân, mở bằng `python scripts/run_demo.py`. Người dùng chọn một trong hai chế độ và thấy từng bước của
pipeline khi bước đó xong. Code ở `src/app/`, không sửa M0–M6. Phạm vi (người dùng chốt 2026-12-29): chạy và kiểm tra trên laptop này,
đưa code lên GitHub để lưu trữ và dùng cho báo cáo.

### 12.1 Hai chế độ

| Chế độ | Config | Các bước |
|---|---|---|
| Nhanh (mặc định) | `configs/m6b.yaml` | Retriever → Writer |
| Đầy đủ | `configs/default.yaml` | Planner → Retriever → Writer → Critic ⇄ Editor |

- Chế độ nhanh là mặc định vì trên test nó ngang chế độ đầy đủ và nhanh hơn 3,3–4,4 lần (mục 11.5). Chế độ đầy đủ để trình diễn từng
  agent, gồm cả lúc nó sai.
- Hai chế độ dùng chung một LLM và một Retriever. `load_mode_configs()` báo lỗi nếu hai config khác nhau ngoài mục `pipeline`.
- Mỗi câu hỏi có một `Pipeline` và một file log riêng (`outputs/logs/m7-*.jsonl`), nội dung như log của `run_pipeline.py`. Tạo
  `Pipeline` không nạp gì thêm nên gần như không tốn thời gian.
- Mỗi lúc chỉ chạy một câu: GPU 4 GB chỉ giữ một model.

### 12.2 Thư viện giao diện

| | Trang HTML + thư viện chuẩn | Gradio 6.34 | **Streamlit 1.65** |
|---|---|---|---|
| Hiện từng bước | có, server đẩy sự kiện | có, bằng generator | có, đọc lại trạng thái định kỳ |
| Gói cài thêm (tải về) | 0 | 18 (~40 MB) | 19 (~33 MB) |
| Đổi phiên bản torch, pydantic, datasets, huggingface_hub | không | không | không |
| Code giao diện phải tự viết | nhiều nhất | ít | ít |

Claude Code đề xuất trang HTML vì không thêm dependency. **Người dùng chọn Streamlit.** Kiểm bằng `pip install --dry-run` trước khi cài;
sau khi cài, không gói cũ nào đổi phiên bản và `pip check` không báo lỗi. Streamlit nằm ở nhóm `demo` trong `pyproject.toml`.

### 12.3 Hiện từng bước mà không sửa pipeline

`Pipeline.run()` chạy một mạch và không có callback. Demo dùng hai chỗ mà pipeline đã nhận từ ngoài (`src/app/events.py`):

- `EventLogger`, lớp con của `AgentLogger`: `step()` cho biết lúc agent bắt đầu, `log()` cho biết kết quả hoặc lỗi. Lớp này tự đếm
  vòng Critic–Editor và lần thử; test so vòng với `PipelineResult.steps`.
- `TracingRetriever` bọc retriever: báo lúc bắt đầu tìm và giữ text các đoạn, vì log `retriever` chỉ có id và điểm.

Pipeline chạy ở luồng riêng. Trang đọc lại trạng thái mỗi 0,5 s bằng `st.fragment`, nên bấm nút hoặc tải lại trang không làm hỏng câu
đang chạy; id lượt chạy nằm trên URL. Khi chạy xong, các đoạn tài liệu lấy từ `PipelineResult.passages`, đúng text mà agent đã đọc.

### 12.4 Nội dung hiển thị

- `[k]` là link tới đoạn thứ k của `PipelineResult.passages`. Đoạn được trích mở sẵn, các đoạn khác thu gọn.
- Bản sửa của Editor được so theo từng từ. Khi hai bản khác nhau quá nửa thì hiện trọn bản cũ rồi bản mới.
- Bốn loại kết quả hiện khác nhau: trả lời, từ chối, có bước bị lỗi (`degraded`), không chạy được (`error`). Khi `accepted`, trang ghi
  "Critic không thấy lỗi. Điều này không có nghĩa là câu trả lời đúng."
- Câu trả lời lẫn câu từ chối, hoặc không có trích dẫn, có thêm cảnh báo.
- Mọi text từ người dùng, tài liệu và model đều được escape và hiện như văn bản thường, không diễn giải Markdown.
- Server chỉ nghe ở `127.0.0.1`, tắt gửi thống kê của Streamlit, không hiện traceback trên trang.

### 12.5 Kiểm điều kiện chạy (`src/app/preflight.py`)

Khi mở trang, và sau một lượt lỗi, demo kiểm embedding model, index, Ollama, rồi model ngôn ngữ. Thiếu gì thì hiện lệnh cần chạy, theo
đúng thứ tự nên làm. Demo không tự tải và không tự dựng index. Thiếu index mà máy không có CUDA thì báo không hỗ trợ, vì dựng bằng CPU
ước tính ~3,9 giờ (6.8).

Embedding model GreenNode có license MIT nhưng **phải được tác giả duyệt quyền tải** (`gated: manual`, tải ẩn danh trả về 401, kiểm
2026-12-29). Người dùng quyết định giữ model và thêm bước xin quyền vào README. Đổi sang `bge-m3` thì không cần xin quyền, nhưng mọi số
đo từ M2 trở đi không còn áp dụng.

### 12.6 Chạy thật (2026-12-29, RTX 3050 4 GB)

Năm câu ví dụ lấy từ val (bộ dev), chạy qua trình duyệt với retriever thật:

| Câu | Nhanh | Đầy đủ |
|---|---|---|
| viQuAD-00904, thu nhập Hàn Quốc 1961 | 4,5 s; đúng | 10,1 s; đúng |
| viQuAD-02039, đồ ăn quá ngọt | 4,8 s; trả lời sai | 18,2–25,9 s; từ chối đúng nhờ Critic |
| viQuAD-01163, sông Đồng Nai và Cửu Long | 6,0 s; từ chối đúng | 15,7 s; từ chối đúng, 2 truy vấn con |
| viQuAD-01474, Tây Ban Nha năm 1868 | 4,6 s; trả lời sai | 13,0–19,1 s; trả lời sai, Critic không thấy lỗi |
| expert-01077, nấm phát triển | 6,6 s | 38,9 s; Critic báo sai, Editor xoá một ý đúng |

- **viQuAD-01390 ("Độ mặn trung bình của nước biển là bao nhiêu?") bị loại khỏi danh sách ví dụ vì không ổn định**, dù temperature 0
  và seed cố định. Một lượt model chỉ nêu khoảng 3,1–3,8% như tài liệu; ba lượt khác nó thêm "trung bình khoảng 3,45%", con số không có
  trong tài liệu. Ở chế độ đầy đủ, Critic bắt được lỗi này nhưng Editor vẫn giữ. Đây là hiện tượng ở mục 10.8. Câu thay thế 00904 cho
  cùng một câu trả lời ở cả 5 lượt đã lưu trên dev và ở mọi lượt chạy demo.
- Vì vậy khi trình diễn, câu trả lời có thể khác ghi chú hiện khi rê chuột lên nút ví dụ. Nên nói trước điều này.
- Ảnh trong `docs/images/`: `fast-correct.png` (nhanh, đúng), `full-critic-blocks.png` (Critic chặn đúng), `full-critic-misses.png` (sai mà
  Critic chấp nhận), `full-running.png` (đang chạy dở). Nội dung đoạn tài liệu hiện trong ảnh chỉ lấy từ viQuAD.
- **Mỗi lời gọi LLM mất thêm ~2 s vì `llm.base_url` dùng `localhost`.** Trên máy này, Python thử IPv6 trước, còn Ollama chỉ nghe ở
  `127.0.0.1`: gọi `/api/tags` qua `localhost` mất 2,06–2,10 s, qua `127.0.0.1` mất 0,03–0,04 s. Phần này có trong mọi latency đo trên máy
  từ M3 tới M6 nếu lúc đó Ollama cũng chỉ nghe IPv4. Nó không ảnh hưởng câu trả lời, điểm, số lời gọi hay số token. Config thuộc M0 nên
  M7 không đổi.

### 12.7 License của repo

- `LICENSE` (MIT) chỉ áp dụng cho code. README ghi riêng license của model, dataset và nội dung sinh ra.
- Qwen Research License (bản ngày 19/9/2024, đọc trên trang model) chỉ cho dùng phi thương mại, định nghĩa là "for research or
  evaluation purposes only". Ai công khai một model AI được train từ Qwen hoặc output của nó thì phải ghi "Built with Qwen" hoặc
  "Improved using Qwen". Repo không phân phối model nào.
- License đó không nói gì về việc công bố văn bản do model sinh. Người dùng quyết định **giữ**
  `docs/results/m6c_v2_expert_answers.jsonl` và ghi trong README rằng file do Qwen sinh. Đây là cách đọc license của dự án, không phải tư vấn
  pháp lý. Mục này trả lời điểm còn để ngỏ ở 11.4.

### 12.8 Hạn chế và việc để lại cho M8

- README có hai bản: `README.md` (tiếng Anh) và `README.vi.md` (tiếng Việt). Đổi số liệu hay bước cài đặt thì sửa cả hai.
- Các bước cài đặt trong README đã đối chiếu với script, nhưng **chưa được thử lại từ một bản clone sạch** (người dùng quyết định).
  Mới chạy trên một máy.
- Lời gọi LLM đang chạy không ngắt được; đóng trang thì câu đó vẫn chạy nốt. Demo giữ 20 lượt gần nhất trong bộ nhớ, tắt server là mất
  (log vẫn còn).
- Demo không phát hiện được batch eval đang dùng GPU; người dùng phải tự tránh chạy cùng lúc.
- Lúc đang chạy, một đoạn tài liệu bị cắt theo ngân sách token hiện bản đầy đủ; chạy xong mới hiện đúng bản đã cắt.
- M8: dùng ảnh ở `docs/images/` và bảng 12.6; khi viết về latency thì nêu phần ~2 s mỗi lời gọi ở trên.

### 12.9 Chạy lại

```
pip install -e ".[retriever,demo]"
python scripts/run_demo.py            # http://127.0.0.1:8501
pytest tests/app                      # LLM và retriever giả, không cần GPU hay Ollama
```
