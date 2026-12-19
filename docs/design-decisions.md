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
- Phần test của Vietnamese_RAG có 854 câu, trong đó 61 câu không trả lời được, đủ để M6
  chọn 100 câu theo 3 nhóm.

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
