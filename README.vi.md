# Trợ lý nghiên cứu tiếng Việt: RAG nhiều agent trên laptop 4 GB VRAM

[English](README.md) · **Tiếng Việt**

Hệ thống hỏi đáp trên kho tài liệu tiếng Việt, chạy hoàn toàn trên máy cá nhân với một model 3B đã nén (Qwen2.5-3B-Instruct,
Q4_K_M). Câu trả lời trích dẫn từng đoạn tài liệu, và hệ thống có thể từ chối khi tài liệu không đủ thông tin. Đồ án tốt nghiệp, làm trọn
từ dữ liệu, tìm kiếm, agent, fine-tune, đánh giá tới demo.

**Công nghệ:** Python · PyTorch · Hugging Face (Transformers, Datasets, Sentence-Transformers) · LoRA · llama.cpp/GGUF · Ollama ·
Pydantic · Streamlit · pytest

![Demo chế độ đầy đủ: Critic nêu lỗi trong bản nháp, hệ thống chuyển sang từ chối](docs/images/full-critic-blocks.png)

*Lượt chạy thật. Tài liệu không có câu trả lời: Writer vẫn trả lời, Critic nêu lỗi, Editor chuyển sang từ chối.*

## Điểm chính

- **Tìm kiếm:** 23.341 đoạn tài liệu, so 3 embedding model, 4 kích thước đoạn và 3 cách tìm (dense, BM25, hybrid) trước khi chọn. Trên
  tập kiểm tra, đoạn đúng nằm trong 5 kết quả đầu ở 90,8% câu viQuAD và 98,2% câu BKAI (văn bản luật thấp hơn nhiều, xem Hạn chế).
- **Agent:** Planner và Critic trả JSON theo schema, có phương án dự phòng khi model trả sai. Pipeline có thử lại, giới hạn thời gian, giới
  hạn số vòng sửa, và ghi log đầu vào/đầu ra từng bước.
- **Fine-tune:** 3 lần LoRA trên Colab T4 miễn phí, gộp adapter, nén GGUF rồi đưa về chạy trên laptop.
- **Đánh giá:** 13 cấu hình, 1.755 câu trả lời, chấm ẩn danh, so sánh ghép cặp kèm khoảng tin cậy bootstrap. Bộ phát triển tách khỏi bộ
  kiểm tra, tiêu chí chọn đặt trước khi chạy.
- **Kỹ thuật:** mỗi module test riêng được, gần 700 test, seed cố định, dữ liệu và model ghim phiên bản.

## Kết quả: nhiều agent có hơn RAG một bước không?

**Với model 3B, không thấy hơn.** Hai cách đạt điểm ngang nhau, còn RAG một bước nhanh hơn 3,3–4,4 lần. Bộ kiểm tra gồm 100 câu, thang
0–100, chấm bằng Claude Opus 5.6, một model mạnh hơn bên ngoài.

| | Tìm tài liệu thật (84 câu): đầy đủ | một bước | Tài liệu cho sẵn (100 câu): đầy đủ | một bước |
|---|---:|---:|---:|---:|
| **Tất cả** | **45,1** | **45,6** | **60,2** | **60,7** |
| Chống nhiễu | 73,5 | 75,0 | 77,9 | 86,8 |
| Từ chối khi thiếu thông tin | 17,6 | 20,6 | 66,7 | 57,6 |
| Tích hợp nhiều tài liệu | 29,9 | 28,2 | 35,5 | 37,0 |
| Giây mỗi câu | 19,6 | 4,5 | 13,6 | 4,1 |

"Đầy đủ" là đủ năm agent; khi tài liệu cho sẵn thì không cần Planner và Retriever. "Một bước" chỉ có Writer trên cùng nguồn tài liệu.

- Chênh lệch tổng (một bước trừ đầy đủ) là +0,5 điểm ở cả hai cột, khoảng tin cậy 95% là [−1,3; +2,7] và [−4,5; +5,3]. Đọc là "chưa thấy khác biệt",
  không phải "đã chứng minh bằng nhau".
- Tìm tài liệu có ích rõ rệt: hơn cách để model tự trả lời 39,5 điểm [+28,1; +50,6], trên 67 câu.
- Đã thử 9 hướng cải thiện (7 prompt/cấu hình, 2 lần fine-tune LoRA) trên bộ phát triển riêng: **0/9 đạt tiêu chí đặt trước**. Bản đơn giản
  nhất được giữ làm mặc định.
- Bộ kiểm tra đã được dùng để tìm ra các điểm yếu dẫn tới những thử nghiệm đó, nên không hoàn toàn độc lập.

### Điều rút ra

Các số ở mục này đo trên bộ phát triển, bằng chỉ số tự động.

- **Agent kiểm tra phải đáng tin hơn agent viết.** Dùng chung một model 3B, Critic mắc cùng loại lỗi với Writer: nó
  chấp nhận 9/10 câu trả lời sai cho câu hỏi bẫy, và có lúc gạt cả câu đúng.
- **Dạy model từ chối thì dễ, dạy nó từ chối đúng lúc thì khó.** Lần fine-tune thứ hai trên dữ liệu RAG nâng điểm câu hỏi bẫy từ 23,5 lên
  82,4, nhưng từ chối nhầm khoảng 10% câu có đáp án, nên không được dùng.
- **Điểm tự động có thể đánh lừa.** Lần fine-tune đầu trên dữ liệu RAG tăng 17,3 điểm, phần lớn từ nhóm tích hợp, nơi model
  chép nguyên văn tài liệu. Một mốc "chép hết", không dùng LLM, cũng đạt tới 100 điểm ở nhóm này.

Nguồn: [m6_summary.md](docs/results/m6_summary.md) và [m6d_summary.md](docs/results/m6d_summary.md) (kết quả chính),
[m6c_dev_results.md](docs/results/m6c_dev_results.md) và [m6c_v2_dev_results.md](docs/results/m6c_v2_dev_results.md) (fine-tune),
[m2_retriever_test.csv](docs/results/m2_retriever_test.csv) (tìm kiếm).

## AI được dùng thế nào

Claude Code viết code, test và tài liệu trong repo này, kể cả README: khoảng 22.600 dòng Python trong hai tuần. Mọi commit trên `main` đều ghi
Claude là đồng tác giả. [CLAUDE.md](CLAUDE.md) (quy tắc của dự án) và [docs/session-prompts/](docs/session-prompts/) (đề bài từng phiên, từ
M6a) được giữ lại để người đọc thấy AI được chỉ đạo ra sao.

- **Claude làm:** đề xuất thiết kế và thí nghiệm, viết code, kiểm nhãn bộ đánh giá lượt đầu, viết nháp phần phân tích. Claude Opus 5.6 cũng
  chấm điểm các câu trả lời, trong những cuộc trò chuyện riêng và không biết câu nào của cấu hình nào.
- **Tôi quyết định:** thành phần nhóm câu cần từ chối, hai hướng cải thiện để thử, có train lần hai hay không, thư viện giao diện và hai chế
  độ của demo. Tôi duyệt tiêu chí chọn trước mỗi đợt thí nghiệm, xác nhận nhãn của bộ kiểm tra và bộ phát triển, chạy huấn luyện trên Colab,
  chạy các lượt chấm, và duyệt từng lần merge.
- **Chưa có người kiểm:** điểm chấm, và 245 câu hỏi bẫy mà Claude loại khỏi dữ liệu fine-tune.

## Kiến trúc

```mermaid
flowchart TB
    Q([Câu hỏi]) --> P[Planner<br/>tách truy vấn con]
    P --> R[Retriever<br/>tìm 5 đoạn]
    R --> W[Writer<br/>viết bản nháp]
    W --> C{Critic<br/>kiểm tra}
    C -- có lỗi, tối đa 2 vòng --> E[Editor<br/>sửa]
    E --> C
    C -- không thấy lỗi --> A([Câu trả lời + trích dẫn])
```

Demo có hai chế độ: **nhanh** (Retriever → Writer, mặc định) và **đầy đủ** (đủ năm agent, hiện từng bước khi nó xong).

| Quyết định | Lý do |
|---|---|
| Một model dùng chung, mỗi agent một prompt | GPU 4 GB chỉ chứa một model (~2 GB VRAM) |
| Mã hoá câu hỏi trên CPU | để GPU cho LLM; khoảng 0,16 giây mỗi câu |
| Tìm kiếm chính xác bằng NumPy, không dùng vector database | 23 nghìn đoạn chỉ cần ~91 MB, ít thành phần phải vận hành hơn |
| Tách bước sinh câu trả lời khỏi bước chấm điểm | chấm lại được mà không phải chạy lại model |
| Chế độ nhanh làm mặc định | điểm ngang nhau, ít tốn hơn 3–4 lần |

Lý do và số liệu đầy đủ của từng quyết định: [design-decisions.md](docs/design-decisions.md).

## Yêu cầu

- Windows, Python 3.10, [Ollama](https://ollama.com/download).
- GPU NVIDIA có CUDA. Đã chạy trên RTX 3050 Laptop 4 GB, RAM 16 GB; chưa thử trên máy khác.
- Khoảng 12 GB ổ đĩa, và một tài khoản Hugging Face.

## Cài đặt

1. **Xin quyền tải embedding model.** Mở trang
   [GreenNode-Embedding-Large-VN-Mixed-V1](https://huggingface.co/GreenNode/GreenNode-Embedding-Large-VN-Mixed-V1), đăng nhập và gửi
   yêu cầu. Tác giả duyệt tay, nên làm bước này trước; các bước 2–5 không cần chờ.

2. **Tải code và tạo môi trường Python.**

   ```
   git clone https://github.com/dothanhtruc/Multi-Agent-Research-Writing-Assistant.git
   cd Multi-Agent-Research-Writing-Assistant
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Cài PyTorch bản CUDA** (tải vài GB). Cài trước bước 4, nếu không `pip` sẽ lấy bản chỉ chạy CPU.

   ```
   pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
   ```

4. **Cài project và giao diện demo.**

   ```
   pip install -e ".[retriever,demo]"
   ```

5. **Tải và xử lý tài liệu** (Vietnamese_RAG).

   ```
   python scripts/prepare_data.py --only vietnamese_rag
   ```

6. **Đăng nhập Hugging Face**, sau khi yêu cầu ở bước 1 được duyệt.

   ```
   hf auth login
   ```

7. **Dựng index tài liệu**: khoảng 6 phút trên GPU, cộng thời gian tải embedding model (2,3 GB) ở lần đầu. Làm trước bước 8 để GPU
   còn đủ chỗ. Không hỗ trợ dựng bằng CPU.

   ```
   python scripts/build_index.py
   ```

8. **Tải model ngôn ngữ** (1,9 GB).

   ```
   ollama pull qwen2.5:3b-instruct-q4_K_M
   ```

## Chạy demo

```
python scripts/run_demo.py
```

Trình duyệt mở <http://127.0.0.1:8501>. Lần đầu mất khoảng nửa phút để nạp. Bấm một câu ví dụ hoặc tự nhập câu hỏi, chọn chế độ rồi
bấm **Hỏi**. Bấm `[k]` để mở đoạn tài liệu được trích. Dừng bằng Ctrl+C.

**Chế độ nhanh**, khoảng 5 giây: Retriever tìm tài liệu, Writer trả lời kèm trích dẫn.

![Chế độ nhanh trả lời đúng, đoạn tài liệu được trích mở ngay bên cạnh](docs/images/fast-correct.png)

*Hỏi thu nhập bình quân đầu người của Hàn Quốc năm 1961. Câu trả lời, ít hơn 80 USD, khớp với đoạn được trích mở ngay bên cạnh.*

**Chế độ đầy đủ**, lúc đang chạy: bước nào xong thì hiện ra, bước đang chạy được tô nổi.

![Chế độ đầy đủ đang chạy: Planner, Retriever, Writer đã xong, Critic đang chạy](docs/images/full-running.png)

*Planner, Retriever và Writer đã xong, Critic đang kiểm tra bản nháp. Đây cùng lượt chạy với ảnh ở đầu trang.*

Chạy bằng dòng lệnh: `python scripts/run_pipeline.py --config configs/m6b.yaml --question "..."` (bỏ `--config` để chạy đầy đủ).

<details>
<summary><b>Lỗi thường gặp</b></summary>

| Lỗi | Cách xử lý |
|---|---|
| Ollama chưa chạy | Mở ứng dụng Ollama, hoặc chạy `ollama serve` ở cửa sổ khác |
| Chưa tải model ngôn ngữ | `ollama pull qwen2.5:3b-instruct-q4_K_M` |
| Chưa có index | Làm bước 5 và 7 |
| Lỗi 401/403 khi tải embedding model | Yêu cầu ở bước 1 chưa được duyệt, hoặc chưa `hf auth login` |
| Hết VRAM khi dựng index | `ollama stop qwen2.5:3b-instruct-q4_K_M` rồi dựng lại |
| Báo không có CUDA | Cài lại torch theo bước 3; máy không có GPU NVIDIA thì không được hỗ trợ |

</details>

## Hạn chế

- Chỉ trả lời từ kho tài liệu có sẵn, và **có thể trả lời sai**. "Critic không thấy lỗi" không có nghĩa là câu trả lời đúng:

  ![Chế độ đầy đủ trả lời sai: tài liệu nói về Puerto Rico, câu hỏi về Tây Ban Nha](docs/images/full-critic-misses.png)

  *Hỏi về Tây Ban Nha, tài liệu nói về Puerto Rico. Writer trả lời nhầm và Critic không thấy lỗi.*
- Hay trả lời câu hỏi bẫy mà tài liệu không có đáp án, và bỏ sót ý khi phải tổng hợp nhiều tài liệu.
- Tìm kiếm trên bộ văn bản luật chưa đánh giá chắc được (10,9% câu có đoạn đúng trong 5 kết quả đầu), vì nhãn gốc của bộ này sai nhiều.
- Điểm do Claude chấm, cùng họ model với AI đã viết code, và chưa có người chấm đối chứng.
- Mỗi lúc chỉ chạy một câu. Các bước cài đặt trên chưa được thử lại từ một bản clone sạch.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `src/core`, `src/data`, `src/retriever` | cấu hình, gọi LLM, dữ liệu, tìm kiếm |
| `src/agents`, `src/pipeline` | bốn agent dùng LLM và phần điều phối |
| `src/training`, `src/eval` | fine-tune LoRA (Colab), đánh giá |
| `src/app` | giao diện demo (Streamlit) |
| `docs/` | [quyết định thiết kế](docs/design-decisions.md), bảng kết quả, ảnh |

Chạy test: `pip install -e ".[dev]"` rồi `pytest -m "not ollama"`.

## Nguồn và license

[MIT](LICENSE) **chỉ áp dụng cho code** trong repo, không áp dụng cho model, dataset, và nội dung lấy từ dataset hoặc do model sinh
trong `docs/results/` và `docs/images/`. Repo không phân phối model, adapter hay dataset.

| Thành phần | License |
|---|---|
| [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE): chỉ dùng phi thương mại (nghiên cứu hoặc đánh giá) |
| [GreenNode-Embedding-Large-VN-Mixed-V1](https://huggingface.co/GreenNode/GreenNode-Embedding-Large-VN-Mixed-V1) | MIT, phải xin quyền tải |
| [sailor2/Vietnamese_RAG](https://huggingface.co/datasets/sailor2/Vietnamese_RAG): tài liệu, câu hỏi đánh giá | Apache-2.0; dữ liệu gốc từ ExpertQA, UIT-ViQuAD 2.0, ZALO Legal QA, BKNewsCorpus |
| [AITeamVN/EvalRAGData](https://huggingface.co/datasets/AITeamVN/EvalRAGData): mẫu thiết kế bộ đánh giá | Apache-2.0 |
| [bkai-foundation-models/vi-alpaca](https://huggingface.co/datasets/bkai-foundation-models/vi-alpaca): một thử nghiệm fine-tune | trang dataset không ghi license |

[`m6c_v2_expert_answers.jsonl`](docs/results/m6c_v2_expert_answers.jsonl) gồm 182 câu trả lời **do Qwen2.5-3B-Instruct sinh** từ câu
hỏi và tài liệu của Vietnamese_RAG, dùng làm dữ liệu cho lần fine-tune thứ hai. Một số bảng khác trong `docs/results/` cũng chứa câu
trả lời của model này.
