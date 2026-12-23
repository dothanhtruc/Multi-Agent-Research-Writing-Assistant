# M5 — Training: SFT/LoRA Qwen2.5-3B-Instruct trên vi-alpaca (Colab T4)

Fine-tune LoRA cho model chung của các agent trên Google Colab free (T4), rồi đưa model về chạy bằng Ollama ở
laptop. Quyết định, cấu hình và số đo nằm ở `docs/design-decisions.md` mục 9.

## Cấu hình đã chốt

| Mục | Giá trị |
|---|---|
| Base | `Qwen/Qwen2.5-3B-Instruct` @ `aa8e725` (= Ollama `qwen2.5:3b-instruct-q4_K_M`); license Qwen Research → không công khai adapter/model |
| Dữ liệu | `bkai-foundation-models/vi-alpaca` @ `77fd8f9`, split M1 (seed 42): 12.000 câu chọn theo seed từ 48.005 câu train (bỏ 71 câu > 1.024 token), eval trên 1.000 câu val, test không dùng |
| Định dạng | chat template Qwen2.5 (trùng chuỗi Ollama dựng khi agent gọi), system `Bạn là một trợ lý AI hữu ích. Hãy trả lời bằng tiếng Việt.`, loss chỉ trên câu trả lời + `<|im_end|>` |
| LoRA | base fp16 (không QLoRA), r=16, alpha=32, dropout 0,05, q/k/v/o/gate/up/down |
| Tối ưu | lr 1e-4 cosine, warmup 3%, batch 2 × tích luỹ 8 = 16, 1 epoch = 750 step, fp16, gradient checkpointing, `group_by_length` |
| Eval / checkpoint | mỗi 125 step; giữ checkpoint có eval_loss thấp nhất |
| Đưa về local | merge → GGUF f16 → Q4_K_M (llama.cpp `v1.2.0`) → `ollama create` với TEMPLATE/SYSTEM/LICENSE của model gốc |

## File

| File | Vai trò |
|---|---|
| `sft_data.py` | bản ghi → hội thoại → input_ids/labels, chọn tập con, fingerprint, thống kê token, collator |
| `train_config.py` | hyperparameter, tham số `TrainingArguments`/`LoraConfig`, phiên bản thư viện ghim, tên GGUF/model Ollama |
| `bundle.py` | manifest sha256 của bundle tải lên Drive |
| `runlog.py` | `m5_loss.csv`, `run_state.json` (chạy tiếp an toàn, thời gian, VRAM), callback cho Trainer |
| `export.py` | kiểm tra tensor bản merge so với base |
| `modelfile.py` | Modelfile cho model mới, so `/api/show` với model gốc |
| `m5_sft_lora.ipynb` | notebook Colab: dữ liệu → train → merge + GGUF |
| `scripts/m5_data_stats.py` | → `docs/results/m5_data_fingerprint.json`, `m5_token_stats.json` |
| `scripts/m5_make_bundle.py` | → `outputs/m5/m5_bundle.zip` |
| `scripts/m5_create_ollama_model.py` | GGUF tải về → model Ollama |
| `scripts/m5_smoke_compare.py` | latency/VRAM các model → `docs/results/m5_local_smoke.{csv,md}` |

Test: `pytest tests/training` (không cần GPU; test cần Ollama đánh dấu `ollama`, cần dữ liệu đánh dấu `data`).

## Quy trình

Lệnh ở máy local chạy trong PowerShell tại thư mục project, với `$env:PYTHONIOENCODING = "utf-8"`.

### A. Máy local: đóng gói

```powershell
.venv/Scripts/python.exe scripts/m5_make_bundle.py
```

→ `outputs/m5/m5_bundle.zip` (~14 MB). Script dừng nếu `src/training` hoặc file kết quả M5 có thay đổi chưa commit
(manifest ghi commit để truy được phiên bản code), hoặc nếu dữ liệu khác `m5_data_fingerprint.json`.

### B. Google Drive

Tạo thư mục `MyDrive/multiagent_m5/`, kéo `m5_bundle.zip` vào (bắt buộc đúng tên, đúng chỗ) và nên để
`m5_sft_lora.ipynb` cùng chỗ (mở bằng *Mở bằng → Google Colaboratory*; sửa trên Colab tự lưu vào file đó). Tải lại
bản mới thì chọn *Thay thế tệp hiện có*: Drive cho phép hai file trùng tên, notebook có thể đọc nhầm bản cũ. Kiểm
tra dòng `bundle OK: commit …` notebook in ra khớp commit vừa đóng gói. Notebook tự tạo `runs/` và `gguf/`, không sửa
tay trong đó khi đang train.

Dung lượng Drive (lúc nhiều nhất, nếu chưa dọn gì): checkpoint chạy thử ~1,1 GB, checkpoint chạy dài ~1,1 GB, 3 file
GGUF ~5,8 GB. File Colab xoá (checkpoint cũ bị thay) vào Thùng rác của Drive và vẫn tính dung lượng tới khi dọn
Thùng rác. Cần ~8–10 GB trống; dọn theo mục cuối notebook thì còn ~5 GB.

### C. Colab: chạy thử (~45 phút)

1. [colab.research.google.com](https://colab.research.google.com) → *File → Upload notebook* → `src/training/m5_sft_lora.ipynb`.
2. *Runtime → Change runtime type → T4 GPU* (notebook đã ghi sẵn T4).
3. Ô **Thiết lập**: giữ `DRY_RUN = True`, `RUN_TRAIN = True`, `RUN_EXPORT = True`, `EXPORT_BASE = True`.
4. *Runtime → Run all*, cho phép truy cập Drive.
5. (Tuỳ chọn) thử chạy tiếp: khi log báo đã lưu `checkpoint-20`, bấm *Runtime → Interrupt execution*, rồi *Run all*
   lại: phải in `checkpoint mới nhất: …/checkpoint-20` và train tiếp từ step 20.
6. Báo lại cho Claude Code các dòng in ra ở: phiên bản thư viện, "đo VRAM batch dài nhất", "eval loss của base",
   ô báo cáo (eval loss, token/s, VRAM, **ƯỚC TÍNH chạy dài**), và lỗi nếu có.
7. Tải về `D:\Project_MultiAgent\outputs\m5\` (gitignore), giữ nguyên tên file và thư mục con:
   - `gguf/qwen2.5-3b-instruct-llamacpp-Q4_K_M.gguf` + `.gguf.json` (base qua cùng quy trình) → `outputs\m5\gguf\`
   - `gguf/qwen2.5-3b-vialpaca-dryrun-Q4_K_M.gguf` + `.gguf.json` (bản chạy thử) → `outputs\m5\gguf\`
   - `runs/sft-r16-n12000-s42-dryrun/m5_train_config.json`, `m5_loss.csv` →
     `outputs\m5\runs\sft-r16-n12000-s42-dryrun\` (chỉ 2 file, không tải cả thư mục run: có checkpoint > 1 GB)

   Claude Code kiểm tra đường đưa về Ollama bằng bản chạy thử trước khi chạy dài.

Chỉ sửa ô Thiết lập. Sửa chỗ khác trên Colab thì báo lại để cập nhật bản trong repo (bản trong repo là bản chuẩn).

### D. Colab: chạy dài (~2,5 giờ)

1. Ô Thiết lập: `DRY_RUN = False` (giữ các cờ khác; bản base đã có trên Drive nên tự bỏ qua).
2. *Run all*. Colab free có thể ngắt phiên khi để không quá lâu hoặc khi hết hạn mức GPU.
3. Bị ngắt: kết nối lại runtime T4 → *Run all*. Notebook lấy checkpoint mới nhất trên Drive, train tiếp; thời gian
   các phiên được cộng dồn trong `run_state.json`. Nếu báo `IdentityMismatch` (cấu hình hoặc code khác lần trước) thì
   dừng và báo lại, không xoá thư mục run.
4. Train xong mà hết hạn mức GPU trước Phần 2: đổi sang runtime CPU, đặt `RUN_TRAIN = False`, *Run all* → chỉ chạy
   merge + GGUF.
5. Tải về `outputs\m5\`: `gguf/qwen2.5-3b-vialpaca-Q4_K_M.gguf` + `.gguf.json` → `outputs\m5\gguf\`;
   `runs/sft-r16-n12000-s42/m5_train_config.json`, `m5_loss.csv` → `outputs\m5\runs\sft-r16-n12000-s42\`.

Lần chạy 2026-12-22 (T4, một phiên, không bị ngắt): chạy thử ~45 phút (train 5,8 phút, xuất 2 GGUF 27,5 phút);
chạy dài: train + 7 lần eval 1,9 giờ, xuất GGUF 21 phút.

### E. Máy local: đưa về Ollama

Kho model của Ollama phải ở ổ D (`D:\Project_MultiAgent\models\ollama`). Không chạy tác vụ GPU khác song song.

```powershell
.venv/Scripts/python.exe scripts/m5_create_ollama_model.py --gguf outputs/m5/gguf/qwen2.5-3b-vialpaca-Q4_K_M.gguf
.venv/Scripts/python.exe scripts/smoke_llm.py --model qwen2.5-3b-vialpaca:q4_K_M
.venv/Scripts/python.exe scripts/run_pipeline.py --question "Sông Hồng chảy qua những tỉnh nào?" --set llm.model=qwen2.5-3b-vialpaca:q4_K_M
.venv/Scripts/python.exe scripts/m5_smoke_compare.py --models qwen2.5:3b-instruct-q4_K_M qwen2.5-3b-llamacpp:q4_K_M qwen2.5-3b-vialpaca:q4_K_M
```

Model đối chứng (base qua cùng quy trình): `m5_create_ollama_model.py --gguf outputs/m5/gguf/qwen2.5-3b-instruct-llamacpp-Q4_K_M.gguf`.
Kết quả nhỏ dùng cho báo cáo được chép vào `docs/results/`:

```powershell
cp outputs/m5/runs/sft-r16-n12000-s42/m5_train_config.json docs/results/m5_train_config.json
cp outputs/m5/runs/sft-r16-n12000-s42/m5_loss.csv docs/results/m5_loss.csv
cp outputs/m5/runs/sft-r16-n12000-s42-dryrun/m5_train_config.json docs/results/m5_dryrun_train_config.json
cp outputs/m5/runs/sft-r16-n12000-s42-dryrun/m5_loss.csv docs/results/m5_dryrun_loss.csv
cp outputs/m5/gguf/qwen2.5-3b-vialpaca-Q4_K_M.gguf.json docs/results/m5_gguf_finetuned.json
cp outputs/m5/gguf/qwen2.5-3b-instruct-llamacpp-Q4_K_M.gguf.json docs/results/m5_gguf_base_llamacpp.json
```

Dùng model mới cho cả pipeline: `--set llm.model=qwen2.5-3b-vialpaca:q4_K_M` (không đổi `configs/default.yaml`).
Quyết định, số đo và hạn chế: `docs/design-decisions.md` mục 9.

## Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| `Chưa có …/m5_bundle.zip` | sai thư mục Drive (phải là `MyDrive/multiagent_m5/m5_bundle.zip`) |
| `sai sha256` / `thừa …` khi kiểm tra bundle | tải lại zip từ máy local, không giải nén hay sửa trên Drive |
| Phiên bản thư viện ≠ bản ghim | *Runtime → Restart session* → *Run all* |
| Không có GPU / không phải T4 | hết hạn mức GPU: đợi hôm sau; `ALLOW_NON_T4 = True` chỉ khi chấp nhận số đo không so được |
| OOM ở ô đo VRAM hoặc khi train | dừng, báo lại (phương án: max_seq_length 768 hoặc QLoRA, cần chốt lại) |
| `loss không hữu hạn` | fp16 tràn số: dừng, báo lại |
| `IdentityMismatch` | thư mục run có trạng thái của cấu hình/code khác: báo lại trước khi xoá gì |
| Lỗi build llama.cpp / convert / quantize | gửi phần log in ra; adapter đã nằm trên Drive nên không phải train lại |
| Drive đầy | xoá `runs/*-dryrun/`, checkpoint cũ, dọn Thùng rác |
