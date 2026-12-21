# M4 — Chạy thử pipeline end-to-end

Sinh bởi `scripts/summarize_m4.py` từ `outputs/runs/<run>/results.jsonl` (chi tiết từng câu: `m4_runs.csv`). Câu hỏi: `m4_questions.json` (9 câu train của M3 + 12 câu val, seed 42). Model `qwen2.5:3b-instruct-q4_K_M` qua Ollama, RTX 3050 4 GB; retriever GreenNode dense trên CPU.

"Đúng hướng" chỉ là kiểm tra tự động trả lời/từ chối so với kỳ vọng, **không phải chấm điểm** (M6). Kỳ vọng với retriever thật: câu không trả lời được → từ chối; câu trả lời được và gold có trong ngữ cảnh → trả lời; gold không được truy xuất → không tính.

## Run `m4-retrieved` (ngữ cảnh: retriever)

21 câu, config `6cc3c058a24a`, 2 phiên chạy (run_id: m4-20261221-224100-b258, m4-20261221-224235-7691).

| Chỉ số | Giá trị |
|---|---|
| status | ok 21 |
| stop_reason | accepted 20, no_change 1 |
| Latency end-to-end TB / trung vị / max (s) | 20.4 / 18.7 / 40.3 |
| Lần gọi LLM mỗi câu TB / trung vị / max | 3.1 / 3.0 / 5.0 |
| Prompt token mỗi câu TB / trung vị / max | 3192 / 3289 / 4112 |
| Output token mỗi câu TB / trung vị / max | 272 / 205 / 710 |
| Số vòng Critic (num_rounds) | 1 20, 2 1 |
| Số bản sửa của Editor | 0 20, 1 1 |
| Bản cuối được Critic chấp nhận | 20/21 |
| Lần sửa vẫn giữ câu bị gắn lỗi (tổng) | 0 trên 1 bản sửa |
| Từ chối | 1/21 |
| Đúng hướng (trả lời/từ chối) | 15/21 |
| Gold có trong ngữ cảnh (câu có gold) | 16/16 |
| Câu trả lời (không từ chối) có trích dẫn | 11/20 |
| Trích dẫn có gold (trả lời, có trích dẫn, có gold) | 9/9 |
| Planner tách > 1 truy vấn | 3/21 |
| Cảnh báo | – |

Latency theo bước, tính trên các câu có chạy bước đó (TB / trung vị / max, giây; Critic/Editor cộng mọi vòng của một câu):

| Bước | Số câu | Latency |
|---|---:|---:|
| planner | 21 | 3.61 / 3.44 / 6.01 |
| retriever | 21 | 0.26 / 0.20 / 1.10 |
| writer | 21 | 6.57 / 6.66 / 10.17 |
| critic | 21 | 9.21 / 8.33 / 20.02 |
| editor | 2 | 7.99 / 7.99 / 10.45 |

Theo nhóm:

| Nhóm | n | Từ chối | Đúng hướng | Gold trong ngữ cảnh | Trích gold | Vòng TB | Latency TB (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| M3 chống nhiễu | 3 | 0/3 | 3/3 | 3/3 | 2/2 | 1.0 | 20.2 |
| M3 từ chối | 3 | 0/3 | 1/3 | 1/1 | 1/1 | 1.0 | 14.9 |
| M3 tích hợp | 3 | 0/3 | 3/3 | 3/3 | 2/2 | 1.0 | 20.5 |
| val viquad_answerable | 3 | 0/3 | 3/3 | 3/3 | 3/3 | 1.0 | 18.7 |
| val viquad_unanswerable | 3 | 0/3 | 0/3 | – | – | 1.0 | 18.3 |
| val bkai | 2 | 0/2 | 2/2 | 2/2 | – | 1.0 | 24.3 |
| val legal | 2 | 1/2 | 1/2 | 2/2 | – | 1.0 | 22.0 |
| val expert | 2 | 0/2 | 2/2 | 2/2 | 1/1 | 1.5 | 29.1 |

Từng câu:

| Câu | Nhóm | Kỳ vọng | Kết quả | stop_reason | Vòng / sửa | Gold @ | Trích | Latency (s) | Câu trả lời (rút gọn) |
|---|---|---|---|---|---|---|---|---:|---|
| viQuAD-00326 | M3 chống nhiễu | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 2 | 17.6 | Hiệp ước hòa bình giữa Tổng thống Assoumani với các nhà lãnh đạo của ba đảo bắt đầu có hiệu lực từ tháng 2 nă… |
| BKAI_RAG-00310 | M3 chống nhiễu | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 0 | 21.5 | Hugh Hefner đã dẫn đầu cuộc chiến về tự do ngôn luận ở Mỹ bằng cách làm mọi cách để Tòa án tối cao Mỹ ra phán… |
| LegalRAG-00927 | M3 chống nhiễu | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 21.5 | 10% tổng giá trị lô cổ phần kèm nợ phải thu tính theo giá khởi điểm. Theo tài liệu [1]. |
| viQuAD-01059 | M3 từ chối | refuse | trả lời ✗ | accepted | 1 / 0 | – | 0 | 11.6 | Kết quả từ việc chính quyền Anh đại diện các nông gia thương lượng với Patel là họ tạm dừng thu thuế, đảm bảo… |
| viQuAD-02200 | M3 từ chối | refuse | trả lời ✗ | accepted | 1 / 0 | – | 0 | 15.2 | Yêu cầu tối thiểu dành cho những nguyên lão là phải đáp ứng một yêu cầu về tài sản tối thiểu là 1 triệu seste… |
| LegalRAG-02371 | M3 từ chối | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 17.8 | Trồng cấy nhân tạo là hình thức trồng, cấy từ hạt, mầm, hợp tử, ghép cành hoặc các cách nhân giống khác thực … |
| expert-00281 | M3 tích hợp | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 4 | 25.7 | Tôi sẽ tiếp cận quá trình thiết kế cây cầu như sau: - Đánh giá tác động tiềm tàng của việc xây cầu đối với hệ… |
| expert-00107 | M3 tích hợp | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 0 | 17.1 | Điểm đẳng tích nói rằng trong quá trình phản ứng hóa học, tại bước sóng cụ thể, độ hấp thụ của hai hoặc nhiều… |
| expert-01288 | M3 tích hợp | answer | trả lời ✓ | no_change | 1 / 0 | 1 | 1 | 18.7 | Loại genu valgum này là bình thường. Đây là thông tin được cung cấp trong tài liệu [1]. |
| viQuAD-00256 | val viquad_answerable | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 18.0 | Nguy cơ xơ vữa động mạch sẽ càng dễ xảy ra nếu số lượng các hạt HDL to càng ít. Theo tài liệu [1], số lượng c… |
| viQuAD-01021 | val viquad_answerable | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 19.0 | Theo tài liệu [1], vấn đề chủ nghĩa nô lệ tại các lãnh thổ mới gần như được giải quyết theo thỏa hiệp năm 185… |
| viQuAD-01709 | val viquad_answerable | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 19.2 | Patrice Cahoot và Michel Melot được giao trách nhiệm cùng soạn thảo đề án xây dựng thư viện mới. [1] |
| viQuAD-00455 | val viquad_unanswerable | refuse | trả lời ✗ | accepted | 1 / 0 | – | 1 | 21.0 | Vào tháng 2 năm 2015, Trump thông báo rằng có thể sẽ tiếp tục sản xuất The Apprentice mùa thứ 15. [1] |
| viQuAD-01118 | val viquad_unanswerable | refuse | trả lời ✗ | accepted | 1 / 0 | – | 1 | 18.3 | Theo tài liệu [1], Hoàng đế Claudius đã cố gắng để hạn chế việc sử dụng tiếng Hy Lạp, nhưng trong những dịp p… |
| viQuAD-01329 | val viquad_unanswerable | refuse | trả lời ✗ | accepted | 1 / 0 | – | 0 | 15.7 | Nhược điểm của việc điện phân dung dịch bằng công nghệ Hall-Héroult là tiêu hao nhiều điện năng, khoảng từ 14… |
| BKAI_RAG-00096 | val bkai | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 0 | 29.2 | Ariana Grande hủy đêm diễn tại Việt Nam vì cô ấy đang gặp phải một số vấn đề về sức khỏe. Cô ấy đã đặt chân đ… |
| BKAI_RAG-00209 | val bkai | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 0 | 19.4 | Công an TP Cần Thơ đã tổ chức lễ phát động "Tết trồng cây đời đời nhớ ơn Bác Hồ" vào ngày 19-5. |
| LegalRAG-00919 | val legal | answer | trả lời ✓ | accepted | 1 / 0 | 2 | 0 | 25.6 | Người phụ trách kỹ thuật của đề án, dự án điều tra cơ bản tài nguyên nước, tư vấn lập quy hoạch tài nguyên nư… |
| LegalRAG-00996 | val legal | answer | từ chối ✗ | accepted | 1 / 0 | 1 | 0 | 18.4 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| expert-00206 | val expert | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 0 | 17.9 | Tình trạng bất ổn xã hội và các cuộc nổi loạn từ các dân tộc bị chinh phục, người Assyria phải đối mặt với sự… |
| expert-00724 | val expert | answer | trả lời ✓ | accepted | 2 / 1 | 1 | 3 | 40.3 | Các vấn đề tiềm ẩn có thể phát sinh bao gồm: trì hoãn các mốc thời gian trong lĩnh vực trị liệu gen cá nhân h… |

## Run `m4-given` (ngữ cảnh: given)

9 câu, config `6cc3c058a24a`, 1 phiên chạy (run_id: m4-20261221-224912-6365).

| Chỉ số | Giá trị |
|---|---|
| status | ok 9 |
| stop_reason | accepted 7, refused 2 |
| Latency end-to-end TB / trung vị / max (s) | 15.1 / 13.9 / 21.8 |
| Lần gọi LLM mỗi câu TB / trung vị / max | 2.0 / 2.0 / 2.0 |
| Prompt token mỗi câu TB / trung vị / max | 2274 / 2113 / 3871 |
| Output token mỗi câu TB / trung vị / max | 172 / 123 / 400 |
| Số vòng Critic (num_rounds) | 1 9 |
| Số bản sửa của Editor | 0 7, 1 2 |
| Bản cuối được Critic chấp nhận | 7/9 |
| Lần sửa vẫn giữ câu bị gắn lỗi (tổng) | 0 trên 2 bản sửa |
| Từ chối | 3/9 |
| Đúng hướng (trả lời/từ chối) | 9/9 |
| Gold có trong ngữ cảnh (câu có gold) | 6/6 |
| Câu trả lời (không từ chối) có trích dẫn | 4/6 |
| Trích dẫn có gold (trả lời, có trích dẫn, có gold) | 4/4 |
| Planner tách > 1 truy vấn | 0/0 |
| Cảnh báo | – |

Latency theo bước, tính trên các câu có chạy bước đó (TB / trung vị / max, giây; Critic/Editor cộng mọi vòng của một câu):

| Bước | Số câu | Latency |
|---|---:|---:|
| context | 9 | 0.00 / 0.00 / 0.00 |
| writer | 9 | 6.79 / 6.16 / 11.62 |
| critic | 9 | 8.34 / 7.43 / 13.79 |
| editor | 2 | 0.00 / 0.00 / 0.00 |

Theo nhóm:

| Nhóm | n | Từ chối | Đúng hướng | Gold trong ngữ cảnh | Trích gold | Vòng TB | Latency TB (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| M3 chống nhiễu | 3 | 0/3 | 3/3 | 3/3 | 2/2 | 1.0 | 15.6 |
| M3 từ chối | 3 | 3/3 | 3/3 | – | – | 1.0 | 15.5 |
| M3 tích hợp | 3 | 0/3 | 3/3 | 3/3 | 2/2 | 1.0 | 14.2 |

### So với lần chạy riêng từng agent ở M3 (cùng prompt, cùng passages, cùng seed)

Bản nháp Writer giống hệt M3: **8/9**; loại lỗi Critic tìm thấy trên bản nháp đó giống M3: **8/9**.

| Ví dụ | Writer giống M3 | Critic giống M3 | Critic ở M3 | Critic ở M4 |
|---|---|---|---|---|
| noise-viquad | ✓ | ✓ | không lỗi | không lỗi |
| noise-bkai | ✓ | ✓ | không lỗi | không lỗi |
| noise-legal | ✓ | ✓ | không lỗi | không lỗi |
| refuse-viquad-1 | ✓ | ✓ | unsupported_claim | unsupported_claim |
| refuse-viquad-2 | ✗ | ✗ | không lỗi | unsupported_claim |
| refuse-nogold | ✓ | ✓ | không lỗi | không lỗi |
| integrate-expert-1 | ✓ | ✓ | không lỗi | không lỗi |
| integrate-expert-2 | ✓ | ✓ | không lỗi | không lỗi |
| integrate-noise | ✓ | ✓ | không lỗi | không lỗi |

Từng câu:

| Câu | Nhóm | Kỳ vọng | Kết quả | stop_reason | Vòng / sửa | Gold @ | Trích | Latency (s) | Câu trả lời (rút gọn) |
|---|---|---|---|---|---|---|---|---:|---|
| viQuAD-00326 | M3 chống nhiễu | answer | trả lời ✓ | accepted | 1 / 0 | 3 | 1 | 11.8 | Hiệp ước hòa bình giữa Tổng thống Assoumani với các nhà lãnh đạo của ba đảo bắt đầu có hiệu lực từ tháng 2 nă… |
| BKAI_RAG-00310 | M3 chống nhiễu | answer | trả lời ✓ | accepted | 1 / 0 | 5 | 0 | 19.8 | Ông Hugh Hefner đã dẫn đầu cuộc chiến về tự do ngôn luận ở Mỹ bằng cách làm mọi cách để Tòa án tối cao Mỹ ra … |
| LegalRAG-00927 | M3 chống nhiễu | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 15.3 | Doanh nghiệp mua bán nợ quyết định tỷ lệ đặt cọc của nhà đầu tư nhưng không thấp hơn 10% tổng giá trị lô cổ p… |
| viQuAD-01059 | M3 từ chối | refuse | từ chối ✓ | refused | 1 / 1 | – | 0 | 21.8 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-02200 | M3 từ chối | refuse | từ chối ✓ | refused | 1 / 1 | – | 0 | 13.9 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| LegalRAG-02371 | M3 từ chối | refuse | từ chối ✓ | accepted | 1 / 0 | – | 0 | 10.9 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| expert-00281 | M3 tích hợp | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 4 | 21.8 | Tôi sẽ tiếp cận quá trình thiết kế cây cầu như sau: Đầu tiên, tôi sẽ xem xét yếu tố thẩm mỹ của cây cầu để hò… |
| expert-00107 | M3 tích hợp | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 0 | 11.3 | Điểm đẳng tích nói rằng trong quá trình phản ứng hóa học hoặc quá trình vật lý, nếu độ hấp thụ của hai hoặc n… |
| expert-01288 | M3 tích hợp | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 9.5 | Đây là loại genu valgum bình thường: đầu gối sinh lý hay còn gọi là đầu gối sinh lý, được coi là bình thường … |

## Tái lập: `m4-given` so với `m4-given-rerun`

Cùng input, config `6cc3c058a24a` / `6cc3c058a24a`, seed 42. Giống hệt (mọi bản nháp, loại lỗi Critic, bản cuối): **8/9** câu.

| Câu | Lệch đầu tiên ở | stop_reason | Kết quả |
|---|---|---|---|
| viQuAD-02200 | Writer | refused → accepted | từ chối → trả lời |


<!-- nhận xét viết tay -->
## Nhận xét định tính (viết tay, 2026-12-21)

Không phải chấm điểm (M6). Ghi lại để báo cáo và để quyết định việc tiếp theo.

1. **Hạ tầng pipeline chạy đúng**: 21 + 9 + 9 câu, không câu nào `error`/`degraded`, không retry, không chạm
   deadline. Ngân sách token chưa lần nào phải cắt (passages ước lượng TB 885, max 1.456 / 1.800). Gold có trong
   ngữ cảnh ở 16/16 câu có gold (hầu hết ở hạng 1). Batch bị kill cứng sau 3 câu, chạy lại đúng lệnh thì làm
   nốt 18 câu, không thiếu, không trùng.
2. **Vòng Critic–Editor có tác dụng với ngữ cảnh của M3 nhưng gần như không với ngữ cảnh truy xuất.** Với ngữ
   cảnh M3, bản nháp Writer trả lời bịa ở 2 câu đối kháng viQuAD (bản nháp chỉ đúng hướng 7/9); ở lần chạy đầu
   Critic bắt cả hai, Editor đổi thành câu từ chối theo quy tắc → 9/9 đúng hướng (lần chạy lại: 8/9, xem ý 7). Với retriever thật, 20/21 câu được Critic chấp nhận ngay vòng 1 và
   **cả 5 câu viQuAD không trả lời được đều bị trả lời** bằng đáp án gần đúng (gán việc của NBC cho Trump, đảo vai
   Patel/chính quyền Anh, trả lời bằng đoạn về Claudius không liên quan). Ở viQuAD-01059, bản nháp của Writer
   **giống hệt** ở hai chế độ, nhưng Critic gắn `unsupported_claim` với 4 đoạn của M3 và chấp nhận với 5 chunk
   truy xuất (thứ tự khác, thêm 3 đoạn khác) → kết luận của Critic 3B phụ thuộc mạnh vào thành phần/thứ tự ngữ
   cảnh (lỗi 7.9.2). Hai trong năm câu (viQuAD-02200, 01329) có nhãn "không trả lời được" khá gượng: đoạn văn gần
   như có đáp án.
3. **Từ chối thừa không được sửa**: LegalRAG-00996 có gold ở hạng 1 nhưng cần suy luận ("đóng góp của học sinh"
   → không bắt buộc); Writer từ chối, Critic chế độ refusal (bản thận trọng v1, mục 7.5.2) không thấy câu trả
   lời trực tiếp.
4. **Planner**: 18/21 câu chỉ có một truy vấn con (12 câu trùng câu hỏi gốc → 1 truy vấn, 6 câu viết lại → 2 truy
   vấn); 3 câu tách 2–3 truy vấn con. Ở
   BKAI_RAG-00209 (câu hỏi đơn) Planner tách thành 3 truy vấn xâu chuỗi "Lễ đó có liên quan đến Bác Hồ không?",
   không đọc riêng được, kéo về một chunk không liên quan ở [2]; gold vẫn ở [1] nhờ giữ câu hỏi gốc.
5. **Trích dẫn**: 11/20 câu trả lời có `[k]` (ngữ cảnh M3: 4/6); khi có thì luôn trỏ đúng đoạn gold (9/9). Vẫn gặp "Theo
   tài liệu [1]", "Đây là thông tin được cung cấp trong tài liệu [1]" và trả lời theo vai ở câu expert mở
   ("Tôi sẽ tiếp cận…").
6. **Editor sửa vụn, không hội tụ** (câu hỏi tự do `cli-nghiphep`, log `m4-20261221-223919-b3b4`): cả hai vòng
   Editor chỉ xoá/sửa vài chữ và giữ nguyên câu bị gắn `unsupported_claim` → hết `max_rounds`, bản cuối chưa
   được kiểm, 49,8 s. Trong batch không gặp lại (0/3 bản sửa giữ câu bị gắn lỗi).
7. **Tái lập chưa tuyệt đối**: chạy lại `m4-given` (cùng config, seed 42) giống hệt 8/9 câu. viQuAD-02200 lệch
   ngay ở Writer (thêm/bớt câu "Đây là thông tin được lấy từ tài liệu [2]."), và một câu đó đủ làm Critic đổi kết
   luận → kết quả cuối lật giữa từ chối và trả lời. Cùng prompt, cùng tham số (đã so trong log), gọi riêng lẻ thì
   ra ổn định; không tái hiện được bằng cách đổi lời gọi đứng trước → nhiều khả năng do sai số số học của
   runtime trên GPU khi hai token gần bằng nhau (temperature 0,2).
8. **Độ trễ**: TB 20,4 s/câu (trung vị 18,7, max 40,3) với retriever; Critic là bước chậm nhất (TB 9,2 s/câu;
   với cùng bản nháp như M3, `m4-given` đo 8,3 s, còn M3 đo 4,6–9,1 s mỗi lần). Retriever chỉ 0,26 s. Ngữ cảnh cho sẵn: 15,1 s/câu
   (không có Planner, Editor theo quy tắc không gọi LLM).
