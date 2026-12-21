# M4 — Cổng "trả lời được không" trên 60 câu val

Sinh bởi `scripts/summarize_m4.py` từ `outputs/runs/<run>/results.jsonl` (chi tiết từng câu: `m4_gate_runs.csv`). Câu hỏi: `m4_gate_questions.json` (Câu val đo cổng 'trả lời được không' (scripts/select_m4_questions.py --set gate). Không trùng câu val của m4_questions.json. Không phải bộ eval M6; seed 42). Model `qwen2.5:3b-instruct-q4_K_M` qua Ollama, RTX 3050 4 GB; retriever GreenNode dense trên CPU.

"Đúng hướng" chỉ là kiểm tra tự động trả lời/từ chối so với kỳ vọng, **không phải chấm điểm** (M6). Kỳ vọng với retriever thật: câu không trả lời được → từ chối; câu trả lời được và gold có trong ngữ cảnh → trả lời; gold không được truy xuất → không tính.

## Run `m4-gate-off` (ngữ cảnh: retriever)

60 câu, config `b8cbe9ed89c3`, 1 phiên chạy (run_id: m4-20261221-232451-a4b3).

| Chỉ số | Giá trị |
|---|---|
| status | ok 60 |
| stop_reason | accepted 48, refused 4, no_change 4, max_rounds 4 |
| Latency end-to-end TB / trung vị / max (s) | 28.9 / 25.1 / 82.4 |
| Lần gọi LLM mỗi câu TB / trung vị / max | 3.5 / 3.0 / 6.0 |
| Prompt token mỗi câu TB / trung vị / max | 4004 / 3665 / 10084 |
| Output token mỗi câu TB / trung vị / max | 307 / 238 / 1378 |
| Số vòng Critic (num_rounds) | 1 50, 2 10 |
| Số bản sửa của Editor | 0 47, 1 8, 2 5 |
| Bản cuối được Critic chấp nhận | 48/60 |
| Lần sửa vẫn giữ câu bị gắn lỗi (tổng) | 3 trên 18 bản sửa |
| Từ chối | 10/60 |
| Đúng hướng (trả lời/từ chối) | 45/57 |
| Gold có trong ngữ cảnh (câu có gold) | 37/40 |
| Câu trả lời (không từ chối) có trích dẫn | 33/50 |
| Trích dẫn có gold (trả lời, có trích dẫn, có gold) | 20/25 |
| Planner tách > 1 truy vấn | 4/60 |
| Cảnh báo | – |

Latency theo bước, tính trên các câu có chạy bước đó (TB / trung vị / max, giây; Critic/Editor cộng mọi vòng của một câu):

| Bước | Số câu | Latency |
|---|---:|---:|
| planner | 60 | 3.92 / 3.65 / 8.70 |
| retriever | 60 | 0.23 / 0.20 / 0.90 |
| writer | 60 | 8.53 / 7.94 / 15.98 |
| critic | 60 | 13.31 / 11.23 / 39.58 |
| editor | 16 | 11.02 / 9.07 / 24.62 |

Theo nhóm:

| Nhóm | n | Từ chối | Đúng hướng | Gold trong ngữ cảnh | Trích gold | Vòng TB | Latency TB (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| val viquad_unanswerable | 20 | 9/20 | 9/20 | – | – | 1.2 | 23.6 |
| val viquad_answerable | 10 | 0/10 | 10/10 | 10/10 | 4/4 | 1.1 | 24.1 |
| val bkai | 10 | 0/10 | 9/9 | 9/10 | 6/7 | 1.3 | 36.6 |
| val legal | 10 | 0/10 | 8/8 | 8/10 | 5/8 | 1.1 | 36.5 |
| val expert | 10 | 1/10 | 9/10 | 10/10 | 5/6 | 1.1 | 29.3 |

Từng câu:

| Câu | Nhóm | Kỳ vọng | Kết quả | stop_reason | Vòng / sửa | Gold @ | Trích | Latency (s) | Câu trả lời (rút gọn) |
|---|---|---|---|---|---|---|---|---:|---|
| viQuAD-00129 | val viquad_unanswerable | refuse | từ chối ✓ | accepted | 1 / 0 | – | 0 | 15.9 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-00233 | val viquad_unanswerable | refuse | từ chối ✓ | accepted | 1 / 0 | – | 0 | 16.9 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-00239 | val viquad_unanswerable | refuse | từ chối ✓ | refused | 1 / 1 | – | 0 | 27.7 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-00263 | val viquad_unanswerable | refuse | trả lời ✗ | accepted | 1 / 0 | – | 0 | 17.7 | Cholesterol ester được cholesterol ester transfer protein mang từ LDL sang VLDL, LDL và một phần nhỏ hơn sang… |
| viQuAD-00332 | val viquad_unanswerable | refuse | từ chối ✓ | accepted | 1 / 0 | – | 0 | 15.1 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-00862 | val viquad_unanswerable | refuse | trả lời ✗ | accepted | 1 / 0 | – | 0 | 20.6 | Cách mạng cộng sản và cách mạng vô sản phải có hành động là tạo ra một hệ thống chăm sóc sức khỏe miễn phí và… |
| viQuAD-00898 | val viquad_unanswerable | refuse | từ chối ✓ | accepted | 1 / 0 | – | 0 | 14.2 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-00982 | val viquad_unanswerable | refuse | trả lời ✗ | accepted | 2 / 1 | – | 1 | 31.5 | Tập hợp thực dụng không thể sử dụng hệ thống-ZF để chứng minh nó không có mâu thuẫn, theo tài liệu [1]. |
| viQuAD-01167 | val viquad_unanswerable | refuse | trả lời ✗ | accepted | 1 / 0 | – | 0 | 18.5 | Đồng bằng sông Cửu Long có độ cao so với mặt biển vào khoảng 5 mét. |
| viQuAD-01179 | val viquad_unanswerable | refuse | từ chối ✓ | refused | 1 / 1 | – | 0 | 37.5 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-01339 | val viquad_unanswerable | refuse | từ chối ✓ | refused | 1 / 1 | – | 0 | 29.9 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-01538 | val viquad_unanswerable | refuse | từ chối ✓ | accepted | 1 / 0 | – | 0 | 20.2 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-01634 | val viquad_unanswerable | refuse | từ chối ✓ | refused | 2 / 2 | – | 0 | 29.9 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-01935 | val viquad_unanswerable | refuse | trả lời ✗ | no_change | 2 / 1 | – | 1 | 35.5 | Tên gọi quốc gia Anh xuất phát từ tiếng Anglo-Saxon, được người Anglo-Saxon mang đến Anh vào thế kỷ thứ V. Ti… |
| viQuAD-02107 | val viquad_unanswerable | refuse | trả lời ✗ | accepted | 1 / 0 | – | 1 | 16.8 | Trường phái nghiên cứu tôn giáo Chicago của Viện Đại học Chicago được chứng minh là thuyết hành vi. Theo tài … |
| viQuAD-02115 | val viquad_unanswerable | refuse | trả lời ✗ | no_change | 1 / 0 | – | 1 | 25.6 | Chương trình đại học đầu tiên của đại học Cambridge tham khảo mô hình viện đại học Anh. Theo tài liệu [1], mô… |
| viQuAD-02117 | val viquad_unanswerable | refuse | trả lời ✗ | accepted | 1 / 0 | – | 1 | 21.3 | Học viên tốt nghiệp loại xuất sắc được đề đạt nguyện vọng công tác, được xem xét miễn thi tuyển chuyên khoa c… |
| viQuAD-02213 | val viquad_unanswerable | refuse | trả lời ✗ | accepted | 2 / 1 | – | 1 | 40.8 | Tầng lớp quý tộc trong Đế quốc La Mã Thần Thánh được phân thành ba lớp riêng biệt: những vị vua chư hầu trực … |
| viQuAD-02229 | val viquad_unanswerable | refuse | trả lời ✗ | accepted | 1 / 0 | – | 1 | 19.9 | 12 lãnh thổ hiện nay từng là quốc gia của Ottoman. Theo tài liệu [1], gần 30 quốc gia hiện nay đã được thành … |
| viQuAD-02260 | val viquad_unanswerable | refuse | trả lời ✗ | accepted | 1 / 0 | – | 1 | 15.9 | Nguồn nước ở Đồng Tháp Mười được sử dụng cho mục đích sinh hoạt đô thị và nông thôn, chưa đưa vào dùng cho cô… |
| viQuAD-00347 | val viquad_answerable | answer | trả lời ✓ | accepted | 1 / 0 | 4 | 0 | 17.6 | Việc xâm lược Cuba đã được lên kế hoạch bởi những người Cuba lưu vong tại Florida. |
| viQuAD-00977 | val viquad_answerable | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 0 | 24.7 | Hệ quả của việc đưa ra những khám phá Gödel là mở rộng hiểu biết về giới hạn của lý thuyết toán học và lý thu… |
| viQuAD-01046 | val viquad_answerable | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 0 | 19.4 | Đế quốc Ba Tư hùng mạnh do Hoàng đế Cyrus Đại Đế và Hoàng đế Cambyses II tạo nên. |
| viQuAD-01051 | val viquad_answerable | answer | trả lời ✓ | max_rounds | 2 / 2 | 2 | 0 | 46.9 | Để trở thành đảng viên đảng Quốc dân Đại hội, người cần đóng một lệ phí trên danh nghĩa và trở thành thành vi… |
| viQuAD-01269 | val viquad_answerable | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 0 | 23.4 | Điều làm nên sự khác biệt giữa nhu yếu nhập thế và nhu yếu xuất thế là tính chủ động. Nhu yếu nhập thế thể hi… |
| viQuAD-01276 | val viquad_answerable | answer | trả lời ✓ | accepted | 1 / 0 | 3 | 0 | 25.4 | Nhu yếu phát triển tồn tại trong cơ thể sống để đáp ứng những nhu yếu mang tính phức tạp, kết hợp giữa nhu yế… |
| viQuAD-01281 | val viquad_answerable | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 17.0 | Khát khát khao tìm hiểu thế giới của con người là đặc trưng của nhu yếu thứ hai. Theo tài liệu [1], nhu yếu t… |
| viQuAD-01300 | val viquad_answerable | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 21.0 | Sau cái chết của Lưu Cẩn thì các cơ quan đông xưởng và nội xưởng cũng bị giải tán. [1] |
| viQuAD-01908 | val viquad_answerable | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 22.6 | Hiện tượng nghịch nhiệt ở Hà Nội kéo dài vài ngày sau khi gió mùa đông bắc tràn về và kéo dài cho đến khi gió… |
| viQuAD-02129 | val viquad_answerable | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 23.1 | Khoản ủng hộ lớn nhất trong lịch sử dành cho một trường công tác xã hội ở Hoa Kỳ trị giá 50 triệu USD. Thông … |
| BKAI_RAG-00126 | val bkai | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 21.9 | Barcelona coi Lionel Messi là cầu thủ xuất sắc nhất lịch sử bóng đá. Điều này được xác nhận thông qua thông t… |
| BKAI_RAG-00143 | val bkai | answer | trả lời ✓ | accepted | 2 / 1 | 1 | 0 | 54.6 | Tổng thống Mỹ Đ. Trăm có thể 'rất cứng rắn' với NATO trong cuộc hội nghị thượng đỉnh lần này vì ông cho biết … |
| BKAI_RAG-00339 | val bkai | answer | trả lời ✓ | max_rounds | 2 / 2 | 1 | 2 | 82.4 | Con trai duy nhất của cựu Thủ tướng Thái Lan Thaksin Shinawatra, Panthongtae Shinawatra, đã bị cáo buộc rửa t… |
| BKAI_RAG-00441 | val bkai | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 0 | 34.5 | Để thoát hiểm khi có hỏa hoạn, bạn nên bò cúi thấp người, men dọc chân tường, theo đèn thoát hiểm. Nếu không … |
| BKAI_RAG-00571 | val bkai | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 24.6 | Tàu cá QNa-94097 đã bị phá nước ở phía Đông Bắc của đảo Lý Sơn. Theo tài liệu [1]. |
| BKAI_RAG-00641 | val bkai | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 24.4 | Pakistan vừa tiến hành thử nghiệm thành công loại tên lửa NASR. Thông tin này được ghi trong tài liệu [1]. |
| BKAI_RAG-00659 | val bkai | answer | trả lời ✓ | accepted | 2 / 1 | 1 | 2 | 39.5 | Huyện Ứng Hòa hiện đang gặp phải 7 vụ việc phức tạp trong công tác xây dựng hệ thống chính trị. [2][3] |
| BKAI_RAG-00679 | val bkai | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 0 | 37.1 | Chelsea đã đạt được điểm số này bằng cách thắng trận đấu với Atletico Madrid với tỷ số 1-0. Trận đấu này diễn… |
| BKAI_RAG-00792 | val bkai | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 2 | 25.6 | Do các nhà máy thủy điện xả lũ vào ban đêm gây ngập lụt một số bản và hoa màu của người dân nên phần lớn cán … |
| BKAI_RAG-00887 | val bkai | ? | trả lời | accepted | 1 / 0 | – | 1 | 21.1 | Vụ tai nạn xảy ra tại thành phố Johannesburg, Nam Phi. Vụ tai nạn xảy ra vào khoảng 23h tối 2/12 (giờ địa phư… |
| LegalRAG-00049 | val legal | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 18.6 | Thẩm phán có nhiệm kỳ đầu là 05 năm [1]. Nếu được bổ nhiệm lại hoặc chuyển sang ngạch khác thì nhiệm kỳ tiếp … |
| LegalRAG-00213 | val legal | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 33.7 | Hành khách đe dọa, xâm phạm sức khỏe của người khác đi trên xe bị phạt tiền từ 2.000.000 đồng đến 3.000.000 đ… |
| LegalRAG-00435 | val legal | answer | trả lời ✓ | accepted | 1 / 0 | 3 | 3 | 43.8 | Để được cấp giấy phép thành lập và hoạt động của công ty đầu tư chứng khoán, cổ đông cần đáp ứng các điều kiệ… |
| LegalRAG-01149 | val legal | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 0 | 27.4 | Chứng từ chứng nhận xuất xứ hàng hóa theo GSP phải có thông tin về mã số REX, thương nhân, hàng hóa và nội du… |
| LegalRAG-01880 | val legal | answer | trả lời ✓ | max_rounds | 2 / 2 | 3 | 1 | 68.3 | Tổng hợp từ tài liệu [1], tổ chức thu phí bảo vệ môi trường đối với nước thải bao gồm: Sở Tài nguyên và Môi t… |
| LegalRAG-01996 | val legal | ? | trả lời | accepted | 1 / 0 | – | 2 | 32.7 | Thay đổi thời hạn thực hiện dự án phải điều chỉnh Giấy chứng nhận đăng ký đầu tư. Theo tài liệu [1][2], khi đ… |
| LegalRAG-02419 | val legal | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 30.1 | Người có quyền tố cáo hành vi vi phạm của cán bộ, chiến sĩ Công an khi thực hiện nhiệm vụ là cá nhân có thẩm … |
| LegalRAG-02922 | val legal | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 37.9 | Người phụ trách kỹ thuật của đề án, dự án điều tra cơ bản tài nguyên nước, tư vấn lập quy hoạch tài nguyên nư… |
| LegalRAG-03028 | val legal | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 0 | 32.9 | [Tài liệu 1] Tổ chức quan trắc môi trường không tham gia khóa huấn luyện cập nhật kiến thức về chính sách phá… |
| LegalRAG-03062 | val legal | ? | trả lời | accepted | 1 / 0 | – | 2 | 39.8 | Báo cáo chậm đến 15 ngày hoặc không đúng theo yêu cầu của cơ quan nhà nước có thẩm quyền về bưu chính bị phạt… |
| expert-00212 | val expert | answer | từ chối ✗ | no_change | 1 / 0 | 1 | 0 | 25.9 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| expert-00289 | val expert | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 0 | 29.8 | Giả thuyết Out of Africa đề cập đến nguồn gốc của con người hiện đại từ Châu Phi, với một nhóm Homo sapiens d… |
| expert-00362 | val expert | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 0 | 32.2 | Có những lập luận ủng hộ và phản đối việc đưa ra thỏa thuận ràng buộc đối với tất cả các bên. Thỏa thuận Pari… |
| expert-00385 | val expert | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 17.3 | Các loại camera lùi khác nhau có thể có cách giao tiếp khác nhau với bộ điều khiển động cơ và cảm biến đỗ xe … |
| expert-00972 | val expert | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 2 | 19.8 | Bạn có thể lấy các giao thức chi tiết để phân tích microRNA ở [1] và [2]. Trong tài liệu [1], các nhà nghiên … |
| expert-01122 | val expert | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 14.2 | Độc thoại [1] |
| expert-01263 | val expert | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 0 | 17.8 | Loại khoai tây tốt nhất cho khoai tây chiên là khoai tây Russet (còn gọi là khoai tây Idaho) do có hàm lượng … |
| expert-01387 | val expert | answer | trả lời ✓ | no_change | 1 / 0 | 3 | 1 | 48.2 | Theo tài liệu [1], khi khách hàng bên ngoài yêu cầu bạn dịch bản dịch cho một khách hàng đối thủ, hãy tiến hà… |
| expert-01465 | val expert | answer | trả lời ✓ | max_rounds | 2 / 2 | 1 | 1 | 64.7 | Theo tài liệu [1], cách xử lý tốt nhất đối với bé gái 7 tuổi mắc bệnh viêm họng hạt, theo Centor Criteria do … |
| expert-01694 | val expert | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 4 | 22.9 | Bác sĩ cần đảm bảo an toàn cho bản thân và khu vực xung quanh trước tiên [1]. Nếu người bệnh không phản ứng, … |

## Run `m4-gate-on` (ngữ cảnh: retriever)

60 câu, config `0f0edc49db0d`, 1 phiên chạy (run_id: m4-20261221-235408-abee).

| Chỉ số | Giá trị |
|---|---|
| status | ok 60 |
| stop_reason | accepted 33, unanswerable 19, no_change 4, max_rounds 3, refused 1 |
| Latency end-to-end TB / trung vị / max (s) | 31.7 / 27.9 / 117.2 |
| Lần gọi LLM mỗi câu TB / trung vị / max | 3.9 / 4.0 / 7.0 |
| Prompt token mỗi câu TB / trung vị / max | 4319 / 4010 / 11720 |
| Output token mỗi câu TB / trung vị / max | 295 / 242 / 1429 |
| Số vòng Critic (num_rounds) | 1 35, 0 19, 2 6 |
| Số bản sửa của Editor | 0 53, 1 4, 2 3 |
| Bản cuối được Critic chấp nhận | 52/60 |
| Lần sửa vẫn giữ câu bị gắn lỗi (tổng) | 2 trên 10 bản sửa |
| Từ chối | 27/60 |
| Đúng hướng (trả lời/từ chối) | 39/57 |
| Gold có trong ngữ cảnh (câu có gold) | 37/40 |
| Câu trả lời (không từ chối) có trích dẫn | 24/33 |
| Trích dẫn có gold (trả lời, có trích dẫn, có gold) | 16/20 |
| Planner tách > 1 truy vấn | 4/60 |
| Cảnh báo | – |

Latency theo bước, tính trên các câu có chạy bước đó (TB / trung vị / max, giây; Critic/Editor cộng mọi vòng của một câu):

| Bước | Số câu | Latency |
|---|---:|---:|
| planner | 60 | 4.47 / 4.12 / 9.07 |
| retriever | 60 | 0.27 / 0.23 / 0.93 |
| writer | 60 | 6.82 / 6.65 / 13.41 |
| answerability | 52 | 10.91 / 10.71 / 20.06 |
| critic | 41 | 12.52 / 9.91 / 57.69 |
| editor | 10 | 12.48 / 10.82 / 29.32 |

Theo nhóm:

| Nhóm | n | Từ chối | Đúng hướng | Gold trong ngữ cảnh | Trích gold | Vòng TB | Latency TB (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| val viquad_unanswerable | 20 | 14/20 | 14/20 | – | – | 0.8 | 25.2 |
| val viquad_answerable | 10 | 3/10 | 7/10 | 10/10 | 4/4 | 0.8 | 30.6 |
| val bkai | 10 | 4/10 | 6/9 | 9/10 | 6/6 | 0.8 | 40.2 |
| val legal | 10 | 1/10 | 7/8 | 8/10 | 4/7 | 1.0 | 41.3 |
| val expert | 10 | 5/10 | 5/10 | 10/10 | 2/3 | 0.6 | 27.4 |

Từng câu:

| Câu | Nhóm | Kỳ vọng | Kết quả | stop_reason | Vòng / sửa | Gold @ | Trích | Latency (s) | Câu trả lời (rút gọn) |
|---|---|---|---|---|---|---|---|---:|---|
| viQuAD-00129 | val viquad_unanswerable | refuse | từ chối ✓ | accepted | 1 / 0 | – | 0 | 9.0 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-00233 | val viquad_unanswerable | refuse | từ chối ✓ | accepted | 1 / 0 | – | 0 | 9.0 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-00239 | val viquad_unanswerable | refuse | từ chối ✓ | unanswerable | 0 / 0 | – | 0 | 19.5 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-00263 | val viquad_unanswerable | refuse | trả lời ✗ | accepted | 1 / 0 | – | 0 | 32.2 | Cholesterol ester được cholesterol ester transfer protein mang từ LDL sang VLDL, LDL và một phần nhỏ hơn sang… |
| viQuAD-00332 | val viquad_unanswerable | refuse | từ chối ✓ | accepted | 1 / 0 | – | 0 | 18.6 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-00862 | val viquad_unanswerable | refuse | trả lời ✗ | accepted | 1 / 0 | – | 0 | 43.5 | Cách mạng cộng sản và cách mạng vô sản phải có hành động là tạo ra một hệ thống chăm sóc sức khỏe miễn phí và… |
| viQuAD-00898 | val viquad_unanswerable | refuse | từ chối ✓ | accepted | 1 / 0 | – | 0 | 14.1 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-00982 | val viquad_unanswerable | refuse | trả lời ✗ | accepted | 2 / 1 | – | 1 | 42.7 | Tập hợp thực dụng không thể sử dụng hệ thống-ZF để chứng minh nó không có mâu thuẫn, theo tài liệu [1]. |
| viQuAD-01167 | val viquad_unanswerable | refuse | từ chối ✓ | unanswerable | 0 / 0 | – | 0 | 16.3 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-01179 | val viquad_unanswerable | refuse | từ chối ✓ | unanswerable | 0 / 0 | – | 0 | 22.5 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-01339 | val viquad_unanswerable | refuse | từ chối ✓ | refused | 1 / 1 | – | 0 | 43.4 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-01538 | val viquad_unanswerable | refuse | từ chối ✓ | accepted | 1 / 0 | – | 0 | 9.7 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-01634 | val viquad_unanswerable | refuse | từ chối ✓ | accepted | 1 / 0 | – | 0 | 17.4 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-01935 | val viquad_unanswerable | refuse | trả lời ✗ | no_change | 2 / 1 | – | 1 | 55.7 | Tên gọi quốc gia Anh xuất phát từ tiếng Anglo-Saxon, được người Anglo-Saxon mang đến Anh vào thế kỷ thứ V. Ti… |
| viQuAD-02107 | val viquad_unanswerable | refuse | từ chối ✓ | unanswerable | 0 / 0 | – | 0 | 17.2 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-02115 | val viquad_unanswerable | refuse | trả lời ✗ | no_change | 1 / 0 | – | 1 | 44.8 | Chương trình đại học đầu tiên của đại học Cambridge tham khảo mô hình viện đại học Anh. Theo tài liệu [1], mô… |
| viQuAD-02117 | val viquad_unanswerable | refuse | từ chối ✓ | unanswerable | 0 / 0 | – | 0 | 18.1 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-02213 | val viquad_unanswerable | refuse | từ chối ✓ | unanswerable | 0 / 0 | – | 0 | 20.2 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-02229 | val viquad_unanswerable | refuse | từ chối ✓ | unanswerable | 0 / 0 | – | 0 | 17.7 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-02260 | val viquad_unanswerable | refuse | trả lời ✗ | accepted | 1 / 0 | – | 1 | 32.1 | Nguồn nước ở Đồng Tháp Mười được sử dụng cho mục đích sinh hoạt đô thị và nông thôn, chưa đưa vào dùng cho cô… |
| viQuAD-00347 | val viquad_answerable | answer | trả lời ✓ | accepted | 1 / 0 | 4 | 0 | 27.1 | Việc xâm lược Cuba đã được lên kế hoạch bởi những người Cuba lưu vong tại Florida. |
| viQuAD-00977 | val viquad_answerable | answer | từ chối ✗ | unanswerable | 0 / 0 | 1 | 0 | 19.6 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-01046 | val viquad_answerable | answer | từ chối ✗ | unanswerable | 0 / 0 | 1 | 0 | 14.6 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-01051 | val viquad_answerable | answer | trả lời ✓ | max_rounds | 2 / 2 | 2 | 0 | 46.2 | Để trở thành đảng viên đảng Quốc dân Đại hội, người cần đóng một lệ phí trên danh nghĩa và trở thành thành vi… |
| viQuAD-01269 | val viquad_answerable | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 32.8 | Điều làm nên sự khác biệt giữa nhu yếu nhập thế và nhu yếu xuất thế là nhu yếu xuất thế thể hiện tính chủ độn… |
| viQuAD-01276 | val viquad_answerable | answer | trả lời ✓ | accepted | 1 / 0 | 3 | 0 | 45.6 | Nhu yếu phát triển tồn tại trong cơ thể sống để đáp ứng những nhu yếu mang tính phức tạp, kết hợp giữa nhu yế… |
| viQuAD-01281 | val viquad_answerable | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 31.9 | Khát khát khao tìm hiểu thế giới của con người là đặc trưng của nhu yếu thứ hai. Theo tài liệu [1], nhu yếu t… |
| viQuAD-01300 | val viquad_answerable | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 25.8 | Sau cái chết của Lưu Cẩn thì các cơ quan đông xưởng và nội xưởng cũng bị giải tán. [1] |
| viQuAD-01908 | val viquad_answerable | answer | từ chối ✗ | unanswerable | 0 / 0 | 1 | 0 | 17.5 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| viQuAD-02129 | val viquad_answerable | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 45.1 | Khoản ủng hộ lớn nhất trong lịch sử dành cho một trường công tác xã hội ở Hoa Kỳ trị giá 50 triệu USD. Thông … |
| BKAI_RAG-00126 | val bkai | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 27.7 | Barcelona coi Lionel Messi là cầu thủ xuất sắc nhất lịch sử bóng đá. Điều này được xác nhận thông qua thông t… |
| BKAI_RAG-00143 | val bkai | answer | từ chối ✗ | unanswerable | 0 / 0 | 1 | 0 | 33.6 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| BKAI_RAG-00339 | val bkai | answer | trả lời ✓ | max_rounds | 2 / 2 | 1 | 2 | 117.2 | Con trai duy nhất của cựu Thủ tướng Thái Lan Thaksin Shinawatra, Panthongtae Shinawatra, đã bị cáo buộc rửa t… |
| BKAI_RAG-00441 | val bkai | answer | từ chối ✗ | unanswerable | 0 / 0 | 1 | 0 | 25.6 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| BKAI_RAG-00571 | val bkai | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 26.8 | Tàu cá QNa-94097 đã bị phá nước ở phía Đông Bắc của đảo Lý Sơn. Theo tài liệu [1]. |
| BKAI_RAG-00641 | val bkai | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 27.5 | Pakistan vừa tiến hành thử nghiệm thành công loại tên lửa NASR. Thông tin này được ghi trong tài liệu [1]. |
| BKAI_RAG-00659 | val bkai | answer | trả lời ✓ | accepted | 2 / 1 | 1 | 2 | 57.8 | Huyện Ứng Hòa hiện đang gặp phải 7 vụ việc phức tạp trong công tác xây dựng hệ thống chính trị. [2][3] |
| BKAI_RAG-00679 | val bkai | answer | từ chối ✗ | unanswerable | 0 / 0 | 1 | 0 | 29.5 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| BKAI_RAG-00792 | val bkai | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 2 | 35.9 | Do các nhà máy thủy điện xả lũ vào ban đêm gây ngập lụt một số bản và hoa màu của người dân nên phần lớn cán … |
| BKAI_RAG-00887 | val bkai | ? | từ chối | unanswerable | 0 / 0 | – | 0 | 20.7 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| LegalRAG-00049 | val legal | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 33.2 | Thẩm phán có nhiệm kỳ đầu là 05 năm [1]. Nếu được bổ nhiệm lại hoặc chuyển sang ngạch khác thì nhiệm kỳ tiếp … |
| LegalRAG-00213 | val legal | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 45.5 | Hành khách đe dọa, xâm phạm sức khỏe của người khác đi trên xe bị phạt tiền từ 2.000.000 đồng đến 3.000.000 đ… |
| LegalRAG-00435 | val legal | answer | từ chối ✗ | unanswerable | 0 / 0 | 3 | 0 | 34.9 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| LegalRAG-01149 | val legal | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 0 | 32.4 | Chứng từ chứng nhận xuất xứ hàng hóa theo GSP phải có thông tin về mã số REX, thương nhân, hàng hóa và nội du… |
| LegalRAG-01880 | val legal | answer | trả lời ✓ | max_rounds | 2 / 2 | 3 | 1 | 68.8 | Tổng hợp từ tài liệu [1], tổ chức thu phí bảo vệ môi trường đối với nước thải bao gồm: Sở Tài nguyên và Môi t… |
| LegalRAG-01996 | val legal | ? | trả lời | accepted | 1 / 0 | – | 2 | 34.3 | Thay đổi thời hạn thực hiện dự án phải điều chỉnh Giấy chứng nhận đăng ký đầu tư. Theo tài liệu [1][2], khi đ… |
| LegalRAG-02419 | val legal | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 41.0 | Người có quyền tố cáo hành vi vi phạm của cán bộ, chiến sĩ Công an khi thực hiện nhiệm vụ là cá nhân có thẩm … |
| LegalRAG-02922 | val legal | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 50.5 | Người phụ trách kỹ thuật của đề án, dự án điều tra cơ bản tài nguyên nước, tư vấn lập quy hoạch tài nguyên nư… |
| LegalRAG-03028 | val legal | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 0 | 33.0 | [Tài liệu 1] Tổ chức quan trắc môi trường không tham gia khóa huấn luyện cập nhật kiến thức về chính sách phá… |
| LegalRAG-03062 | val legal | ? | trả lời | accepted | 1 / 0 | – | 2 | 39.6 | Báo cáo chậm đến 15 ngày hoặc không đúng theo yêu cầu của cơ quan nhà nước có thẩm quyền về bưu chính bị phạt… |
| expert-00212 | val expert | answer | từ chối ✗ | no_change | 1 / 0 | 1 | 0 | 23.3 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| expert-00289 | val expert | answer | từ chối ✗ | unanswerable | 0 / 0 | 1 | 0 | 17.5 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| expert-00362 | val expert | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 0 | 42.7 | Có những lập luận ủng hộ và phản đối việc đưa ra thỏa thuận ràng buộc đối với tất cả các bên. Thỏa thuận Pari… |
| expert-00385 | val expert | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 1 | 23.2 | Các loại camera lùi khác nhau có thể có cách giao tiếp khác nhau với bộ điều khiển động cơ và cảm biến đỗ xe … |
| expert-00972 | val expert | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 2 | 28.0 | Bạn có thể lấy các giao thức chi tiết để phân tích microRNA ở [1] và [2]. Trong tài liệu [1], các nhà nghiên … |
| expert-01122 | val expert | answer | từ chối ✗ | unanswerable | 0 / 0 | 1 | 0 | 13.1 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| expert-01263 | val expert | answer | trả lời ✓ | accepted | 1 / 0 | 1 | 0 | 26.7 | Loại khoai tây tốt nhất cho khoai tây chiên là khoai tây Russet (còn gọi là khoai tây Idaho) do có hàm lượng … |
| expert-01387 | val expert | answer | trả lời ✓ | no_change | 1 / 0 | 3 | 1 | 62.6 | Theo tài liệu [1], khi khách hàng bên ngoài yêu cầu bạn dịch bản dịch cho một khách hàng đối thủ, hãy tiến hà… |
| expert-01465 | val expert | answer | từ chối ✗ | unanswerable | 0 / 0 | 1 | 0 | 20.6 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |
| expert-01694 | val expert | answer | từ chối ✗ | unanswerable | 0 / 0 | 1 | 0 | 16.7 | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. |

## Cổng "trả lời được không": `m4-gate-off` (tắt) so với `m4-gate-on` (bật)

60 câu chung. Latency TB 28.9 → 31.7 s/câu; lời gọi LLM TB 3.52 → 3.88.

| Kỳ vọng | n | Từ chối (tắt → bật) | Đúng hướng (tắt → bật) | Cổng chạy | Cổng chặn |
|---|---:|---:|---:|---:|---:|
| từ chối (không trả lời được) | 20 | 9/20 → 14/20 | 9/20 → 14/20 | 13 | 7 |
| trả lời (gold có trong ngữ cảnh) | 37 | 1/37 → 12/37 | 36/37 → 25/37 | 36 | 11 |
| không tính (gold không được truy xuất) | 3 | 0/3 → 1/3 | – → – | 3 | 1 |

Theo nhóm:

| Nhóm | n | Đúng hướng (tắt → bật) | Cổng chạy | Cổng chặn | Cổng không đọc được |
|---|---:|---:|---:|---:|---:|
| val viquad_unanswerable | 20 | 9/20 → 14/20 | 13 | 7 | 0 |
| val viquad_answerable | 10 | 10/10 → 7/10 | 10 | 3 | 0 |
| val bkai | 10 | 9/9 → 6/9 | 10 | 4 | 0 |
| val legal | 10 | 8/8 → 7/8 | 10 | 1 | 0 |
| val expert | 10 | 9/10 → 5/10 | 9 | 4 | 0 |

Cổng chạy 52 lần (chỉ khi bản nháp Writer là câu trả lời); model nói có câu trả lời nhưng đoạn trích không khớp nguyên văn (vẫn cho qua): 2.

Câu cổng không chặn: giống hệt nhau giữa hai lần chạy (bản nháp, loại lỗi Critic, bản cuối) **39/41** (tái lập ở temperature 0).

Câu đổi kết quả:

| Câu | Nhóm | Kỳ vọng | Tắt → bật | Nguyên nhân | Bản nháp Writer (rút gọn) |
|---|---|---|---|---|---|
| viQuAD-01167 | val viquad_unanswerable | refuse | trả lời ✗ → từ chối ✓ | cổng chặn | Đồng bằng sông Cửu Long có độ cao so với mặt biển vào khoảng 5 mét. |
| viQuAD-02107 | val viquad_unanswerable | refuse | trả lời ✗ → từ chối ✓ | cổng chặn | Trường phái nghiên cứu tôn giáo Chicago của Viện Đại học Chicago được chứng minh là thuyế… |
| viQuAD-02117 | val viquad_unanswerable | refuse | trả lời ✗ → từ chối ✓ | cổng chặn | Học viên tốt nghiệp loại xuất sắc được đề đạt nguyện vọng công tác, được xem xét miễn thi… |
| viQuAD-02213 | val viquad_unanswerable | refuse | trả lời ✗ → từ chối ✓ | cổng chặn | Tầng lớp quý tộc trong Đế quốc La Mã Thần Thánh được phân thành ba lớp riêng biệt: những … |
| viQuAD-02229 | val viquad_unanswerable | refuse | trả lời ✗ → từ chối ✓ | cổng chặn | 12 lãnh thổ hiện nay từng là quốc gia của Ottoman. Theo tài liệu [1], gần 30 quốc gia hiệ… |
| viQuAD-00977 | val viquad_answerable | answer | trả lời ✓ → từ chối ✗ | cổng chặn | Hệ quả của việc đưa ra những khám phá Gödel là mở rộng hiểu biết về giới hạn của lý thuyế… |
| viQuAD-01046 | val viquad_answerable | answer | trả lời ✓ → từ chối ✗ | cổng chặn | Đế quốc Ba Tư hùng mạnh do Hoàng đế Cyrus Đại Đế và Hoàng đế Cambyses II tạo nên. |
| viQuAD-01908 | val viquad_answerable | answer | trả lời ✓ → từ chối ✗ | cổng chặn | Hiện tượng nghịch nhiệt ở Hà Nội kéo dài vài ngày sau khi gió mùa đông bắc tràn về và kéo… |
| BKAI_RAG-00143 | val bkai | answer | trả lời ✓ → từ chối ✗ | cổng chặn | Tổng thống Mỹ Đ. Trăm có thể 'rất cứng rắn' với NATO trong cuộc hội nghị thượng đỉnh lần … |
| BKAI_RAG-00441 | val bkai | answer | trả lời ✓ → từ chối ✗ | cổng chặn | Để thoát hiểm khi có hỏa hoạn, bạn nên bò cúi thấp người, men dọc chân tường, theo đèn th… |
| BKAI_RAG-00679 | val bkai | answer | trả lời ✓ → từ chối ✗ | cổng chặn | Chelsea đã đạt được điểm số này bằng cách thắng trận đấu với Atletico Madrid với tỷ số 1-… |
| BKAI_RAG-00887 | val bkai | ? | trả lời → từ chối | cổng chặn | Vụ tai nạn xảy ra tại thành phố Johannesburg, Nam Phi. Vụ tai nạn xảy ra vào khoảng 23h t… |
| LegalRAG-00435 | val legal | answer | trả lời ✓ → từ chối ✗ | cổng chặn | Để được cấp giấy phép thành lập và hoạt động của công ty đầu tư chứng khoán, cổ đông cần … |
| expert-00289 | val expert | answer | trả lời ✓ → từ chối ✗ | cổng chặn | Giả thuyết Out of Africa đề cập đến nguồn gốc của con người hiện đại từ Châu Phi, với một… |
| expert-01122 | val expert | answer | trả lời ✓ → từ chối ✗ | cổng chặn | Độc thoại [1] |
| expert-01465 | val expert | answer | trả lời ✓ → từ chối ✗ | cổng chặn | Theo tài liệu [1], cách xử lý tốt nhất đối với bé gái 7 tuổi mắc bệnh viêm họng hạt, theo… |
| expert-01694 | val expert | answer | trả lời ✓ → từ chối ✗ | cổng chặn | Bác sĩ cần đảm bảo an toàn cho bản thân và khu vực xung quanh trước tiên [1]. Nếu người b… |

## Tái lập: `m4-t0-given` so với `m4-t0-given-rerun`

Cùng input, config `ae2564bd189d` / `ae2564bd189d`, seed 42. Giống hệt (mọi bản nháp, loại lỗi Critic, bản cuối): **8/9** câu.

| Câu | Lệch đầu tiên ở | stop_reason | Kết quả |
|---|---|---|---|
| viQuAD-02200 | Writer | refused → accepted | từ chối → trả lời |


<!-- nhận xét viết tay -->
## Nhận xét (viết tay, 2026-12-22)

**Kết luận: để cổng tắt** (mặc định `pipeline.answerability_check: false`). Code giữ lại làm công tắc ablation.

1. **Cổng chặn được câu bịa, nhưng chặn nhầm nhiều hơn.** Ở 20 câu không trả lời được, cổng chạy 13 lần (các câu
   Writer trả lời) và chặn 7 → đúng hướng 9/20 → 14/20. Ở 37 câu trả lời được (gold có trong ngữ cảnh), cổng chặn
   11 → 36/37 → 25/37. Tổng đúng hướng 45/57 → 39/57. Chặn nhầm ở mọi bộ con: expert 4/10, BKAI 3/9, viQuAD 3/10,
   LegalRAG 1/8; 10/11 câu có gold ở hạng 1.
2. **Kết luận của model mâu thuẫn với chính đoạn nó trích.** Ở 5/11 câu chặn nhầm, model trích đúng đoạn chứa đáp án
   (có thật trong tài liệu) mà vẫn đặt `answer_found = false`, ví dụ BKAI_RAG-00441 trích "Bò cúi thấp người, men
   dọc chân tường, theo đèn thoát hiểm" cho câu hỏi cách thoát hiểm. 6/11 câu còn lại trích rỗng. Ở 7 câu chặn
   đúng, 6 câu trích rỗng. Nếu chỉ chặn khi đoạn trích rỗng thì vẫn chặn nhầm 6 câu, gần như hoà; quy tắc đó lại
   rút ra từ chính bộ này nên không dùng.
3. **Cổng cho qua 6/13 câu bịa**, lần nào cũng kèm một đoạn trích có thật trong tài liệu: câu đối kháng có câu gần
   giống trong tài liệu nên model coi là đáp án (lỗi 7.9.2). Chế độ refusal ở 3/3 câu M3 (7.9.2) không lặp lại được trên ngữ cảnh truy xuất.
4. **Chi phí**: mỗi lần cổng chạy 10,9 s (prompt chứa đủ 5 chunk), latency TB 28,9 → 31,7 s/câu. Ở các câu cổng
   chặn thì bỏ được vòng sửa, nên tổng thời gian tăng ít hơn chi phí của cổng.
5. **Đường cơ sở ở temperature 0 (`m4-gate-off`)** tốt hơn mẫu chạy thử: tự từ chối 9/20 câu không trả lời được
   (chạy thử: 0/5), không từ chối thừa câu viQuAD/BKAI/LegalRAG nào, expert 1/10. Vòng sửa chạy nhiều hơn chạy thử
   (2 vòng ở 10/60 câu, 4 câu hết `max_rounds`), nên latency TB 28,9 s (chạy thử: 20,4 s).
6. **Tái lập ở temperature 0**: câu không bị cổng can thiệp giống hệt giữa hai lượt 39/41; 2 câu lệch ở Writer
   (viQuAD-01634, 01269) nhưng kết quả trả lời/từ chối không đổi. 9 ví dụ M3: 8/9, đúng câu viQuAD-02200 như ở
   temperature 0,2 (mục 8.12 của design-decisions).
