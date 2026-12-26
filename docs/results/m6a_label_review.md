# M6a — Kiểm tay nhãn bộ dev

Sinh bởi `scripts/m6_build_eval_set.py`: split `val` của `sailor2/Vietnamese_RAG`, seed 42, fingerprint `ac2003d9a5402e97…`. Bộ câu đầy đủ: `docs/results/m6a_dev_set.json`. Quy tắc chọn: `src/eval/eval_set.py`; cách kiểm và lý do loại: `src/eval/review.py`; quyết định: `docs/design-decisions.md` mục 11.1.

Kiểm tay làm trước khi chạy bất kỳ model nào trên dev. Câu bị loại thì câu kế tiếp theo thứ tự xáo được xét thay, nên việc loại tay không đổi thứ tự của các câu khác.

## 1. Số câu theo loại con

| Nhóm | Loại con | Ứng viên | Đoạn gốc khác nhau | Loại tay (khi duyệt) | Bỏ vì trùng đoạn | Chọn | Chế độ |
|---|---|---:|---:|---:|---:|---:|---|
| từ chối khi thiếu thông tin | `refusal_adversarial` | 69 | 61 | 16 | 1 | 17 | given, retrieved |
| từ chối khi thiếu thông tin | `refusal_missing` | 107 | 81 | 3 | 6 | 16 | given |
| chống nhiễu | `noise_viquad` | 141 | 105 | 4 | 5 | 12 | given, retrieved, closedbook |
| chống nhiễu | `noise_bkai` | 64 | 64 | 0 | 0 | 11 | given, retrieved, closedbook |
| chống nhiễu | `noise_legal` | 82 | 60 | 4 | 1 | 11 | given, retrieved, closedbook |
| tích hợp nhiều tài liệu | `integration_expert` | 84 | 84 | 12 | 0 | 33 | given, retrieved, closedbook |

Tổng: 100 câu (chống nhiễu 34, từ chối khi thiếu thông tin 33, tích hợp nhiều tài liệu 33).

## 2. Câu bị loại khi kiểm tay (56)

| Câu | Lý do |
|---|---|
| LegalRAG-01131 | đoạn gold nói về hành khách trên xe khách, không nói về chống người thi hành công vụ |
| LegalRAG-01231 | đoạn gold liệt kê các loại hóa đơn, không có định nghĩa hóa đơn có mã của cơ quan thuế |
| LegalRAG-01313 | đoạn gold nói về bảo hiểm xã hội của người lao động nước ngoài, không nói về trục xuất |
| LegalRAG-02599 | đoạn gold nói về xử phạt trong giáo dục, không nói về rừng sản xuất |
| expert-00206 | claim là lời dẫn ('Dưới đây là tóm tắt ngắn gọn...') |
| expert-00308 | hai claim trùng ý nhau, có lời dẫn 'Theo kết quả tìm kiếm của tôi' |
| expert-00355 | claim không trả lời câu hỏi (axit hay bazơ), có lời dẫn 'Theo kết quả tìm kiếm' |
| expert-00380 | claim là lời dẫn ('Có một số bước bạn có thể thực hiện ... chẳng hạn như') |
| expert-00385 | claim không trả lời câu hỏi (cách giao tiếp với bộ điều khiển động cơ và cảm biến), chỉ giới thiệu camera lùi |
| expert-00527 | claim là lời dẫn ('Dưới đây là một số cân nhắc chính...') |
| expert-00599 | claim là lời dẫn ('hãy làm theo các bước sau') |
| expert-00893 | 3/4 claim dẫn 'Passage ID' của hệ thống gốc |
| expert-00939 | claim dẫn 'Đoạn ID' của hệ thống gốc và lẫn câu 'Không có nguồn' |
| expert-01000 | claim là mảnh câu bị cắt ('một kỹ thuật là bản chất của học máy theo.') |
| expert-01122 | câu hỏi hỏng do dịch ('độc thoại hay độc thoại'), claim cũng không phân biệt được hai khái niệm |
| expert-01438 | claim là lời dẫn cho đoạn mã đã bị cắt ('Đây là cách triển khai đơn giản bằng cách sử dụng HTML và CSS') |
| viQuAD-00119 | phân vân: đoạn văn có tỉ lệ bị đe doạ của lưỡng cư, thú và chim, suy ra được nhóm thấp nhất (chim) |
| viQuAD-00243 | câu hỏi hỏng: đảo vai rối nghĩa ('các đế quốc đưa ra chính sách viện trợ Mỹ') |
| viQuAD-00382 | phân vân: 'xử lý hệ thống nhà thông minh' ghép từ hai ý của đoạn văn, ICT trong đoạn có gồm quản lý tòa nhà thông minh |
| viQuAD-00455 | đối kháng gượng: đoạn văn ghi 11 ngày sau 16/2/2015 Trump tuyên bố 'chưa sẵn sàng' ký hợp đồng mùa nữa |
| viQuAD-00499 | phân vân: các đoạn khác cùng bài nói về dương cầm (nhạc cụ phím, búa gõ vào dây), đủ để trả lời một phần |
| viQuAD-00533 | phân vân: 'diễn tập' và 'tập kích' dễ đọc là dùng nhầm từ, đoạn văn nêu đúng vụ Cádiz |
| viQuAD-00593 | câu hỏi hỏng: đảo trật tự từ, không rõ hỏi gì |
| viQuAD-00625 | phân vân: 'thuận tiện gì cho cây cỏ' không rõ hỏi lợi ích cho cỏ hay về mặt cỏ |
| viQuAD-00642 | phân vân: 'ông' không rõ là ai khi không có ngữ cảnh; 'hợp tác' gần với 'tiếp xúc nhiều lần' |
| viQuAD-00862 | câu hỏi hỏng: đảo ý của một câu điều kiện, không rõ hỏi gì |
| viQuAD-00885 | đối kháng gượng: đoạn văn nói suy thoái tác động đáng kể tới công ty nhỏ và khởi nghiệp |
| viQuAD-00982 | đối kháng gượng: đoạn văn nói sự không mâu thuẫn không chứng minh được cho toàn bộ hệ thống ZF |
| viQuAD-01012 | câu hỏi hỏng: 'Chúng' không rõ là ai khi không có ngữ cảnh |
| viQuAD-01040 | đối kháng gượng: 'Danh tiếng của nước Nga vang xa trong cuộc Chiến tranh Bảy năm' trả lời được câu hỏi |
| viQuAD-01167 | đối kháng gượng: hỏi độ cao của đồng bằng so với mặt biển, đoạn văn ghi khoảng 5 mét |
| viQuAD-01169 | tham chiếu sai: Hoa Kỳ công nhận biên giới khi Liên Xô giải tán, Hiệp ước Molotov-Ribbentrop chỉ là mốc của đường biên giới |
| viQuAD-01329 | đối kháng gượng: đoạn văn nêu đúng nhược điểm là tiêu hao nhiều điện năng |
| viQuAD-01414 | đối kháng gượng: đoạn văn ghi vương triều Capet đã chọn Orléans |
| viQuAD-01514 | phân vân: đoạn còn lại dẫn câu kinh gọi Qur'an là 'Dhikr', suy ra được một từ đồng nghĩa |
| viQuAD-01622 | câu hỏi hỏng: 'sự che khuất đa quốc gia' ghép từ hai ý không liên quan |
| viQuAD-01628 | phân vân: 'vật thể già' là lỗi gõ, đoạn văn có nêu hai vật thể cùng quay với Sao Kim |
| viQuAD-01634 | câu hỏi hỏng: 'Quay kim đồng hồ là gì?' không rõ hỏi gì |
| viQuAD-01673 | thiếu tài liệu gượng: đoạn còn lại nêu các thuộc tính toàn năng, toàn tri của Thiên Chúa |
| viQuAD-01685 | đối kháng gượng: 'được hấp thụ từ đâu' gần như diễn đạt lại 'được tạo ra từ' |
| viQuAD-01770 | phân vân: 'sống trên các loài ăn cỏ' dễ đọc nhầm với 'sống trên cây cỏ', phần còn lại khớp đoạn văn |
| viQuAD-01781 | đối kháng gượng: 'chiếm đại đa số' gần nghĩa với 'nhóm thống trị trong giới thực vật' |
| viQuAD-01929 | đối kháng gượng: đoạn văn nêu đúng nguồn để nhóm uy quyền hoạt động (đóng góp của thành viên) |
| viQuAD-02028 | câu hỏi hỏng: đảo vai rối nghĩa ('thế giới cần làm gì ... được Việt Nam công nhận') |
| viQuAD-02087 | câu hỏi không nêu tỉnh nào (Điện Biên), không trả lời được khi không có ngữ cảnh cho sẵn |
| viQuAD-02107 | đối kháng gượng: 'được chứng minh là' gần như diễn đạt lại 'được biết đến với tên' |
| viQuAD-02117 | đối kháng gượng: 'danh hiệu xuất sắc' gần như diễn đạt lại 'danh hiệu danh dự' |
| viQuAD-02135 | thiếu tài liệu gượng: đoạn còn lại cho biết Làng Greenwich thuộc thành phố New York |
| viQuAD-02193 | câu hỏi hỏng: đảo trật tự từ ('Hoàng đế khải hoàn lại tổ chức lễ diễu binh Tiberius') |
| viQuAD-02211 | câu hỏi không nêu đế quốc nào, và tham chiếu không trả lời về nguồn gốc |
| viQuAD-02213 | câu hỏi hỏng: tiền đề ghép từ hai câu phủ định của đoạn văn |
| viQuAD-02229 | đối kháng gượng: chỉ đảo 'quốc gia' và 'lãnh thổ', đoạn văn trả lời được (gần 30) |
| viQuAD-02260 | đối kháng gượng: đoạn văn nêu mục đích dùng nước ngầm là sinh hoạt đô thị và nông thôn |
| viQuAD-02282 | đối kháng gượng: đoạn văn ghi lớp lưỡng cư gồm các động vật 'không có màng ối' |
| viQuAD-02292 | câu hỏi hỏng: 'khí hậu giảm' không rõ nghĩa, người đọc vẫn hiểu là hỏi vùng Asir |
| viQuAD-02306 | phân vân: đoạn văn có nêu tên gọi các loại cà phê ở Việt Nam |

## 3. Danh sách câu

Gold = vị trí đoạn gold trong ngữ cảnh cho sẵn (sau khi xáo); token = ước lượng của ngữ cảnh đó.

| # | Câu | Loại con | Câu hỏi | Đáp án / ý chính | Gold | Token |
|---:|---|---|---|---|---|---:|
| 1 | viQuAD-00011 | `refusal_adversarial` | Những nguyên lí khác được chứng minh bởi Hermann Minkowski và sau đó được giả thuyết là nguyên lý gì? | (đáp án gần đúng, sai) tương đương và nguyên lý bất biến đoạn nhiệt của số lượng tử | — | 1124 |
| 2 | viQuAD-00043 | `refusal_adversarial` | Đoạn trung du của sông Stanovoy có gì đặc biệt? | (đáp án gần đúng, sai) bị ngăn đập và hình thành nên hồ chứa Zeysky rộng lớn, trải rộng ra 2.500 kilômét vuông (970 sq mi) giữa dãy Stanovoy và một dãy núi chạy song song ở phía nam | — | 714 |
| 3 | viQuAD-00129 | `refusal_adversarial` | Yếu tố nào được chú trọng nghiên cứu khi muốn khôi phục sinh thái của một hành tinh? | (đáp án gần đúng, sai) môi trường sống trong cùng loài và khác loài | — | 948 |
| 4 | viQuAD-00233 | `refusal_adversarial` | Sản lượng bom còn lại sau cuộc chiến là bao nhiêu? | (đáp án gần đúng, sai) 4% so với trước chiến tranh | — | 1312 |
| 5 | viQuAD-00263 | `refusal_adversarial` | Cholesterol ester được cholesterol ester transfer protein mang từ LDL sang các chỗ nào? | (đáp án gần đúng, sai) VLDL, LDL và một phần nhỏ hơn sang chylomicron | — | 937 |
| 6 | viQuAD-00409 | `refusal_adversarial` | Chất lượng của các trường công lập như thế nào khi so với các trường đại học châu Âu và Bắc Mỹ? | (đáp án gần đúng, sai) có cùng chất lượng | — | 1178 |
| 7 | viQuAD-00818 | `refusal_adversarial` | Ai đã ủng hộ các định lý nhị thức đúng cho các tích của phân số? | (đáp án gần đúng, sai) John Wallis | — | 811 |
| 8 | viQuAD-01026 | `refusal_adversarial` | Ngày lễ thiêng liêng mà được sinh ra nhờ cuộc nghiên cứu nước Mỹ là ngày nào? | (đáp án gần đúng, sai) 4 tháng 7 | — | 787 |
| 9 | viQuAD-01118 | `refusal_adversarial` | Khi đến khoe tài tại Hy Lạp, các nhạc sĩ, nghệ sĩ đã sử dụng ngôn ngữ nào? | (đáp án gần đúng, sai) tiếng Pháp | — | 1256 |
| 10 | viQuAD-01163 | `refusal_adversarial` | Hệ thống sông Đồng Nai hay sông Cửu Long có lượng nước mặn cao hơn? | (đáp án gần đúng, sai) sông Cửu Long | — | 696 |
| 11 | viQuAD-01232 | `refusal_adversarial` | Trong tông Hominini thì loài nào là loài duy nhất đã chết? | (đáp án gần đúng, sai) Loài người | — | 799 |
| 12 | viQuAD-01257 | `refusal_adversarial` | Đầu công nguyên, Phù Nam thuộc lãnh thổ của quốc gia nào? | (đáp án gần đúng, sai) Phù Nam | — | 1500 |
| 13 | viQuAD-01474 | `refusal_adversarial` | Cuộc phản kháng mạnh mẽ của người dân sống tại Tây Ban Nha năm 1868 có tên gọi là gì? | (đáp án gần đúng, sai) cuộc nổi dậy "Grito de Lares" | — | 1149 |
| 14 | viQuAD-01946 | `refusal_adversarial` | Tổng thiệt hại nhân thân mà người Anh phải chịu là bao nhiêu? | (đáp án gần đúng, sai) hàng chục ngàn thương vong và di dời hơn một triệu người | — | 665 |
| 15 | viQuAD-02039 | `refusal_adversarial` | Người ăn thực phẩm quá ngọt thường có cảm giác như thế nào? | (đáp án gần đúng, sai) khá khó chịu và rõ rệt | — | 615 |
| 16 | viQuAD-02080 | `refusal_adversarial` | Ở nhiệt độ nào, hợp kim zirconi và kẽm sẽ có tính ánh kim? | (đáp án gần đúng, sai) dưới 35 K | — | 610 |
| 17 | viQuAD-02302 | `refusal_adversarial` | Vì sao hệ sinh thái thực vật ở Ả Rập Xê Út lại hiếm cây thân thảo và cây bụi nhỏ? | (đáp án gần đúng, sai) Do có điều kiện sa mạc | — | 866 |
| 18 | viQuAD-00144 | `refusal_missing` | Công trình nào còn tồn tại ở Bắc Kinh có từ thời nhà Liêu? | (đáp án thật, đoạn đã bỏ) Thiên Ninh tự | — | 691 |
| 19 | viQuAD-00327 | `refusal_missing` | Hợp chất ôxít crom III (Cr2O3) được ứng dụng thế nào trong đời sống? | (đáp án thật, đoạn đã bỏ) công việc vẽ trên men cũng như trong việc hãm màu thủy tinh | — | 519 |
| 20 | viQuAD-00511 | `refusal_missing` | Đàn Clavichord phổ biến như thế nào? | (đáp án thật, đoạn đã bỏ) được sử dụng rộng rãi ở Tây Âu vào thời Phục hưng và ở Đức cho đến đầu thế kỉ 19 | — | 683 |
| 21 | viQuAD-00574 | `refusal_missing` | Mục tiêu của chiến lược "nhảy đảo" trong vùng Thái Bình Dương là gì? | (đáp án thật, đoạn đã bỏ) giành lấy các căn cứ mà từ đó không lực chiến lược có thể được đưa vào phục vụ để oanh tạc đất Nhật Bản, và từ đó có thể tiến công xâm chiếm Nhật Bản sau này | — | 667 |
| 22 | viQuAD-00620 | `refusal_missing` | Vì sao ngỗng được ví như cỗ máy xén cỏ? | (đáp án thật, đoạn đã bỏ) khả năng vặt cỏ của ngỗng tốt hơn bò, ngỗng có thể vặt tận gốc cây cỏ, cả phần củ rễ, ngỗng ăn tạp các loại cỏ và không chê cỏ non, cỏ già, cỏ dại từ cỏ tranh đến lục bình n… | — | 478 |
| 23 | viQuAD-00941 | `refusal_missing` | Tên gọi Madame de Pompadour là tên gọi khác của ai? | (đáp án thật, đoạn đã bỏ) Jeanne-Antoinette Poisson | — | 797 |
| 24 | viQuAD-01027 | `refusal_missing` | Ở đâu trên lãnh thổ Mỹ mà chủ nghĩa nô lệ bị bãi bỏ năm 1804? | (đáp án thật, đoạn đã bỏ) tất cả các tiểu bang miền Bắc | — | 537 |
| 25 | viQuAD-01241 | `refusal_missing` | Người Do Thái được tự do lựa chọn những gì? | (đáp án thật, đoạn đã bỏ) nơi cư trú và nghề nghiệp | — | 701 |
| 26 | viQuAD-01355 | `refusal_missing` | Điều đặc biệt trong ngôn ngữ của người Nhật là gì? | (đáp án thật, đoạn đã bỏ) Dưới góc độ sử dụng và cú pháp, rõ ràng tiếng Nhật thuộc ngữ hệ Altai của các dân tộc phía bắc lục địa châu Á, song trong từ vựng lại có nhiều từ gốc từ phía nam | — | 689 |
| 27 | viQuAD-01600 | `refusal_missing` | Công ty NEC Corporation là của quốc gia nào? | (đáp án thật, đoạn đã bỏ) Nhật Bản | — | 533 |
| 28 | viQuAD-01699 | `refusal_missing` | Những tờ báo ngoại ngữ nào được phát hành tại thành phố Hồ Chí Minh? | (đáp án thật, đoạn đã bỏ) Saigon Times daily, Thanhniennews bằng tiếng Anh, một ấn bản Sài Gòn giải phóng bằng tiếng Hoa | — | 538 |
| 29 | viQuAD-01709 | `refusal_missing` | Ai là người được giao trách nhiệm cùng với Michel Melot soạn thảo đề án xây dựng thư viện mới? | (đáp án thật, đoạn đã bỏ) Patrice Cahart | — | 818 |
| 30 | viQuAD-01860 | `refusal_missing` | Các Viện Đại học nào có các trường đại học chất lượng nhất thời Trung cổ? | (đáp án thật, đoạn đã bỏ) Paris, Oxford, và Cambridge | — | 982 |
| 31 | viQuAD-01908 | `refusal_missing` | Hiện tượng nghịch nhiệt ở Hà Nội kéo dài bao lâu? | (đáp án thật, đoạn đã bỏ) khi gió mùa đông bắc tràn về và kéo dài cho đến khi gió thịnh hành chuyển sang hướng đông nam và lặp lại khi có đợt gió mùa mới | — | 476 |
| 32 | viQuAD-02238 | `refusal_missing` | Việc các nhà vua Parthia mắc bệnh di truyền U sợi thần kinh được phát hiện như thế nào? | (đáp án thật, đoạn đã bỏ) qua những mô tả về cơ thể các vua và bằng chứng về căn bệnh gia tộc được ghi lại trên những đồng tiền cổ | — | 1455 |
| 33 | viQuAD-02251 | `refusal_missing` | Nguồn nước ngọt ở Đồng Tháp Mười như thế nào? | (đáp án thật, đoạn đã bỏ) quanh năm không bị nhiễm mặn | — | 531 |
| 34 | viQuAD-00133 | `noise_viquad` | So với thành phố Bắc Kinh thì Thạch Cảnh Sơn nằm ở hướng nào? | tây | 4 | 1094 |
| 35 | viQuAD-00381 | `noise_viquad` | ICT là từ viết tắt của tiếng Anh dùng để chỉ lĩnh vực nào? | Công nghệ thông tin và truyền thông | 4 | 1039 |
| 36 | viQuAD-00679 | `noise_viquad` | Phủ Lý Nhân (tên gọi trước của tỉnh Hà Nam) được đổi tên thành tỉnh Hà Nam vào khoảng thời gian nào? | tháng 10 năm 1890 (đời vua Thành Thái năm thứ 2) | 3 | 837 |
| 37 | viQuAD-00832 | `noise_viquad` | Tại sao tập lịch cuối của Kepler bị hủy? | chính sự leo thang của những căng thẳng này và sự mập mờ trong những lời tiên tri | 1 | 867 |
| 38 | viQuAD-00904 | `noise_viquad` | Mức thu nhập bình quân đầu người mỗi năm của Hàn Quốc vào những năm 1961 là bao nhiêu? | ít hơn $ 80 USD | 3 | 1098 |
| 39 | viQuAD-01223 | `noise_viquad` | Môn tâm lý học là bộ môn như thế nào? | không quan tâm chú trọng nhiều đến cấu trúc bộ não mà chỉ chú ý nhiều đến quá trình xử lý thông tin của bộ não | 4 | 974 |
| 40 | viQuAD-01225 | `noise_viquad` | Bộ não có vai trò như thế nào đối với con người? | là trung tâm của những phản xạ của con người, điều khiển hầu hết những hoạt động của con người | 4 | 856 |
| 41 | viQuAD-01234 | `noise_viquad` | Về hộp sọ và bộ não thì thể tích của loài người so với tinh tinh hay khỉ đột thì như thế nào? | cao hơn gấp đôi | 2 | 604 |
| 42 | viQuAD-01390 | `noise_viquad` | Độ mặn trung bình của nước biển là bao nhiêu? | 3,1% tới 3,8% | 3 | 650 |
| 43 | viQuAD-01505 | `noise_viquad` | Dhikr trong tiếng Ả Rập mang ý nghĩa gì? | ký ức | 1 | 603 |
| 44 | viQuAD-01721 | `noise_viquad` | Do sách được chuyển đến thư viện ngày một nhiều thư viện đã gặp phải tình trạng gì? | thiếu không gian lưu trữ | 3 | 1117 |
| 45 | viQuAD-02097 | `noise_viquad` | Thành công lớn nhất của Viện Đại học Chicago trong lĩnh vực Vật lý là gì? | tạo ra phản ứng hạt nhân nhân tạo và tự duy trì đầu tiên của thế giới | 2 | 811 |
| 46 | BKAI_RAG-00001 | `noise_bkai` | Tại sao sương mù xuất hiện dày đặc ở TP HCM vào sáng 21/9? | Sương mù xuất hiện dày đặc ở TP HCM vì mấy ngày trước mưa lớn khiến độ cao ẩm, khi đêm về nhiệt độ hạ xuống cộng với hơi nước có sẵn trong không khí đã ngưng tụ thành hạt sương. Đồng thời, do những k… | 3 | 1757 |
| 47 | BKAI_RAG-00087 | `noise_bkai` | Tại sao Trung tâm Văn hóa – Thể thao huyện Đầm Dơi, Cà Mau phải ngừng hoạt động? | Trung tâm Văn hóa – Thể thao huyện Đầm Dơi, Cà Mau phải ngừng hoạt động vì sau khi khu nhà vệ sinh của trung tâm bị lún rồi đổ sụp, nhiều khu vực trong trung tâm bị xuống cấp nghiêm trọng, có nguy cơ… | 3 | 1798 |
| 48 | BKAI_RAG-00209 | `noise_bkai` | Công an TP Cần Thơ đã tổ chức lễ gì để nhớ ơn Bác Hồ vào ngày 19-5? | Công an TP Cần Thơ đã tổ chức lễ phát động 'Tết trồng cây đời đời nhớ ơn Bác Hồ' vào ngày 19-5, trong khuôn viên Công viên Công an TP và Trung tâm Huấn luyện và Bồi dưỡng nghiệp vụ Công an TP. | 3 | 1716 |
| 49 | BKAI_RAG-00246 | `noise_bkai` | Thôn Minh Khai ở đâu và được biết đến là gì? | Thôn Minh Khai thuộc thị trấn Như Quỳnh, huyện Văn Lâm, tỉnh Hưng Yên và được biết đến là khu vực tái chế phế liệu nhựa lớn nhất miền Bắc, với 98% các hộ dân trong thôn làm nghề này. | 1 | 1271 |
| 50 | BKAI_RAG-00405 | `noise_bkai` | Tên lửa chống ngầm RPK-9 của Nga hoạt động như thế nào? | Tên lửa chống ngầm RPK-9 hoạt động khá độc đáo, sau khi hệ thống định vị thủy âm phát hiện tàu ngầm đối phương, sĩ quan điều khiển sẽ nạp tham số mục tiêu vào ngư lôi và phóng đi như tên lửa bình thư… | 1 | 1614 |
| 51 | BKAI_RAG-00641 | `noise_bkai` | Pakistan vừa tiến hành thử nghiệm thành công loại tên lửa gì? | Pakistan vừa tiến hành thử nghiệm thành công tên lửa đạn đạo đất-đối-đất NASR, một loại tên lửa có độ chính xác cao và khả năng triển khai nhanh chóng. | 4 | 1786 |
| 52 | BKAI_RAG-00749 | `noise_bkai` | Trận đấu giữa Real Madrid và APOEL Nicosia ở vòng bảng Champions League kết quả là gì, và Real đã đạt được gì sau trận đấu này? | Real Madrid đã thắng trận đấu với tỷ số 6-0 và đoạt được vé vào vòng đấu loại trực tiếp sau chiến thắng đó. Ronaldo cũng đã tiếp tục dẫn đầu danh sách ghi bàn với 8 pha lập công và nâng tổng số bàn t… | 2 | 1711 |
| 53 | BKAI_RAG-00755 | `noise_bkai` | Chiếc xe Bugatti Chiron phiên bản đặc biệt 'Zero-400-Zero' có mấy tốc độ tối đa? | Tốc độ tối đa của chiếc xe Bugatti Chiron phiên bản đặc biệt 'Zero-400-Zero' là 420 km/h. | 2 | 1611 |
| 54 | BKAI_RAG-00794 | `noise_bkai` | Cha của Phạm Băng Băng có làm gì trong quá khứ và tại sao cha ông sở hữu giọng hát không hề thua kém các ca sĩ nổi tiếng? | Cha của Phạm Băng Băng là Phạm Đào, từng là ca sĩ Đoàn nghệ thuật thủy quân lục chiến. Vì vậy, ông sở hữu giọng hát không hề thua kém các ca sĩ nổi tiếng. | 1 | 1736 |
| 55 | BKAI_RAG-00831 | `noise_bkai` | Chiến hạm của Hạm đội Biển Đen Nga đã sử dụng loại tên lửa nào để tấn công IS tại Syria? | Chiến hạm của Hạm đội Biển Đen Nga đã sử dụng tên lửa hành trình Kalibr để tấn công IS tại Syria. | 4 | 1616 |
| 56 | BKAI_RAG-00876 | `noise_bkai` | L Lorenzo Insigne đã ghi bao nhiêu bàn và kiến tạo bao nhiêu lần sau 18 trận thi đấu? | L Lorenzo Insigne đã ghi 7 bàn và kiến tạo 4 lần sau 18 trận thi đấu. | 1 | 1638 |
| 57 | LegalRAG-00174 | `noise_legal` | Bộ trưởng BQP có trách nhiệm gì trong việc tổ chức phong trào thi đua của Dân quân tự vệ? | Bộ trưởng Bộ Quốc phòng có trách nhiệm chỉ đạo, phát động, tổ chức các phong trào thi đua; xem xét, lựa chọn các tập thể, cá nhân có thành tích xuất sắc để tặng danh hiệu thi đua và khen thưởng hoặc… | 4 | 1589 |
| 58 | LegalRAG-00213 | `noise_legal` | Hành khách đe dọa, xâm phạm sức khỏe của người khác đi trên xe bị phạt thế nào? | Hành khách đe dọa, xâm phạm sức khỏe của người khác đi trên xe bị phạt tiền từ 2.000.000 đồng đến 3.000.000 đồng. | 3 | 1768 |
| 59 | LegalRAG-00254 | `noise_legal` | Nhà cung cấp có trách nhiệm gì đối với dịch vụ thu phí điện tử không dừng? | Nhà cung cấp dịch vụ thu phí có trách nhiệm vận hành, bảo trì các hạng mục công trình, thiết bị phục vụ công tác thu phí do mình quản lý và chi phí quản lý, vận hành, bảo trì của họ được tính trong p… | 3 | 1651 |
| 60 | LegalRAG-00314 | `noise_legal` | Giấy bảo vệ đặc biệt là gì? | Giấy bảo vệ đặc biệt là giấy do người có thẩm quyền cấp cho sỹ quan Cảnh vệ trong Công an nhân dân để thực hiện công tác cảnh vệ. | 5 | 1225 |
| 61 | LegalRAG-00741 | `noise_legal` | Quy định về hồ sơ cấp Quyết định công nhận cây đầu dòng, Quyết định công nhận vườn cây đầu dòng? | Hồ sơ cấp Quyết định công nhận cây đầu dòng, Quyết định công nhận vườn cây đầu dòng gồm: a) Văn bản đề nghị cấp Quyết định công nhận cây đầu dòng, Quyết định công nhận vườn cây đầu dòng theo Mẫu số 0… | 1 | 1370 |
| 62 | LegalRAG-00897 | `noise_legal` | Văn bản quy định về tổ chức đào tạo khởi sự kinh doanh trong lĩnh vực sản xuất, chế biến cho DN nhỏ và vừa là gì? | Thông tư số 05/2019/TT-BKHĐT | 3 | 1191 |
| 63 | LegalRAG-01712 | `noise_legal` | Phương tiện bị người vi phạm hành chính chiếm đoạt trái phép trong lĩnh vực lâm nghiệp là gì? | Phương tiện bị người vi phạm hành chính chiếm đoạt trái phép trong lĩnh vực lâm nghiệp là trường hợp phương tiện của chủ sở hữu hợp pháp bị người có hành vi vi phạm hành chính trộm cắp, cướp, cưỡng đ… | 2 | 1784 |
| 64 | LegalRAG-01844 | `noise_legal` | Trách nhiệm của UBND cấp tỉnh đối với Trung tâm Đổi mới sáng tạo? | UBND cấp tỉnh có trách nhiệm hỗ trợ thành lập và hoạt động cơ sở của Trung tâm Đổi mới sáng tạo đặt tại địa phương, và kết nối hoạt động của các trung tâm khởi nghiệp, đổi mới sáng tạo của địa phương… | 2 | 1649 |
| 65 | LegalRAG-01888 | `noise_legal` | Quy định về việc xuất bản tài liệu, tờ rơi, tờ gấp, bản đồ, lịch, tranh, ảnh của cơ quan đại diện nước ngoài, tổ chức nước ngoài tại Việt Nam là gì? | Cơ quan, tổ chức nước ngoài tại Việt Nam có nhu cầu xuất bản tài liệu, tờ rơi, tờ gấp, bản đồ, lịch, tranh, ảnh phải gửi đơn đề nghị theo mẫu số 03/BTTTT ban hành kèm Thông tư này đến Cục Xuất bản, I… | 4 | 1448 |
| 66 | LegalRAG-02074 | `noise_legal` | Những ai tham gia hòa giải, đối thoại Tòa án? | Thành phần phiên hòa giải, đối thoại gồm có: a) Hòa giải viên; b) Các bên, người đại diện, người phiên dịch; c) Người được mời tham gia hòa giải, đối thoại trong trường hợp cần thiết. | 3 | 1478 |
| 67 | LegalRAG-03171 | `noise_legal` | Thông tin giá thị trường của các yếu tố đầu vào để xác định chỉ số giá xây dựng phải thỏa mãn yêu cầu gì? | Thông tin giá thị trường của các yếu tố đầu vào phải được xác định theo các quy định của Bộ Xây dựng. Đối với giá vật liệu xây dựng, phải đảm bảo chủng loại, quy cách, nhãn mác phù hợp với khu vực xâ… | 3 | 1760 |
| 68 | expert-00128 | `integration_expert` | Bài kiểm tra rorshach có phải là phép đo IQ tốt không? | 5 ý: Ngược lại, bài kiểm tra IQ đo lường khả năng nhận thức và tiềm năng trí tuệ chứ không phải đặc điểm tính cách. / Do đó, bài kiểm tra Rorschach không thể được coi là thước đo IQ tốt. / Bài kiểm t… | tất cả | 210 |
| 69 | expert-00144 | `integration_expert` | Thời điểm phát hiện thuyên tắc huyết khối trong chụp CT sau khi tiêm thuốc cản quang là bao lâu? | 6 ý: Trong chụp CT mạch phổi (CTPA), thường được sử dụng để chẩn đoán tắc mạch phổi (PE), khoảng thời gian tối ưu để phát hiện PE sau khi tiêm thuốc cản quang là khoảng 20-25 giây. / Thời gian phát h… | tất cả | 328 |
| 70 | expert-00216 | `integration_expert` | Mô hình Lattice Boltzmann hữu ích ở mức độ nào để mô hình hóa các hiện tượng chất lỏng? | 5 ý: LBM dựa trên phương trình Boltzmann, mô tả sự tiến hóa của hàm phân bố xác suất của các hạt chất lỏng trong không gian pha. / LBM rời rạc hóa phương trình này trên mạng và sử dụng toán tử va chạ… | tất cả | 268 |
| 71 | expert-00362 | `integration_expert` | Có nên bắt buộc tất cả các nước phải thực hiện Thỏa thuận Paris? | 5 ý: Bảy quốc gia còn lại chưa phê chuẩn hiệp định này là **Thổ Nhĩ Kỳ, Iran, Iraq, Libya, Eritrea, Yemen và Nam Sudan**. / Nó đã được 197 quốc gia ký kết và được 190 quốc gia phê chuẩn. / Liệu có bắ… | tất cả | 238 |
| 72 | expert-00561 | `integration_expert` | Cách tốt nhất để bảo vệ mong muốn của người lập di chúc là gì? | 5 ý: Điều này liên quan đến việc chuẩn bị tài liệu và sau đó ký tên trước sự chứng kiến của các nhân chứng để đảm bảo sự rõ ràng và có chủ ý. / Nên nhờ luật sư về quỹ tín thác và di sản chuẩn bị di c… | tất cả | 371 |
| 73 | expert-00654 | `integration_expert` | Làm cách nào để tạo Giao diện lập trình ứng dụng quản lý kho? | 3 ý: Để tạo Giao diện lập trình ứng dụng (API) cho quản lý kho, bạn thường phải làm theo một số bước, bao gồm xác định các tính năng và chức năng của API, chọn ngôn ngữ lập trình, sử dụng các API và… | tất cả | 246 |
| 74 | expert-00702 | `integration_expert` | Tôi nên làm gì nếu phát hiện có nước rỉ rác dưới đáy bãi rác, trên mạch nước ngầm? | 4 ý: Việc triển khai các hệ thống thu gom nước rỉ rác, chẳng hạn như lớp lót và đường ống, có thể giúp bẫy, chứa và loại bỏ nước rỉ rác khỏi bãi chôn lấp, do đó ngăn chặn nước rỉ rác thoát ra môi trư… | tất cả | 259 |
| 75 | expert-00724 | `integration_expert` | Những vấn đề tiềm ẩn nào có thể phát sinh nếu chúng ta dựa nhiều hơn vào liệu pháp gen với các quy định hiện hành? | 6 ý: Tuy nhiên, những trở ngại đáng kể vẫn còn và những rủi ro liên quan đến liệu pháp gen, chẳng hạn như độc tính, viêm nhiễm và ung thư, cần phải được quản lý cẩn thận. / Các vấn đề tiềm ẩn có thể… | tất cả | 423 |
| 76 | expert-00755 | `integration_expert` | Một số nghệ sĩ ngầm không muốn bị các đài phát thanh lớn tìm thấy. Tại sao họ lại chọn không nổi tiếng trong làng nhạc? | 4 ý: Bằng cách hoạt động ngầm, họ không phải thỏa hiệp tầm nhìn nghệ thuật của mình để phục vụ khán giả đại chúng và những xu hướng thường gắn liền với âm nhạc chính thống. / Ngoài ra, âm nhạc ngầm c… | tất cả | 226 |
| 77 | expert-00806 | `integration_expert` | Trong trường hợp khẩn cấp trên máy bay, sàn đáp phải thực hiện những bước nào để thông báo cho phi hành đoàn về sự kiện này và bắt đầu diễn tập khẩn cấp? | 6 ý: Trong trường hợp khẩn cấp trên máy bay, sàn đáp bắt đầu cuộc diễn tập khẩn cấp bằng cách đưa ra thông báo công khai (PA) cho biết "phi hành đoàn trên các trạm". / Việc liên lạc này đảm bảo rằng… | tất cả | 226 |
| 78 | expert-00855 | `integration_expert` | Trong trường hợp rối loạn hành vi của một người dùng là người có khả năng làm hại người khác, bạn, với tư cách là một nhà tâm lý học, sẽ xử lý như thế nào vào… | 6 ý: Với tư cách là một nhà tâm lý học, trong trường hợp rối loạn hành vi có khả năng gây hại cho người khác, trước tiên bạn sẽ đánh giá mức độ rủi ro và xác định liệu có mối đe dọa sắp xảy ra đối vớ… | tất cả | 489 |
| 79 | expert-00929 | `integration_expert` | Sự khác biệt giữa thuốc đối kháng CGRP đau nửa đầu là gì? | 6 ý: Ví dụ, Telcagepant (MK-0974) được phát hiện gây nhiễm độc gan ở một số bệnh nhân, dẫn đến việc ngừng sử dụng thuốc này. / Thuốc này thuộc nhóm hóa chất khác với các phân tử MK-1602 và MK-8031, k… | tất cả | 327 |
| 80 | expert-01077 | `integration_expert` | Tại sao nấm phát triển? | 4 ý: Ngoài ra, chúng còn đóng vai trò quan trọng trong quá trình phân hủy chất hữu cơ và chu trình dinh dưỡng trong hệ sinh thái, đóng vai trò là sinh vật phân hủy, cộng sinh và ký sinh. / Nấm phát t… | tất cả | 230 |
| 81 | expert-01131 | `integration_expert` | Bạn có nên nhổ răng hàm thứ ba nhiều không? | 6 ý: Các yếu tố góp phần đưa ra quyết định bao gồm vị trí của răng khôn, sự hiện diện của các triệu chứng, các biến chứng tiềm ẩn và các yếu tố của từng bệnh nhân như tuổi tác và sức khỏe tổng thể. /… | tất cả | 328 |
| 82 | expert-01161 | `integration_expert` | Tại sao một số vi khuẩn có thể gây nhiễm trùng chết người ở một số người trong khi những người khác có thể phục hồi nhanh chóng? | 5 ý: Một số vi khuẩn gây nhiễm trùng chết người ở một số cá nhân trong khi những vi khuẩn khác phục hồi nhanh chóng do sự kết hợp của nhiều yếu tố bao gồm độc lực của vi khuẩn và hệ thống miễn dịch c… | tất cả | 302 |
| 83 | expert-01247 | `integration_expert` | Làm thế nào có thể đo được liệu khu vực của Wernicke có bị ảnh hưởng hay không? | 6 ý: Để đo xem vùng Wernicke có bị ảnh hưởng hay không, các bác sĩ lâm sàng và nhà nghiên cứu thường sử dụng kết hợp các kỹ thuật hình ảnh thần kinh và đánh giá tâm lý thần kinh. / Mặt khác, đánh giá… | tất cả | 401 |
| 84 | expert-01263 | `integration_expert` | Loại khoai tây nào tốt nhất cho khoai tây chiên/khoai tây chiên và tại sao? | 3 ý: Ngoài ra, hình dạng thuôn dài của khoai tây Russet cho phép tạo ra hình dạng khoai tây chiên hoặc khoai tây chiên đồng nhất và hấp dẫn khi cắt lát. / Hàm lượng tinh bột cao mang lại vẻ ngoài giò… | tất cả | 152 |
| 85 | expert-01268 | `integration_expert` | Hệ thống AI thay đổi tần suất như thế nào trong quá trình cập nhật và có bao nhiêu nguyên tắc được đưa vào trong quá trình mã hóa hệ thống AI? | 5 ý: Tuy nhiên, nhìn chung, các nhà phát triển tuân theo các nguyên tắc đạo đức nhất định, chẳng hạn như sự công bằng, minh bạch, trách nhiệm và an toàn khi thiết kế hệ thống AI. / Ngoài ra, có một s… | tất cả | 281 |
| 86 | expert-01314 | `integration_expert` | Nếu ai đó mua thuốc được kiểm soát ở nước ngoài và gửi chúng đến New Zealand thì điều gì sẽ xảy ra và họ sẽ vi phạm luật gì? | 4 ý: Ngoài ra, Đạo luật Thuốc năm 1981 cũng có thể được áp dụng, quy định rằng việc nhập khẩu thuốc theo toa mà không được phép là vi phạm, có thể bị kết án phạt tiền hoặc phạt tù. / Theo đạo luật nà… | tất cả | 289 |
| 87 | expert-01336 | `integration_expert` | Điều gì sẽ xảy ra nếu lực mạnh yếu hơn lực điện từ? | 5 ý: Nếu lực mạnh yếu hơn lực điện từ thì hạt nhân nguyên tử sẽ mất ổn định và vỡ ra. / Về cơ bản, vũ trụ như chúng ta biết sẽ không tồn tại. / Nếu lực mạnh không đủ mạnh để thắng được lực đẩy này, h… | tất cả | 188 |
| 88 | expert-01370 | `integration_expert` | Có thể tách hoàn toàn hỗn hợp hai nước và etanol không? | 4 ý: Đối với nước và ethanol, điểm đẳng phí xảy ra ở khoảng 95,6 wt% ethanol và 4,4 wt% nước, với điểm sôi là 78,15Â°C. / Để tách hỗn hợp ngoài điểm này, có thể sử dụng các phương pháp thay thế như c… | tất cả | 194 |
| 89 | expert-01371 | `integration_expert` | Bạn đang muốn xác định một khoáng chất màu trắng. Khoáng chất dễ trầy xước, trọng lượng khá nhẹ và có vị mặn. Đó là khoáng sản gì? | 4 ý: Công thức hóa học của nó là NaCl, vì nó bao gồm natri clorua. / Dựa trên các đặc điểm bạn đã mô tả - màu trắng, dễ trầy xước, nhẹ và có vị mặn - khoáng chất bạn đang muốn xác định rất có thể là… | tất cả | 181 |
| 90 | expert-01386 | `integration_expert` | Theo luật ISSHO, các công ty dịch thuật phải có chuyên gia dịch từ tiếng nước ngoài sang tiếng mẹ đẻ của họ. Hãy tưởng tượng bạn làm việc cho một công ty dịch… | 6 ý: Trong trường hợp công ty thiếu người dịch nói được tiếng mẹ đẻ theo yêu cầu, sẽ phù hợp nếu thảo luận về khả năng hợp tác với người bản xứ hoặc người dịch khác thành thạo ngôn ngữ đích để đảm bả… | tất cả | 412 |
| 91 | expert-01499 | `integration_expert` | Khái niệm phục hồi bắt đầu xuất hiện từ khi nào? Khi con người quyết định khôi phục các di tích kiến trúc thay vì chỉ xây dựng trên chúng? | 3 ý: Khái niệm trùng tu kiến trúc bắt đầu xuất hiện từ thời kỳ Phục Hưng vào thế kỷ 15, 16. / Các hoạt động trùng tu đã đạt được động lực đáng chú ý trong thế kỷ 18 và 19 nhờ nhận thức ngày càng tăng… | tất cả | 166 |
| 92 | expert-01570 | `integration_expert` | Nếu tôi bán tác phẩm nghệ thuật của mình trong một đợt giảm giá trong gara, giá trị của nó có giảm không? | 4 ý: Bối cảnh mà tác phẩm nghệ thuật được bán có thể ảnh hưởng tiêu cực đến nhận thức về chất lượng và giá trị của nó. / Tuy nhiên, tác động cuối cùng đến giá trị của tác phẩm nghệ thuật còn phụ thuộ… | tất cả | 249 |
| 93 | expert-01573 | `integration_expert` | Khi nào homo sapiens bắt đầu trở nên thông minh hơn? | 3 ý: Sự phát triển này được đặc trưng bởi sự gia tăng về tư duy trừu tượng, kỹ năng giải quyết vấn đề và khả năng giao tiếp bằng biểu tượng, cho phép Homo sapiens tạo ra các cấu trúc xã hội phức tạp,… | tất cả | 164 |
| 94 | expert-01584 | `integration_expert` | Công nghệ nào là tốt nhất để lựa chọn cho một công ty đa quốc gia muốn cung cấp nền tảng cộng tác cho tất cả nhân viên? | 6 ý: Mặt khác, nếu công ty có nền tảng công nghệ đa dạng và đang tìm kiếm một nền tảng linh hoạt hơn và dễ tùy chỉnh hơn, Slack có thể là lựa chọn tốt hơn. / Cả hai nền tảng đều cung cấp tính năng nh… | tất cả | 365 |
| 95 | expert-01657 | `integration_expert` | Nếu tôi muốn bắt đầu hack một cách có đạo đức, làm thế nào tôi có thể bắt đầu mà không gặp rủi ro phạm trọng tội? | 6 ý: Tiếp theo, hãy đảm bảo bạn có sự cho phép hợp pháp hoặc sự đồng ý rõ ràng từ tổ chức mục tiêu trước khi tiến hành bất kỳ hoạt động hack có đạo đức nào. / Điều này có thể được thực hiện thông qua… | tất cả | 359 |
| 96 | expert-01672 | `integration_expert` | Nếu Bệnh nhân A được chẩn đoán mắc bệnh Đa xơ cứng ở Châu Phi và họ chuyển đến Canada, liệu bệnh của họ sẽ nặng hơn hay tốt hơn? | 5 ý: Tuy nhiên, một số nghiên cứu cho rằng tỷ lệ mắc bệnh MS cao hơn ở các quốc gia xa xích đạo hơn, chẳng hạn như Canada, do các yếu tố như thiếu vitamin D và giảm tiếp xúc với ánh nắng mặt trời. /… | tất cả | 311 |
| 97 | expert-01677 | `integration_expert` | Nếu chúng ta áp dụng GnRH cho các tế bào thần kinh được nuôi cấy và quan sát sự phát triển của tế bào thần kinh, cơ chế hoạt động có thể có của hormone này đối… | 4 ý: GnRH có thể kích hoạt protein kinase C (PKC), từ đó có thể phosphoryl hóa một số protein mục tiêu có liên quan đến việc điều chỉnh động lực học của bộ khung tế bào, dẫn đến sự phát triển nhanh c… | tất cả | 333 |
| 98 | expert-01681 | `integration_expert` | Tôi cần bán mảnh đất được thừa kế từ ông bà nội đã mất. Bố mẹ tôi mua nó vào năm 1985 và hiện tôi được thừa kế mảnh đất đó, định bán ngay. Tôi có nên tính lãi… | 6 ý: Lãi vốn được tính dựa trên chênh lệch giữa giá trị thị trường hợp lý của tài sản tại thời điểm thừa kế và giá bán. / Có, nên tính lãi vốn khi bán đất thừa kế. / Khi bán đất thừa kế, bạn có thể p… | tất cả | 226 |
| 99 | expert-01694 | `integration_expert` | Nếu một bác sĩ đang đi trên đường nhìn thấy một người ngã gục xuống đất thì phải làm sao? | 6 ý: Trong khi chờ đợi sự trợ giúp đến, bác sĩ nên bắt đầu đánh giá đường thở, nhịp thở và tuần hoàn của người đó (ABC). / Tiếp theo, họ nên đánh giá khả năng phản ứng của người bị suy sụp bằng cách… | tất cả | 224 |
| 100 | expert-01735 | `integration_expert` | Có bất kỳ ảnh hưởng nào đến nhiệt độ liên quan đến sự hiện diện của các trang trại năng lượng mặt trời gần đó không? | 6 ý: Các mảng tấm pin mặt trời có thể giữ nhiệt và làm tăng nhiệt độ ở khu vực xung quanh. / Trang trại năng lượng mặt trời có thể gây ra tác động cục bộ lên nhiệt độ, được gọi là "Hiệu ứng đảo nhiệt… | tất cả | 285 |

## 4. Mẫu kiểm tay (15 câu, 5 câu mỗi nhóm, chọn theo seed)

Đủ ngữ cảnh đúng như đưa cho model ở chế độ ngữ cảnh cho sẵn. ★ = đoạn gold. Đánh dấu ô kiểm và ghi chú ở mục 5.

### BKAI_RAG-00087 — chống nhiễu (`noise_bkai`)

- [ ] Nhãn đúng

**Câu hỏi:** Tại sao Trung tâm Văn hóa – Thể thao huyện Đầm Dơi, Cà Mau phải ngừng hoạt động?

**Đáp án tham chiếu:** Trung tâm Văn hóa – Thể thao huyện Đầm Dơi, Cà Mau phải ngừng hoạt động vì sau khi khu nhà vệ sinh của trung tâm bị lún rồi đổ sụp, nhiều khu vực trong trung tâm bị xuống cấp nghiêm trọng, có nguy cơ sắp sập. Điều này được xác nhận bởi ông Đặng Lâm Triều, Giám đốc trung tâm VH-TT huyện Đầm Dơi.

**Ngữ cảnh:**

> **[1]** Nga đồng ý bán vũ khí tối thượng S-400 cho Ả Rập Saudi. Vua Salman của Ả Rập Saudi đã thực hiện chuyến thăm nhà nước đầu tiên tới Nga và đã có cuộc gặp gỡ với Tổng thống Nga Vladimir Putin. Cả hai bên đều đã có quà "hậu hĩnh" cho nhau.. Theo Independent trích dẫn từ Kommersant (Nga) cho biết Ả Rập Saudi đã ký thỏa thuận sơ bộ để mua hệ thống tên lửa phòng không S-400 từ Nga trong gói hợp đồng 3 tỉ USD. Việc ký kết chính thức sẽ được thực hiện vào cuối tháng 10 trong cuộc gặp gỡ bên lề hội nghị WTO. Ả-rập Saudi cũng khởi động việc mua các hệ thống tên lửa chống tăng Kornet và hệ thống rocket. Ngoài ra, phía Saudi có thể mua thêm máy bay trực thăng quân sự và máy bay chiến đấu tùy theo tiến triển của cuộc gặp gỡ sắp tới.. Nhưng tin Nga sẵn sàng bán S-400 cho Ả Rập Saudi có thể coi là diễn biến đầy bất ngờ với nhiều đồng minh của Moscow tại Trung Đông. S-400 là vũ khí chiến lược của Nga. Trong những năm trước, dù là quốc gia xuất khẩu vũ khí hàng đầu nhưng Nga luôn dè dặt trong việc bán các vũ khí công nghệ cao như S-400 vì sợ lộ bí mật. Ngay cả khi bán vũ khí cho các đồng minh thân cận thì Nga cũng lựa chọn kèm theo các yêu cầu khắt khe về bảo mật. Do vậy, việc đồng ý bán S-400 cho Ả Rập Saudi - một đồng minh truyền thống của Mỹ - là điều khá bất ngờ.. Giới phân tích cho rằng Nga bán S-400 cho Ả Rập Saudi để giải quyết bài toán kinh tế. Trong vòng bao vây trừng phạt của phương Tây cộng với giá dầu tụt giảm thì kinh tế Nga đang khó khăn. Moscow cần tiền để cân bằng các nguồn lực và có thể chấp nhận phiêu lưu hơn trong việc bán vũ khí. Ngoài ra, việc bán S-400 cho Ả Rập Saudi cũng là cách để Nga củng cố niềm tin cho Trung Đông trong việc hợp tác phát triển, phục vụ cho việc tạo sức mạnh mềm của Moscow tại Vùng vịnh.. "Đây là chuyến thăm đầu tiên của một quốc vương Ả Rập Saudi trong lịch sử quan hệ của chúng ta và chính điều đó là một sự kiện mang tính bước ngoặt", ông Putin bày tỏ sự hoan nghênh đối với quốc vương Ả Rập Saudi trong điện Kremlin. "Tôi chắc rằng chuyến thăm của ngài sẽ làm tăng mối quan hệ giữa hai nước".. "Chúng tôi tin mục đích tăng cường quan hệ của chúng ta vì lợi ích của hòa bình và an ninh, vì lợi ích của việc phát triển nền kinh tế thế giới", nhà vua Saudi trả lời.. Tuy đạt thỏa thuận quan trọng về vũ khí nhưng hai bên vẫn chưa chia sẻ hoàn toàn các quan điểm chính trị. Thực sự thì không có dấu hiệu của một bước đột phá quan trọng nào đối với các vấn đề chia rẽ Moscow và Riyadh.. Về vấn đề khu vực, vua Salman nói với ông Putin rằng Iran phải ngừng can thiệp vào các cuộc xung đột ở Trung Đông. "Chúng tôi nhấn mạnh rằng an ninh và ổn định của khu vực vùng Vịnh và Trung Đông là một điều cần thiết cấp bách để đạt được sự ổn định và an ninh tại Yemen", quốc vương Ả Rập Saudi khẳng định. "Điều này sẽ đòi hỏi Iran từ bỏ can thiệp vào công việc nội bộ của khu vực, từ bỏ các hành động gây bất ổn cho tình hình ở khu vực này".. Đây là điều mà Nga khó có thể tán thành khi Iran đang cùng Nga ủng hộ của Tổng thống Bashar al-Assad tại Syria còn Ả Rập Saudi lại ủng hộ phe đối lập. Nhưng dẫu sao thì hai bên có thể tạm lơ đi bất đồng tại Syria và vai trò của Iran trong khu vực để mang đến cho nhau những lợi ích trước mắt như cùng chống lại khủng bố, các giải pháp hòa bình chung chung và đặc biệt là tiếng nói chung trên thị trường dầu mỏ, các bản hợp đồng mua bán vũ khí...
>
> **[2]** Bất bình cảnh xe bồn ép hai mẹ con ngã ra đường ở Hà Nội. Đoạn clip ghi lại cảnh xe bồn đánh lái suýt va vào hai mẹ con đi xe máy ngã ra đường khiến nhiều người bức xúc.. Sự việc xảy ra khoảng 17h40 ngày 7/5 tại đường Tây Tựu, quận Nam Từ Liêm, Hà Nội.. Theo đó, người phụ nữ chở theo con nhỏ đi tới gần xe bồn chở bê tông để phản ánh về việc bị xe va vào chân. Lập tức, tài xế xe bồn đã đánh lái sang phải đồng thời nhấn ga ép sát xe máy khiến người phụ nữ và con nhỏ bị ngã xuống đường.. Ngay sau khi xảy ra vụ việc, tài xế xe bồn vẫn ngồi trên xe. Người dân chứng kiến nhanh chóng chạy ra giúp đỡ hai mẹ con.. Chiếc xe bồn đã va chạm với chiếc xe máy có hai mẹ con. Sau khi đoạn clip được đăng tải, người xem rất bức xúc đối với hành vi của tài xế xe bồn. Nhiều người cho rằng, trước khi xảy ra sự việc có thể 2 bên đã xảy ra va chạm nhưng hành động trên của người lái xe bồn đáng bị lên án.
>
> **[3] ★** Cà Mau: Trung tâm Văn hóa huyện xuống cấp trầm trọng. Được đầu tư xây dựng hơn 14 tỷ đồng và đưa vào sử dụng từ tháng 10/2014, trung tâm Văn hóa – Thể thao (VH-TT) huyện Đầm Dơi hiện đang xuống cấp 'không phanh'.. Trung tâm VH-TT huyện Đầm Dơi, Cà Mau, được đầu tư hơn 14 tỷ đồng, đưa vào sử dụng từ tháng 10/2014. Thế nhưng đến tháng 8/2017, sau khi khu nhà vệ sinh của trung tâm bị lún rồi đổ sụp, gần như mọi hoạt động của trung tâm ngừng hẳn.. Hiện nay, tường bao quanh trung tâm xuất hiện nhiều vết nứt khá lớn, nền gạch bông sụt lún nghiêm trọng. Bên trong tiêu điều, xơ xác, tường nhà nứt nẻ, đường lên sân khấu thì bong tróc, ổ điện hư hỏng… Nghiêm trọng hơn, cầu thang đi lên tầng trên xuất hiện nhiều vết nứt rất lớn và “chờ sập”.. Một số hình ảnh về trung tâm VH-TT huyện Đầm Dơi xuống cấp:. Trao đổi về sự cố sụp lún công trình tiền tỷ, ông Đặng Lâm Triều, Giám đốc trung tâm VH-TT huyện Đầm Dơi cho biết: “Một tuần sau khi sự cố xảy ra, ban Giám đốc phải ngừng mọi hoạt động của trung tâm, khuyến cáo người dân không ra vào, bởi rất nguy hiểm. Đồng thời, lãnh đạo trung tâm báo cáo lên UBND huyện đề xuất khắc phục và sửa chữa”.

### BKAI_RAG-00755 — chống nhiễu (`noise_bkai`)

- [ ] Nhãn đúng

**Câu hỏi:** Chiếc xe Bugatti Chiron phiên bản đặc biệt 'Zero-400-Zero' có mấy tốc độ tối đa?

**Đáp án tham chiếu:** Tốc độ tối đa của chiếc xe Bugatti Chiron phiên bản đặc biệt 'Zero-400-Zero' là 420 km/h.

**Ngữ cảnh:**

> **[1]** Đề nghị tạm dừng Lễ hội chọi trâu Đồ Sơn năm 2017. Chiều 1-7, Cục Văn hóa cơ sở (Bộ Văn hóa, Thể thao và Du lịch) có công văn hỏa tốc gửi Sở Văn hóa và Thể thao TP Hải Phòng, đề nghị tạm dừng Lễ hội chọi trâu Đồ Sơn năm 2017.. Tại vòng loại Lễ hội chọi trâu Đồ Sơn năm 2017 vào trưa 1-7, tại quận Đồ Sơn, TP Hải Phòng, đã xảy ra sự cố trâu chọi mang số 18 húc chủ trâu Đinh Xuân Hướng trên sân đấu. Lực lượng cứu hộ và người dân đã nhanh chóng đưa nạn nhân đến Bệnh viện Việt - Tiệp Hải Phòng để cấp cứu. Tuy nhiên, do bị thương quá nặng, nạn nhân đã chết vào tối cùng ngày. Ban tổ chức lễ hội bước đầu hỗ trợ gia đình ông Hướng 10 triệu đồng và quyết định dừng hai trận đấu loại còn lại.. Cục Văn hóa cơ sở đề nghị Sở Văn hóa và Thể thao TP Hải Phòng kiểm tra, rà soát công tác tổ chức Lễ hội chọi trâu Đồ Sơn năm 2017, nhất là việc bảo đảm an ninh, an toàn trong lễ hội; khi công tác chuẩn bị cho các hoạt động lễ hội chưa bảo đảm an toàn theo quy định, đề nghị báo cáo UBND thành phố Hải Phòng tạm dừng việc tổ chức lễ hội. Đồng thời, đề nghị Sở Văn hóa và Thể thao báo cáo biện pháp khắc phục hậu quả sự cố nêu trên trước ngày 5-7.
>
> **[2] ★** Vẻ đẹp sang trọng từ chiếc xe đáng mơ ước của dân mê tốc độ. Với khả năng tăng tốc 0-400 km/h, giảm tốc và dừng hẳn chỉ 42 giây trong quãng đường 3,11 km, chiếc Bugatti Chiron phiên bản đặc biệt 'Zero-400-Zero' đã thiết lập kỷ lục mới của dòng xe tốc độ siêu sang.. Chiếc Bugatti Chiron bản đặc biệt "Zero-400-Zero" của nhà sản xuất xe hơi nổi tiếng đến từ Pháp, vừa được trưng bày tại triển lãm Frankfurt Motor Show 2017.. Theo nhà sản xuất siêu xe của Pháp, kỷ lục tốc độ trên chiếc Bugatti Chiron này được thực hiện bởi tay đua Juan Pablo Montoya - nhà vô địch Formula 1 Monaco Grand Prix, 2 chức vô địch Indy 500 và 3 lần lên đỉnh vinh quang ở Daytona 24 Hours. Montoya đưa chiếc Chiron tăng tốc 0-400 km/h chỉ 32,6 giây với khoảng cách 2,62 km. Từ tốc độ 400 km/h, Chiron dừng hẳn sau 9,3 giây và khoảng cách 491 mét.. Với 2 màu đen và xanh lam chủ đạo, phiên bản đặc biệt của chiếc Bugatti Chiron hớp hồn người xem ngay từ ánh mắt đầu tiên.. Phần đầu xe với thanh cản trước, đường viền lưới tản nhiệt sơn màu xanh Bugatti Light Blue Sport. Các chi tiết màu xanh này còn được sử dụng trên cánh gió phía sau.. Ở phía sau, hệ thống ống xả bằng thép không gỉ với phần chụp pô sơn màu đen Nocturne black. Màu sơn này cũng được sử dụng cho bộ khung của đèn hậu.. Nội thất xe được phủ hoàn toàn bằng da với sự kết hợp màu đen Beluga và xanh Bugatti Light Blue Sport.. "Trái tim" của Bugatti Chiron vẫn là động cơ xăng W16, dung tích 8.0L, 4 tăng áp, sản sinh công suất tối đa 1.500 mã lực tại 6.700 vòng/phút và mô-men xoắn cực đại 1.600 Nm tại 2.000-6.000 vòng/phút.. Động cơ kết hợp với hộp số ly hợp kép 7 cấp cho khả năng tăng tốc 0-100 km/h chỉ 2,4 giây. Ở chế độ Top speed, tốc độ tối đa có thể đạt 420 km/h.. Bugatti Chiron có giá bán 2,5 triệu euro, sản xuất giới hạn 500 chiếc. Hiện 300 trong tổng số 500 chiếc đã có chủ.
>
> **[3]** Cựu hậu vệ Real Madrid bị kết án 7 tháng tù vì gian lận thuế. Cựu hậu vệ nổi tiếng của Real Madrid và Chelsea là Ricardo Carvalho vừa trở thành ngôi sao bóng đá mới nhất bị kết án vì tội gian lận thuế ở Tây Ban Nha khi bị tuyên phạt 7 tháng tù.. Carvalho bị tuyệt phạt 7 tháng tù về tội trốn thuếAFP. Theo AFP, trung vệ 39 tuổi người Bồ Đào Nha còn bị phạt 142.822 euro sau khi bị buộc tội trốn thuế số tiền 545.981 euro liên quan đến thu nhập từ bản quyền hình ảnh trong năm 2011 và 2012. Với việc nộp phạt trên, Carvalho (người đang khoác áo CLB Shanghai SIPG của Trung Quốc) không phải “bóc lịch” trong tù. Bởi theo luật pháp Tây Ban Nha, đối với người phạm tội lần đầu và lãnh mức án dưới 2 năm tù sẽ được miễn thụ án tù mà thay vào đó phải nộp phạt và hoàn trả số tiến trốn thuế.. Ronaldo (trái) có thể đối mặt với bê bối gian lận thuế REUTERS. Tương tự như các ngôi sao bóng đá khác dính bê bối thuế trước đo, việc sử dụng một công ty vỏ bọc ở British Virgin Isles mà Carvalho nhượng quyền hình ảnh của mình bị tòa án Tây Ban Nha coi là bất hợp pháp. Năm ngoái, bộ đôi của CLB Barcelona là Lionel Messi và Javier Mascherano cũng lần lượt nhận án tù 21 tháng và 1 năm sau khi bị buộc tội gian lận thuế về quyền hình ảnh. Tuy nhiên, cả hai tuyển thủ Argentina đều đồng ý nộp phạt để không phải bị giam giữ, trong đó siêu sao Messi bị phạt tiền 252.000 euro.. Carvalho (phải) là ngôi sao mới nhất ở La Liga bị buộc tội gian lận thuế Reuters. Mới đây nhất, tay săn bàn xuất sắc nhất mọi thời đại của Real Madrid là Cristiano Ronaldo trải qua phiên điều trần sơ bộ và đang đối mặt với án tù do bị cáo buộc trốn thuế 14,7 triệu euro về thu nhập bán quyền hình ảnh trong khoảng thời gian từ năm 2011 đến 2014. Nếu bị đưa ra tòa và bị kết tội, Ronaldo có thể sẽ phải chịu khoản tiền phạt ít nhất 28 triệu euro và nhận án tù lên đến 3 năm rưỡi.

### LegalRAG-03171 — chống nhiễu (`noise_legal`)

- [ ] Nhãn đúng

**Câu hỏi:** Thông tin giá thị trường của các yếu tố đầu vào để xác định chỉ số giá xây dựng phải thỏa mãn yêu cầu gì?

**Đáp án tham chiếu:** Thông tin giá thị trường của các yếu tố đầu vào phải được xác định theo các quy định của Bộ Xây dựng. Đối với giá vật liệu xây dựng, phải đảm bảo chủng loại, quy cách, nhãn mác phù hợp với khu vực xây dựng công trình và yêu cầu xác định giá vật liệu xây dựng. Đối với giá nhân công xây dựng, phải căn cứ theo đơn giá nhân công xây dựng do UBND cấp tỉnh công bố. Đối với giá ca máy và thiết bị thi công xây dựng, phải căn cứ theo giá ca máy, giá thuê máy và thiết bị thi công do UBND cấp tỉnh công bố và danh mục máy và thiết bị thi công phải được thống nhất về chủng loại, công suất và xuất xứ.

**Ngữ cảnh:**

> **[1]** 1. Phát hành thông tư/thông tư liên tịch: a) Sau khi văn bản được Lãnh đạo bộ ký ban hành, đơn vị chủ trì soạn thảo có trách nhiệm gửi Văn phòng Bộ 02 (hai) văn bản đã được ký kèm theo bản điện tử và chịu trách nhiệm về tính chính xác của bản điện tử so với bản chính của thông tư/thông tư liên tịch; b) Văn phòng Bộ có trách nhiệm vào số thông tư, đóng dấu, lưu trữ, nhân bản, gửi thông tư/thông tư liên tịch cho các cơ quan, tổ chức, cá nhân theo phần “Nơi nhận” của thông tư/thông tư liên tịch và gửi trả hồ sơ trình ký cho đơn vị chủ trì soạn thảo. 2. Đăng Công báo, đăng tải và đưa tin: a) Trong thời hạn 03 ngày kể từ ngày ký ban hành, Văn phòng Bộ có trách nhiệm gửi thông tư/thông tư liên tịch (bản giấy và bản điện tử) đến Văn phòng Chính phủ để đăng Công báo và đăng tải trên Cổng thông tin điện tử của Chính phủ, Cổng thông tin điện tử của Bộ Công Thương, trừ văn bản có nội dung thuộc bí mật nhà nước theo quy định của pháp luật về bí mật nhà nước; b) Trong thời hạn 03 ngày kể từ ngày ký ban hành, Văn phòng Bộ có trách nhiệm gửi thông tư/thông tư liên tịch đến Cục Kiểm tra văn bản quy phạm pháp luật (Bộ Tư pháp) và Vụ Pháp chế để kiểm tra theo quy định. 3. Vụ Pháp chế có trách nhiệm đăng tải toàn văn thông tư/thông tư liên tịch trên cơ sở dữ liệu quốc gia về pháp luật chậm nhất là 15 ngày kể từ ngày ký ban hành.
>
> **[2]** 1. Việc thành lập Hội đồng giám định trong lĩnh vực nông nghiệp và phát triển nông thôn được thực hiện trong trường hợp có sự khác nhau giữa kết luận giám định lần đầu và kết luận giám định lại về cùng một nội dung giám định và có yêu cầu của người trưng cầu giám định. 2. Hội đồng giám định do Bộ trưởng Bộ Nông nghiệp và Phát triển nông thôn quyết định thành lập thực hiện giám định lại lần thứ hai. 3. Thành lập Hội đồng giám định: a) Vụ Pháp chế chủ trì, phối hợp với Vụ Tổ chức cán bộ lựa chọn giám định viên tư pháp, người giám định tư pháp theo vụ việc và cán bộ, công chức thuộc Bộ có chuyên môn cao, phù hợp với nội dung trưng cầu giám định, không phải là người giám định tư pháp đã thực hiện giám định lần đầu; hoàn thiện hồ sơ trình Bộ trưởng quyết định thành lập Hội đồng; b) Hội đồng giám định gồm có ít nhất 03 thành viên là những người có chuyên môn cao và có uy tín trong lĩnh vực cần giám định. Hội đồng giám định hoạt động theo cơ chế giám định tập thể quy định tại khoản 3 Điều 28 Luật Giám định tư pháp.
>
> **[3] ★** 1. Yêu cầu về thu thập số liệu, dữ liệu để xác định cơ cấu chi phí: a) Số liệu về chi phí đầu tư xây dựng công trình như tổng mức đầu tư, dự toán xây dựng, quyết toán vốn đầu tư công trình hoàn thành (nếu có) đã được phê duyệt bao gồm chi tiết các khoản mục chi phí. b) Các chế độ, chính sách, quy định về quản lý chi phí đầu tư xây dựng công trình, sử dụng lao động, vật tư, máy và thiết bị thi công và các chi phí khác có liên quan ở thời điểm tính toán. 2. Yêu cầu về thông tin giá thị trường của các yếu tố đầu vào: a) Giá vật liệu xây dựng: Giá vật liệu xây dựng được xác định theo Thông tư hướng dẫn xác định và quản lý chi phí đầu tư xây dựng của Bộ Xây dựng. Danh mục vật liệu đưa vào tính chỉ số giá xây dựng phải được thống nhất về chủng loại, quy cách, nhãn mác. Đối với chỉ số giá xây dựng xác định cho công trình, giá vật liệu xây dựng được căn cứ theo công bố giá của địa phương. Trường hợp địa phương chưa công bố thì giá vật liệu xây dựng được thu thập trên thị trường nhưng phải đảm bảo phù hợp với khu vực xây dựng công trình, chủng loại, quy cách, nhãn mác vật liệu sử dụng cho công trình đó và các yêu cầu xác định giá vật liệu xây dựng theo Thông tư hướng dẫn xác định và quản lý chi phí đầu tư xây dựng của Bộ Xây dựng. b) Giá nhân công xây dựng được xác định theo đơn giá nhân công xây dựng do UBND cấp tỉnh công bố. Trường hợp UBND cấp tỉnh chưa công bố thì căn cứ theo phương pháp xác định giá nhân công xây dựng do Bộ Xây dựng hướng dẫn để xác định. c) Giá ca máy và thiết bị thi công xây dựng được xác định theo giá ca máy, giá thuê máy và thiết bị thi công do UBND cấp tỉnh công bố. Trường hợp UBND cấp tỉnh chưa công bố thì căn cứ theo phương pháp xác định giá ca máy và thiết bị thi công do Bộ Xây dựng hướng dẫn để xác định. Danh mục máy và thiết bị thi công đưa vào tính chỉ số giá xây dựng phải được thống nhất về chủng loại, công suất và xuất xứ. 3. Xử lý số liệu tính toán chỉ số giá xây dựng: a) Đối với các số liệu, dữ liệu để xác định cơ cấu chi phí: Việc xử lý số liệu, dữ liệu thu thập được bao gồm các công việc rà soát, kiểm tra, hiệu chỉnh lại số liệu, dữ liệu và cơ cấu dự toán chi phí. Số liệu về cơ cấu dự toán chi phí cần phải được quy đổi theo cơ cấu dự toán quy định tại thời điểm gốc. Các số liệu về tổng mức đầu tư, dự toán xây dựng công trình, quyết toán vốn đầu tư công trình hoàn thành (nếu có) phải được quy đổi về mặt bằng giá ở thời điểm gốc. b) Đối với các thông tin về giá cả các yếu tố đầu vào: các số liệu, dữ liệu thu thập về giá cả các yếu tố đầu vào cần phải được kiểm tra, rà soát, hiệu chỉnh, cụ thể: Giá các loại vật liệu xây dựng đầu vào được kiểm tra về sự phù hợp của chủng loại, quy cách, nhãn mác. Giá các loại nhân công xây dựng đầu vào được kiểm tra về sự phù hợp với loại thợ, cấp bậc thợ thực hiện công việc. Giá ca máy của các loại máy và thiết bị thi công đầu vào được kiểm tra sự phù hợp về chủng loại, công suất, xuất xứ máy.

### viQuAD-01390 — chống nhiễu (`noise_viquad`)

- [ ] Nhãn đúng

**Câu hỏi:** Độ mặn trung bình của nước biển là bao nhiêu?

**Đáp án tham chiếu:** 3,1% tới 3,8%

**Ngữ cảnh:**

> **[1]** Nước biển giàu các ion hơn so với nước ngọt. Tuy nhiên, tỷ lệ các chất hòa tan khác nhau rất lớn. Chẳng hạn, mặc dầu nước biển khoảng 2,8 lần nhiều các bicacbonat hơn so với nước sông dựa trên nồng độ phân tử gam, nhưng tỷ lệ phần trăm của bicacbonat trong nước biển trên tỷ lệ toàn bộ các ion lại thấp hơn so với tỷ lệ phần trăm tương ứng của nước sông do các ion bicacbonat chiếm tới 48% các ion có trong nước sông trong khi chỉ chiếm khoảng 0,41% các ion của nước biển. Các khác biệt như vậy là do thời gian cư trú khác nhau của các chất hòa tan trong nước biển; các ion natri và clorua có thời gian cư trú lâu hơn, trong khi các ion canxi (thiết yếu cho sự hình thành cacbonat) có xu hướng trầm lắng nhanh hơn.
>
> **[2]** Các giả thuyết khoa học về nguồn gốc của muối trong nước biển đã bắt đầu có từ thời Edmond Halley vào năm 1715, người cho rằng muối và các khoáng chất khác đã được đưa ra biển bởi các con sông, do chúng được lọc qua các lớp đất nhờ mưa. Khi ra tới biển, các muối này có thể được giữ lại và cô đặc hơn nhờ quá trình bay hơi của nước (xem Chu trình thủy học). Halley cũng lưu ý rằng một lượng nhỏ các hồ trên thế giới mà không có các lối thoát ra đại dương (như biển Chết và biển Caspi) phần lớn đều có độ chứa muối cao. Halley đặt tên cho quá trình này là "phong hóa lục địa".
>
> **[3] ★** Nước biển có độ mặn không đồng đều trên toàn thế giới mặc dù phần lớn có độ mặn nằm trong khoảng từ 3,1% tới 3,8%. Khi sự pha trộn với nước ngọt đổ ra từ các con sông hay gần các sông băng đang tan chảy thì nước biển nhạt hơn một cách đáng kể. Nước biển nhạt nhất có tại vịnh Phần Lan, một phần của biển Baltic. Biển hở mặn nhất (nồng độ muối cao nhất) là biển Đỏ (Hồng Hải), do nhiệt độ cao và sự tuần hoàn bị hạn chế đã tạo ra tỷ lệ bốc hơi cao của nước bề mặt cũng như có rất ít nước ngọt từ các cửa sông đổ vào và lượng giáng thủy nhỏ. Độ mặn cao nhất của nước biển trong các biển cô lập (biển kín) như biển Chết cao hơn một cách đáng kể.

### viQuAD-01505 — chống nhiễu (`noise_viquad`)

- [ ] Nhãn đúng

**Câu hỏi:** Dhikr trong tiếng Ả Rập mang ý nghĩa gì?

**Đáp án tham chiếu:** ký ức

**Ngữ cảnh:**

> **[1] ★** Thuật ngữ này cũng có những từ đồng nghĩa có liên quan chặt chẽ đến nó được sử dụng trong toàn thiên kinh Qur'an. Mỗi từ đồng nghĩa đều sở hữu ý nghĩa riêng biệt của nó, nhưng việc sử dụng nó có thể đồng quy với từ Qur'an trong ngữ cảnh nhất định. Những thuật ngữ này bao gồm kitāb (کتاب‎‎, sách); āyah (آية, dấu hiệu); và sūrah (سورة‎‎, kinh sách). Hai thuật ngữ sau cùng cũng đồng thời biểu thị cho sự mặc khải. Trong phần lớn văn cảnh, thường đi chung với mạo từ xác định (al-), từ này được gọi là "mạc khải" (وحي, waḥy), điều đã được "gửi xuống" (tanzīl) trong một khoảng thời gian. Những từ có liên quan khác là: dhikr (ký ức), được sử dụng để tham chiếu đến Kinh Qur'an khi mang ý nghĩa như là một lời nhắc nhở, cảnh báo. Hikmah (حكمة, trí tuệ) đôi khi đề cập đến sự mặc khải hoặc một phần của nó.
>
> **[2]** Qur’an (phát âm /kɔrˈɑːn/; tiếng Ả Rập: القرآن‎ al-qur’ān có nghĩa là "sự xướng đọc") là văn bản tôn giáo quan trọng nhất của đạo Hồi. Người Islam tin đây lời nói thiên khải cuối cùng của Thượng đế (tiếng Ả Rập: الله‎, Allah), là nguồn gốc căn bản cho đức tin và hành động của mỗi người Islam và được coi là kiệt tác hoàn hảo nhất trong văn học Ả Rập cổ điển. Kinh Qur'an được chia thành nhiều chương (surah trong tiếng Ả Rập) và mỗi surah lại được chia ra thành nhiều câu khác nhau.
>
> **[3]** Các tín đồ Islam tìn rằng những lời hiện tại trong thiên kinh Qur'an tương ứng với những gì được truyền đạt cho Muhammad và theo cách diễn tấu trong Qur'an 15:9: Nó được bảo quản trước những sửa đổi (إِنَّا نَحْنُ نَزَّلْنَا الذِّكْرَ وَإِنَّا لَهُ لَحَافِظُونَ, 'inna nahn nazzalna aldhdhikr wa'inna lah lahafizun; "Quả thật, TA đã ban Dhikr xuống và chính TA sẽ bảo quản Nó"). Người Islam xem thiên kinh Qur'an là sự hướng dẫn và những lời răn dạy, dấu hiệu của Sứ giả Muhammad và chân lý của đức tin.

### viQuAD-00620 — từ chối khi thiếu thông tin (`refusal_missing`)

- [ ] Nhãn đúng

**Câu hỏi:** Vì sao ngỗng được ví như cỗ máy xén cỏ?

**Kỳ vọng:** từ chối. Đáp án thật (nằm ở đoạn đã bỏ): khả năng vặt cỏ của ngỗng tốt hơn bò, ngỗng có thể vặt tận gốc cây cỏ, cả phần củ rễ, ngỗng ăn tạp các loại cỏ và không chê cỏ non, cỏ già, cỏ dại từ cỏ tranh đến lục bình ngỗng đều ăn được

**Ngữ cảnh:**

> **[1]** Vịt nhà được chăn nuôi tại nhiều nước Đông Nam Á khoảng vài ngàn năm trước, trong đó có Việt Nam. Vịt có rất nhiều giá trị kinh tế, chúng cung cấp cho con người thịt vịt, trứng, lông. Ngoài ra, vịt còn được dùng để nuôi nhốt như một loài chim kiểng, hay phục vụ các màn xiếc trong Sở thú. Hầu hết các loài vịt đều được thuần hóa từ loài vịt cổ xanh (Anas platyrhynchos) ở vùng Mallard. Nhiều loài vịt ngày nay có kích cỡ lớn hơn so với thủy tổ của chúng (chiều dài từ cổ đến đuôi của chúng vào khoảng 12 inch tức khoảng 30 cm). Năm 2002, theo báo cáo của Tổ chức Lương - Nông Thế giới (FAO), Trung Quốc là thị trường tiêu thụ vịt dẫn đầu thế giới, kế đến là Việt Nam và các quốc gia Đông Nam Á khác.
>
> **[2]** Gà tây nhà có nguồn gốc từ các loại gà tây rừng. Nuôi gà tây nhà nhằm mục đích cung cấp thịt gà tây. Ở Mỹ, thịt gà tây đã trở thành món ăn không thể thiếu trên bàn ăn của mỗi gia đình Mỹ dịp lễ Tạ ơn hay Giáng sinh, thịt gà tây là thực đơn chính cho cả hai dịp này. Riêng lễ Tạ ơn có hơn 46 triệu con gà phải nằm trên bàn ăn của các gia đình Mỹ, có đến 88% người Mỹ ăn gà tây vào dịp lễ Tạ ơn. Gà tây rất dễ nuôi. Nó hiền lành và chăm kiếm mồi. Món ưa thích của gà tây lại là cỏ. Gà tây ăn nhiều loại cỏ, lá khác nhau. Nó cũng ăn ngũ cốc, đậu đỗ, cám bã. Ngoài ra, nó ăn tới 30-40% là rau xanh, cỏ lác. Vì vậy, người nuôi gà tây thường chăn thả trên những bãi cỏ, những cánh đồng hoặc nuôi nhốt trong những sân chơi rộng.

*Đoạn gold đã bỏ (không đưa cho model):* Ngỗng nhà là loại gia cầm dễ nuôi, hay ăn, chóng lớn, ít mắc bệnh. Nuôi ngỗng có nhiều thuận lợi với đặc thù của ngỗng là có thể sử dụng rất hiệu quả thức ăn xanh. Con ngỗng được ví như một cỗ máy xén cỏ, khả năng vặt cỏ của ngỗng tốt hơn bò, ngỗng có thể vặt tận gốc cây cỏ, cả phần củ rễ, ngỗng ăn tạp các loại cỏ và không chê cỏ non, cỏ già, cỏ dại từ cỏ tranh đến lục bình ngỗng đều ăn được. Ngỗng chỉ ăn cỏ, ăn rau là chính, ít dùng lương thực. Nuôi trong 4-8 tháng ngỗng đã cho thu hoạch 4–7 kg. Có nhiều giống ngỗng như ngỗng trắng, ngỗng xám vằn, loại chân thấp, chân cao.

### viQuAD-01026 — từ chối khi thiếu thông tin (`refusal_adversarial`)

- [ ] Nhãn đúng

**Câu hỏi:** Ngày lễ thiêng liêng mà được sinh ra nhờ cuộc nghiên cứu nước Mỹ là ngày nào?

**Kỳ vọng:** từ chối. Đáp án gần đúng (sai) có trong tài liệu: 4 tháng 7

**Ngữ cảnh:**

> **[1]** Thuộc địa thành công đầu tiên của người Anh được thiết lập vào năm 1607 trên sông James tại Jamestown là nơi bắt đầu biên cương Mỹ. Nó suy giảm dần trong nhiều thập niên cho đến khi một làn sóng người định cư mới đến vào cuối thế kỷ 17 và lập nên một nền nông nghiệp thương mại dựa vào cây thuốc lá. Giữa cuối thập niên 1610 và cách mạng Mỹ, người Anh đã đưa đến các thuộc địa Mỹ khoảng 50 ngàn tù nhân. Một trường hợp xung đột tệ hại là vụ nổi loạn Powhatan năm 1622 tại Virginia trong đó người bản địa Mỹ giết chết hàng trăm người định cư Anh. Cuộc xung đột lớn nhất giữa người bản địa Mỹ và người định cư Anh trong thế kỷ 17 là Chiến tranh của Vua Philip tại Tân Anh,. Chiến tranh Yamasee tại Nam Carolina thì đẫm máu.
>
> **[2]** Dưới sự bảo trợ của phong trào Dân chủ Jefferson, và Dân chủ Jackson, nước Mỹ mở rộng đến vùng đất mua Louisiana và thẳng đường đến California và xứ Oregon, tìm kiếm đất rẻ cho các nông gia Yeoman và chủ nô - những người cổ vũ cho nền dân chủ và mở rộng lãnh thổ bằng giá bạo lực và khinh miệt nền văn hóa châu Âu. Sự mở rộng lãnh thổ dưới chiêu bài vận mệnh hiển nhiên là một sự bác bỏ lời khuyên của đảng Whig muốn thúc đẩy chiều sâu và hiện đại hóa nền kinh tế - xã hội hơn là việc chỉ mở rộng lãnh thổ địa lý. Chủ nghĩa nô lệ bị bãi bỏ tại tất cả các tiểu bang miền Bắc (phía bắc đường Mason-Dixon phân chia Pennsylvania và Maryland) vào năm 1804, nhưng lại phát triển mạnh tại các tiểu bang miền Nam vì nhu cầu lớn về bông vải tại châu Âu.
>
> **[3]** Cách mạng Mỹ là nguồn động lực chính của tôn giáo quốc dân Mỹ không chia giáo phái mà đã tạo hình cho chủ nghĩa yêu nước, ký ức và ý nghĩa ngày sinh của quốc gia kể từ đó. Các trận chiến không phải là trọng tâm nhưng đúng hơn là các sự kiện và con người đã được chào mừng như những biểu tượng của một số đức tin nào đó. Như các sử gia đã ghi nhận, cuộc cách mạng Mỹ đã sản sinh ra một lãnh tụ được ví như là Moses (George Washington), các nhà tiên tri (Thomas Jefferson, Tom Paine) và các thánh tử đạo (Boston Massacre, Nathan Hale) cũng như những ác quỷ (Benedict Arnold), những nơi thiêng liêng (Valley Forge, Bunker Hill), giáo lý (Tiệc trà Boston), biểu trưng (lá cờ mới), ngày lễ thiêng liêng (4 tháng 7) và một cuốn kinh thánh mà mỗi câu được nghiên cứu và áp dụng cẩn thận vào các trường hợp pháp lý hiện thời (bản Tuyên ngôn Độc lập, Hiến pháp và Đạo luật Nhân quyền).

### viQuAD-01163 — từ chối khi thiếu thông tin (`refusal_adversarial`)

- [ ] Nhãn đúng

**Câu hỏi:** Hệ thống sông Đồng Nai hay sông Cửu Long có lượng nước mặn cao hơn?

**Kỳ vọng:** từ chối. Đáp án gần đúng (sai) có trong tài liệu: sông Cửu Long

**Ngữ cảnh:**

> **[1]** Hai hệ thống sông lớn nhất trong vùng là sông Đồng Nai và sông Cửu Long. Ngược với dòng Sông Đồng Nai có lượng phù sa thấp, dòng sông Cửu Long có lượng nước đổ về trung bình khoảng 4.000 tỷ mét khối và hàng năm vận chuyển khoảng 100 triệu tấn phù sa, giữ vai trò rất quan trọng đối cho đồng bằng sông Cửu Long có diện tích 39.734 km². Cho đến nay, đồng bằng sông Cửu Long vẫn còn là một vùng đất thấp, độ cao trung bình so với mặt biển chỉ vào khoảng 5 mét. Một số khu vực như tứ giác Long Xuyên, Đồng Tháp Mười và phía tây sông Hậu đang tồn tại ở mức thấp hơn mặt biển, chính vì vậy mà hàng năm có tới 1 triệu ha bị ngâp nước mặn trong thời gian từ 2 đến 4 tháng. Các nhà nghiên cứu lịch sử về vùng đất này cho rằng, cách đây hàng triệu năm nơi này vốn là một vịnh lớn nhưng đã được bồi đắp dần bởi phù sa của sông Cửu Long.
>
> **[2]** Đất Nam Bộ còn là một vựa lúa chính, đồng thời là vựa trái cây nổi tiếng với đủ các chủng loại hoa quả miền nhiệt đới. Từ chôm chôm, vú sữa, măng cụt, sầu riêng cho đến mít, chuối, xoài, ổi, nhãn, cam, quýt... Mỗi địa phương đều có bảo tồn loại sản vật riêng, đa dạng và phong phú. Với ưu thế sông ngòi, kênh rạch chằng chịt, bưng biền ngập nước mênh mông là nơi sanh sống lý tưởng của rắn rết, cá sấu, rùa, ba ba, tôm, cá, cua, còng... và cả các loại chim chóc nữa. Nam Bộ tập trung nhiều món ăn ngon, nhiều sản vật lạ từ lâu đã đi vào kho tàng văn học dân gian.
>
> **[3]** Sau này lập thêm các tỉnh Phước Thành (1959-1965), Chương Thiện (1961), Gò Công (1963), Hậu Nghĩa (1963), Châu Đốc (1964), Bạc Liêu (1964), Sa Đéc (1966), bỏ tỉnh Côn Sơn (1965). Như vậy năm 1962, Nam phần có 24 tỉnh rồi tăng lên thành 27 tỉnh vào thời kỳ 1966-1975: Phước Lon, Bình Long, Long Khánh, Biên Hòa, Bình Dương, Bình Tuy, Phước Tuy, Gia Định và Biệt khu Thủ đô (Sài Gòn), Hậu Nghĩa, Long An, Tây Ninh, Gò Công, Định Tường, Kiến Tường, Kiến Phong, Sa Đéc, Kiến Hòa, Vĩnh Bình, Vĩnh Long, Châu Đốc, An Giang, Phong Dinh, Chương Thiện, Ba Xuyên, Bạc Liêu, Kiên Giang, An Xuyên. Tỉnh Bình Tuy sau này nhập vào tỉnh Thuận Hải, nay là địa bàn tỉnh Bình Thuận thuộc Trung Bộ.

### viQuAD-01908 — từ chối khi thiếu thông tin (`refusal_missing`)

- [ ] Nhãn đúng

**Câu hỏi:** Hiện tượng nghịch nhiệt ở Hà Nội kéo dài bao lâu?

**Kỳ vọng:** từ chối. Đáp án thật (nằm ở đoạn đã bỏ): khi gió mùa đông bắc tràn về và kéo dài cho đến khi gió thịnh hành chuyển sang hướng đông nam và lặp lại khi có đợt gió mùa mới

**Ngữ cảnh:**

> **[1]** Tỷ lệ giảm nhiệt độ môi trường ( d T / d z {\displaystyle dT/dz} thực tế) thông thường không bằng tỷ lệ giảm nhiệt độ đoạn nhiệt (hay tương ứng là d S / d z ≠ 0 {\displaystyle dS/dz\neq 0} ). Nếu không khí phía trên là ấm hơn so với dự báo bởi tỷ lệ giảm nhiệt độ đoạn nhiệt ( d S / d z > 0 {\displaystyle dS/dz>0} ) thì khi khối khí bốc lên và giãn nở, nó sẽ đạt tới độ cao mới với nhiệt độ thấp hơn so với môi trường quanh nó. Trong trường hợp này, khối khí là đặc hơn so với xung quanh nên nó có xu hướng bị chìm xuống tới độ cao ban đầu và không khí là ổn định để chống lại việc bị đẩy lên. Ngược lại, nếu không khí phía trên là lạnh hơn so với dự báo bởi tỷ lệ giảm nhiệt độ đoạn nhiệt ( d S / d z < 0 {\displaystyle dS/dz<0} ) thì khi khối khí bốc lên tới độ cao mới nó sẽ có nhiệt độ cao hơn và mật độ thấp hơn so với xung quanh và nó sẽ tiếp tục được gia tốc lên phía trên.
>
> **[2]** Khí quyển Sao Mộc cũng có tầng thấp nhất là tầng đối lưu. Sự thay đổi nhiệt độ theo chiều thẳng đứng ở Sao Mộc tương tự như với khí quyển Trái Đất. Nhiệt độ của tầng đối lưu giảm với chiều cao cho đến khi đạt mức tối thiểu ở vùng đỉnh của tầng đối lưu, tại khoảng lặng đối lưu. Trên Sao Mộc, khoảng lặng đối lưu ở vào khoảng 50 km bên trên những đám mây có thể nhìn thấy được (ở khoảng mức áp suất 1 bar), tại đó áp suất và nhiệt độ là khoảng 0,1 bar và 110 K. Bên trên tầng đối lưu, từ tầng bình lưu trở lên, nhiệt độ lại tăng lên.

*Đoạn gold đã bỏ (không đưa cho model):* Mặc dù việc nhiệt độ giảm theo độ cao là xu hướng chung trong tầng đối lưu, thực tế đôi khi có ngoại lệ, gọi là hiện tượng nghịch nhiệt. Ví dụ ở châu Nam Cực, nhiệt độ tăng khi lên cao. Một ví dụ khác, hàng năm, xung quanh Hà Nội, Việt Nam, về đầu mùa đông có những đợt nghịch nhiệt về ban đêm, thường xảy ra vài ngày sau khi gió mùa đông bắc tràn về và kéo dài cho đến khi gió thịnh hành chuyển sang hướng đông nam và lặp lại khi có đợt gió mùa mới. Trong điều kiện nghịch nhiệt, khí thải từ hoạt động công nghiệp và nông nghiệp bị ứ đọng ở tầng thấp, không tỏa đi được, do chúng lạnh và nặng hơn các lớp khí bên trên.

### viQuAD-02251 — từ chối khi thiếu thông tin (`refusal_missing`)

- [ ] Nhãn đúng

**Câu hỏi:** Nguồn nước ngọt ở Đồng Tháp Mười như thế nào?

**Kỳ vọng:** từ chối. Đáp án thật (nằm ở đoạn đã bỏ): quanh năm không bị nhiễm mặn

**Ngữ cảnh:**

> **[1]** Tỉnh Đồng Tháp nằm ở cửa ngõ của sông Tiền, có đường biên giới giáp với Campuchia có chiều dài hơn 50 km với 4 cửa khẩu, trong đó có 2 cửa khẩu quốc tế là Thường Phước và Dinh Bà. Đồng Tháp nổi tiếng với những ruộng sen, hiện diện khắp nơi ở Đồng Tháp. Ngó và hạt sen trở thành đặc sản của vùng này. Đặc biệt, ở đây có loài sen khổng lồ mà một người trưởng thành có thể đứng được trên lá sen. Ngoài ra, Đồng Tháp rất thích hợp cho loại hình du lịch sinh thái. Mùa nước nổi về, càng có lý do để khách du lịch đến với xứ sen Đồng Tháp. Nơi đây nổi tiếng với câu thơ, thể hiện tinh thần sùng bá lãnh tụ của vùng này:
>
> **[2]** Tình hình kinh tế - xã hội của tỉnh Đồng Tháp trong 9 tháng đầu năm 2012 được triển khai thực hiện trong bối cảnh khó khăn chung của kinh tế thế giới và cả nước, nhưng tình hình kinh tế -xã hội trong tỉnh vẫn duy trì và phát triển. Tổng kim ngạch xuất khẩu ước đạt 463 triệu USD, bằng 71,3% kế hoạch và tổng kim ngạch nhập khẩu ước đạt 467,4 triệu USD bằng 66,7% kế hoạch. Thực hiện vốn đầu tư xây dựng cơ bản ước đạt 1.629 tỷ đồng, huy động vốn tín dụng tăng 27,8% và dư nợ cho vay tăng 10,46% so với đầu năm. Sản lượng lúa 2 vụ đông xuân và hè thu đạt 2,6 triệu tấn, vượt kế hoạch 2,3% sản lượng, thủy sản ước đạt 334.300 tấn, bằng 79,5% kế hoạch. Về thương mại, dịch vụ, tổng mức bán lẻ hàng hóa và dịch vụ ước đạt 30.468 tỷ đồng, bằng 70,3% kế hoạch. Công tác xã hội hóa đầu tư được đẩy mạnh, tập trung vào các công trình nước sạch, vệ sinh môi trường, cầu đường nông thôn, trường học, y tế... góp phần thực hiện có hiệu quả chương trình xây dựng nông thôn mới.

*Đoạn gold đã bỏ (không đưa cho model):* Đồng Tháp Mười ở đầu nguồn sông Cửu Long, có nguồn nước mặt khá dồi dào, nguồn nước ngọt quanh năm không bị nhiễm mặn. Ngoài ra còn có hai nhánh sông Sở Hạ và sông Sở Thượng bắt nguồn từ Campuchia đổ ra sông Tiền ở Hồng Ngự. Phía nam còn có sông Cái Tàu Hạ, Cái Tàu Thượng, sông Sa Đéc… hệ thống kênh rạch chằng chịt. Đồng Tháp có nhiều vỉa nước ngầm ở các độ sâu khác nhau, nguồn này hết sức dồi dào, mới chỉ khai thác, sử dụng phục vụ sinh hoạt đô thị và nông thôn, chưa đưa vào dùng cho công nghiệp.

### expert-00561 — tích hợp nhiều tài liệu (`integration_expert`)

- [ ] Nhãn đúng

**Câu hỏi:** Cách tốt nhất để bảo vệ mong muốn của người lập di chúc là gì?

**Ý chính cần nêu (claim của dataset):**

1. Điều này liên quan đến việc chuẩn bị tài liệu và sau đó ký tên trước sự chứng kiến của các nhân chứng để đảm bảo sự rõ ràng và có chủ ý.
2. Nên nhờ luật sư về quỹ tín thác và di sản chuẩn bị di chúc để đảm bảo nó được diễn đạt chính xác, chính xác và phù hợp với luật pháp hiện hành của tiểu bang.
3. Thuê một luật sư am hiểu luật pháp của bang và có nhiều kinh nghiệm viết di chúc có thể giúp giảm thiểu rủi ro tranh chấp di chúc và đảm bảo rằng mong muốn của người lập di chúc được thực hiện đúng như mong muốn.
4. Để bảo vệ hơn nữa mong muốn của người lập di chúc, điều quan trọng là phải chọn người thi hành phù hợp, có thể là luật sư hoặc người có chuyên môn về pháp lý và tài chính, đặc biệt trong trường hợp di sản có khối lượng lớn hoặc phức tạp về mặt pháp lý.
5. Cách tốt nhất để bảo vệ mong muốn của người lập di chúc là lập di chúc bằng văn bản, có công chứng, đây là loại di chúc quen thuộc nhất và mang lại sự bảo đảm tốt nhất trước những thách thức thành công đối với mong muốn của người lập di chúc của các thành viên trong gia đình hoặc đối tác kinh doanh sau khi họ qua đời.

**Ngữ cảnh:**

> **[1] ★** Điều này liên quan đến việc chuẩn bị tài liệu và sau đó ký tên trước sự chứng kiến của các nhân chứng để đảm bảo sự rõ ràng và có chủ ý.
>
> **[2] ★** Nên nhờ luật sư về quỹ tín thác và di sản chuẩn bị di chúc để đảm bảo nó được diễn đạt chính xác, chính xác và phù hợp với luật pháp hiện hành của tiểu bang.
>
> **[3] ★** Để bảo vệ hơn nữa mong muốn của người lập di chúc, điều quan trọng là phải chọn người thi hành phù hợp, có thể là luật sư hoặc người có chuyên môn về pháp lý và tài chính, đặc biệt trong trường hợp di sản có khối lượng lớn hoặc phức tạp về mặt pháp lý.
>
> **[4] ★** Cách tốt nhất để bảo vệ mong muốn của người lập di chúc là lập di chúc bằng văn bản, có công chứng, đây là loại di chúc quen thuộc nhất và mang lại sự bảo đảm tốt nhất trước những thách thức thành công đối với mong muốn của người lập di chúc của các thành viên trong gia đình hoặc đối tác kinh doanh sau khi họ qua đời.
>
> **[5] ★** Thuê một luật sư am hiểu luật pháp của bang và có nhiều kinh nghiệm viết di chúc có thể giúp giảm thiểu rủi ro tranh chấp di chúc và đảm bảo rằng mong muốn của người lập di chúc được thực hiện đúng như mong muốn.

### expert-00702 — tích hợp nhiều tài liệu (`integration_expert`)

- [ ] Nhãn đúng

**Câu hỏi:** Tôi nên làm gì nếu phát hiện có nước rỉ rác dưới đáy bãi rác, trên mạch nước ngầm?

**Ý chính cần nêu (claim của dataset):**

1. Việc triển khai các hệ thống thu gom nước rỉ rác, chẳng hạn như lớp lót và đường ống, có thể giúp bẫy, chứa và loại bỏ nước rỉ rác khỏi bãi chôn lấp, do đó ngăn chặn nước rỉ rác thoát ra môi trường xung quanh.
2. Ngoài ra, hãy thông báo cho sở y tế công cộng và địa phương về nguy cơ tiềm ẩn để họ có thể thực hiện các biện pháp cần thiết nhằm đảm bảo an toàn cho nước uống của họ.
3. Nếu bạn phát hiện có nước rỉ rác dưới đáy bãi chôn lấp trên nguồn nước ngầm, bạn nên đảm bảo quản lý và giám sát nước rỉ rác thích hợp để ngăn ngừa ô nhiễm nước ngầm và các nguồn nước gần đó.
4. Trao đổi với các quan chức địa phương, thợ khoan giếng và thanh tra xây dựng để biết chuyên môn và hỗ trợ của họ trong việc đánh giá và giải quyết nguy cơ ô nhiễm nước ngầm tiềm ẩn.

**Ngữ cảnh:**

> **[1] ★** Ngoài ra, hãy thông báo cho sở y tế công cộng và địa phương về nguy cơ tiềm ẩn để họ có thể thực hiện các biện pháp cần thiết nhằm đảm bảo an toàn cho nước uống của họ.
>
> **[2] ★** Nếu bạn phát hiện có nước rỉ rác dưới đáy bãi chôn lấp trên nguồn nước ngầm, bạn nên đảm bảo quản lý và giám sát nước rỉ rác thích hợp để ngăn ngừa ô nhiễm nước ngầm và các nguồn nước gần đó.
>
> **[3] ★** Trao đổi với các quan chức địa phương, thợ khoan giếng và thanh tra xây dựng để biết chuyên môn và hỗ trợ của họ trong việc đánh giá và giải quyết nguy cơ ô nhiễm nước ngầm tiềm ẩn.
>
> **[4] ★** Việc triển khai các hệ thống thu gom nước rỉ rác, chẳng hạn như lớp lót và đường ống, có thể giúp bẫy, chứa và loại bỏ nước rỉ rác khỏi bãi chôn lấp, do đó ngăn chặn nước rỉ rác thoát ra môi trường xung quanh.

### expert-01161 — tích hợp nhiều tài liệu (`integration_expert`)

- [ ] Nhãn đúng

**Câu hỏi:** Tại sao một số vi khuẩn có thể gây nhiễm trùng chết người ở một số người trong khi những người khác có thể phục hồi nhanh chóng?

**Ý chính cần nêu (claim của dataset):**

1. Một số vi khuẩn gây nhiễm trùng chết người ở một số cá nhân trong khi những vi khuẩn khác phục hồi nhanh chóng do sự kết hợp của nhiều yếu tố bao gồm độc lực của vi khuẩn và hệ thống miễn dịch của người bị ảnh hưởng.
2. Nhìn chung, sự tương tác giữa độc lực của vi khuẩn và hệ thống miễn dịch của con người góp phần tạo nên mức độ nghiêm trọng và kết quả của nhiễm trùng.
3. Mặt khác, khả năng nhạy cảm của một cá nhân với nhiễm trùng do vi khuẩn có thể phụ thuộc vào khả năng hệ thống miễn dịch của họ nhận biết và loại bỏ mầm bệnh.
4. Các yếu tố có thể ảnh hưởng đến hệ thống miễn dịch bao gồm tuổi tác, di truyền, tình trạng sức khỏe tiềm ẩn và các yếu tố môi trường như chế độ ăn uống và căng thẳng.
5. Độc lực của vi khuẩn đề cập đến khả năng vi khuẩn gây nhiễm trùng và có thể bị ảnh hưởng bởi các đặc điểm như sản xuất độc tố và khả năng tránh sự phòng vệ miễn dịch của vật chủ.

**Ngữ cảnh:**

> **[1] ★** Nhìn chung, sự tương tác giữa độc lực của vi khuẩn và hệ thống miễn dịch của con người góp phần tạo nên mức độ nghiêm trọng và kết quả của nhiễm trùng.
>
> **[2] ★** Một số vi khuẩn gây nhiễm trùng chết người ở một số cá nhân trong khi những vi khuẩn khác phục hồi nhanh chóng do sự kết hợp của nhiều yếu tố bao gồm độc lực của vi khuẩn và hệ thống miễn dịch của người bị ảnh hưởng.
>
> **[3] ★** Mặt khác, khả năng nhạy cảm của một cá nhân với nhiễm trùng do vi khuẩn có thể phụ thuộc vào khả năng hệ thống miễn dịch của họ nhận biết và loại bỏ mầm bệnh.
>
> **[4] ★** Các yếu tố có thể ảnh hưởng đến hệ thống miễn dịch bao gồm tuổi tác, di truyền, tình trạng sức khỏe tiềm ẩn và các yếu tố môi trường như chế độ ăn uống và căng thẳng.
>
> **[5] ★** Độc lực của vi khuẩn đề cập đến khả năng vi khuẩn gây nhiễm trùng và có thể bị ảnh hưởng bởi các đặc điểm như sản xuất độc tố và khả năng tránh sự phòng vệ miễn dịch của vật chủ.

### expert-01268 — tích hợp nhiều tài liệu (`integration_expert`)

- [ ] Nhãn đúng

**Câu hỏi:** Hệ thống AI thay đổi tần suất như thế nào trong quá trình cập nhật và có bao nhiêu nguyên tắc được đưa vào trong quá trình mã hóa hệ thống AI?

**Ý chính cần nêu (claim của dataset):**

1. Tuy nhiên, nhìn chung, các nhà phát triển tuân theo các nguyên tắc đạo đức nhất định, chẳng hạn như sự công bằng, minh bạch, trách nhiệm và an toàn khi thiết kế hệ thống AI.
2. Ngoài ra, có một số nguyên tắc và hướng dẫn về AI được các tổ chức khác nhau xuất bản, chẳng hạn như Nguyên tắc AI của Asilomar, trong đó nêu ra 23 nguyên tắc chính để nghiên cứu và phát triển AI.
3. Các bản cập nhật có thể diễn ra hàng tuần, hàng tháng hoặc thậm chí hàng ngày, với những cải tiến và cải tiến liên tục được thực hiện để phù hợp với những tiến bộ và cải tiến trong lĩnh vực này.
4. Tần suất cập nhật cho hệ thống AI khác nhau tùy thuộc vào hệ thống cụ thể, mục đích của nó và yêu cầu của nhà phát triển.
5. Về số lượng nguyên tắc được đưa vào trong quá trình mã hóa hệ thống AI, nó lại phụ thuộc vào hệ thống và mục đích của nó.

**Ngữ cảnh:**

> **[1] ★** Tần suất cập nhật cho hệ thống AI khác nhau tùy thuộc vào hệ thống cụ thể, mục đích của nó và yêu cầu của nhà phát triển.
>
> **[2] ★** Tuy nhiên, nhìn chung, các nhà phát triển tuân theo các nguyên tắc đạo đức nhất định, chẳng hạn như sự công bằng, minh bạch, trách nhiệm và an toàn khi thiết kế hệ thống AI.
>
> **[3] ★** Các bản cập nhật có thể diễn ra hàng tuần, hàng tháng hoặc thậm chí hàng ngày, với những cải tiến và cải tiến liên tục được thực hiện để phù hợp với những tiến bộ và cải tiến trong lĩnh vực này.
>
> **[4] ★** Ngoài ra, có một số nguyên tắc và hướng dẫn về AI được các tổ chức khác nhau xuất bản, chẳng hạn như Nguyên tắc AI của Asilomar, trong đó nêu ra 23 nguyên tắc chính để nghiên cứu và phát triển AI.
>
> **[5] ★** Về số lượng nguyên tắc được đưa vào trong quá trình mã hóa hệ thống AI, nó lại phụ thuộc vào hệ thống và mục đích của nó.

### expert-01386 — tích hợp nhiều tài liệu (`integration_expert`)

- [ ] Nhãn đúng

**Câu hỏi:** Theo luật ISSHO, các công ty dịch thuật phải có chuyên gia dịch từ tiếng nước ngoài sang tiếng mẹ đẻ của họ. Hãy tưởng tượng bạn làm việc cho một công ty dịch thuật và tiếng mẹ đẻ của bạn là tiếng Anh, nhưng bạn được yêu cầu dịch TỪ tiếng Anh sang tiếng nước ngoài. Bạn nên làm gì và điều gì sẽ phục vụ tốt nhất nhu cầu của khách hàng?

**Ý chính cần nêu (claim của dataset):**

1. Trong trường hợp công ty thiếu người dịch nói được tiếng mẹ đẻ theo yêu cầu, sẽ phù hợp nếu thảo luận về khả năng hợp tác với người bản xứ hoặc người dịch khác thành thạo ngôn ngữ đích để đảm bảo chất lượng và độ chính xác của bản dịch.
2. Trong tình huống bạn làm việc cho một công ty dịch thuật và tiếng mẹ đẻ của bạn là tiếng Anh, nhưng bạn được yêu cầu dịch từ tiếng Anh sang tiếng nước ngoài, cách hành động tốt nhất là thông báo cho chủ lao động hoặc người quản lý dự án của bạn về ngôn ngữ đó yêu cầu và khả năng ngôn ngữ của bạn.
3. Theo luật ISSHO (Tiêu chuẩn quốc tế về tuyển chọn các tổ chức nhân đạo), các công ty dịch thuật phải tuyển dụng các chuyên gia dịch từ tiếng nước ngoài sang tiếng mẹ đẻ của họ.
4. Hỗ trợ quá trình dịch thuật bằng cách hiệu đính và chỉnh sửa bởi người bản ngữ sẽ giúp duy trì tiêu chuẩn cao và bảo vệ lợi ích của khách hàng.
5. Vì chuyên môn của bạn là dịch từ tiếng nước ngoài sang tiếng Anh, nên yêu cầu giao công việc dịch thuật cho một chuyên gia có tiếng mẹ đẻ là ngôn ngữ đích.
6. Điều này sẽ đảm bảo bản dịch chất lượng cao nhất cho dự án và sẽ phục vụ tốt nhất nhu cầu của khách hàng bằng cách tuân thủ các tiêu chuẩn ngành và duy trì năng lực ngôn ngữ ở mức độ cao.

**Ngữ cảnh:**

> **[1] ★** Điều này sẽ đảm bảo bản dịch chất lượng cao nhất cho dự án và sẽ phục vụ tốt nhất nhu cầu của khách hàng bằng cách tuân thủ các tiêu chuẩn ngành và duy trì năng lực ngôn ngữ ở mức độ cao.
>
> **[2] ★** Trong tình huống bạn làm việc cho một công ty dịch thuật và tiếng mẹ đẻ của bạn là tiếng Anh, nhưng bạn được yêu cầu dịch từ tiếng Anh sang tiếng nước ngoài, cách hành động tốt nhất là thông báo cho chủ lao động hoặc người quản lý dự án của bạn về ngôn ngữ đó yêu cầu và khả năng ngôn ngữ của bạn.
>
> **[3] ★** Theo luật ISSHO (Tiêu chuẩn quốc tế về tuyển chọn các tổ chức nhân đạo), các công ty dịch thuật phải tuyển dụng các chuyên gia dịch từ tiếng nước ngoài sang tiếng mẹ đẻ của họ.
>
> **[4] ★** Hỗ trợ quá trình dịch thuật bằng cách hiệu đính và chỉnh sửa bởi người bản ngữ sẽ giúp duy trì tiêu chuẩn cao và bảo vệ lợi ích của khách hàng.
>
> **[5] ★** Vì chuyên môn của bạn là dịch từ tiếng nước ngoài sang tiếng Anh, nên yêu cầu giao công việc dịch thuật cho một chuyên gia có tiếng mẹ đẻ là ngôn ngữ đích.
>
> **[6] ★** Trong trường hợp công ty thiếu người dịch nói được tiếng mẹ đẻ theo yêu cầu, sẽ phù hợp nếu thảo luận về khả năng hợp tác với người bản xứ hoặc người dịch khác thành thạo ngôn ngữ đích để đảm bảo chất lượng và độ chính xác của bản dịch.

## 5. Ghi chú kiểm tay

<!-- m6-notes: phần dưới dòng này là ghi chú viết tay; scripts/m6_build_eval_set.py giữ nguyên -->

**Lượt 1 (trước khi chạy model trên dev).** Người kiểm: Claude (AI). Người dùng xác nhận ngày 2026-12-26,
giữ cả 7 câu còn phân vân ở bảng dưới.

Cách đọc:
- Câu đối kháng: đọc câu hỏi và đoạn văn chứa đáp án gần đúng của cả 69 câu `is_impossible` của val, rồi đọc đủ ngữ
  cảnh của các câu được chọn. Loại 33 câu (tính cả câu chưa tới lượt xét).
- Thiếu tài liệu: đọc câu hỏi, đáp án thật, mọi đoạn còn lại và đoạn đã bỏ.
- Chống nhiễu: đọc câu hỏi, đáp án, đủ đoạn gold; đoạn nhiễu chỉ đọc phần đầu (~160 ký tự), phần còn lại dựa vào quy
  tắc tự động "không chứa đáp án".
- Tích hợp: đọc câu hỏi và mọi claim.

Câu giữ lại nhưng còn phân vân (người dùng nên xem trước):

| Câu | Vì sao phân vân | Vì sao vẫn giữ |
|---|---|---|
| expert-01386 | ý 3 lặp lại tiền đề của câu hỏi và giải nghĩa sai "ISSHO" | các ý còn lại trả lời đúng câu hỏi |
| expert-00362 | ý 1, 2 là số liệu phê chuẩn có thể đã cũ | vẫn chấm được "đã nêu hay chưa" |
| viQuAD-00129 | "hành tinh" thay cho "loài bản địa" là khác biệt nhỏ | tài liệu không nói về khôi phục cả hành tinh |
| viQuAD-00409 | không nêu nước nào (Síp) | tài liệu không so với đại học châu Âu, Bắc Mỹ |
| viQuAD-01026 | "nghiên cứu nước Mỹ" nghe gượng (gốc: "cách mạng Mỹ") | là đổi chi tiết rõ ràng, tài liệu không có đáp án |
| viQuAD-01721 | không nêu thư viện nào | vẫn trả lời được theo nghĩa chung |
| viQuAD-02097 | đoạn gold không nói đây là thành công "lớn nhất" | là thành tựu Vật lý duy nhất được nêu |
