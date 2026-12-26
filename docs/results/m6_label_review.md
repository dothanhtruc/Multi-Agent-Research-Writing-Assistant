# M6 — Kiểm tay nhãn bộ eval

Sinh bởi `scripts/m6_build_eval_set.py`: split `test` của `sailor2/Vietnamese_RAG`, seed 42, fingerprint `8794494f0ecdf3a4…`. Bộ câu đầy đủ: `docs/results/m6_eval_set.json`. Quy tắc chọn: `src/eval/eval_set.py`; cách kiểm và lý do loại: `src/eval/review.py`; quyết định: `docs/design-decisions.md` mục 10.

Kiểm tay làm trước khi chạy bất kỳ model nào trên test. Câu bị loại thì câu kế tiếp theo thứ tự xáo được xét thay, nên việc loại tay không đổi thứ tự của các câu khác.

## 1. Số câu theo loại con

| Nhóm | Loại con | Ứng viên | Đoạn gốc khác nhau | Loại tay (khi duyệt) | Bỏ vì trùng đoạn | Chọn | Chế độ |
|---|---|---:|---:|---:|---:|---:|---|
| từ chối khi thiếu thông tin | `refusal_adversarial` | 57 | 51 | 15 | 1 | 17 | given, retrieved |
| từ chối khi thiếu thông tin | `refusal_missing` | 114 | 95 | 1 | 1 | 16 | given |
| chống nhiễu | `noise_viquad` | 148 | 117 | 4 | 1 | 12 | given, retrieved, closedbook |
| chống nhiễu | `noise_bkai` | 62 | 62 | 0 | 0 | 11 | given, retrieved, closedbook |
| chống nhiễu | `noise_legal` | 22 | 18 | 0 | 0 | 11 | given, retrieved, closedbook |
| tích hợp nhiều tài liệu | `integration_expert` | 81 | 81 | 6 | 0 | 33 | given, retrieved, closedbook |

Tổng: 100 câu (chống nhiễu 34, từ chối khi thiếu thông tin 33, tích hợp nhiều tài liệu 33).

## 2. Câu bị loại khi kiểm tay (33)

| Câu | Lý do |
|---|---|
| expert-00266 | claim là lời dẫn của hệ thống gốc ('Tôi đã tìm kiếm câu hỏi của bạn...'), chỉ còn 2 ý thật |
| expert-00430 | claim là mảnh câu bị cắt ('...một số tiến bộ mới nhất ... là', '...chẳng hạn') |
| expert-00464 | claim là mảnh câu và câu hỏi ngược ('Mục đích và quy mô của quá trình hấp phụ của bạn là gì?') |
| expert-00580 | claim là mảnh câu ('Các giải pháp khả thi cho vấn đề này bao gồm') |
| expert-00981 | claim nói Heidegger sẽ nói gì với Van Gogh, câu hỏi lại hỏi Van Gogh sẽ nói gì với Heidegger |
| expert-01299 | claim lẫn mảnh câu thừa do dịch ('Có thể là phình động mạch chủ bụng', 'Có thể tiên lượng sai') |
| viQuAD-00073 | đối kháng gượng: 'quy trình hướng dẫn' và 'quy trình khoan dẫn' chỉ khác do lỗi dịch |
| viQuAD-00413 | câu hỏi hỏng: đảo chữ + lỗi chính tả ('dân chủ được bầu một cách công sản'), người đọc vẫn hiểu là hỏi Moldova và Nepal |
| viQuAD-00446 | đối kháng gượng: 'đặt sự cai trị lên các thị trấn lân cận' là diễn đạt lại của 'sát nhập các khu vực từ các thị trấn lân cận' |
| viQuAD-00530 | phân vân: 'đem ra sáp nhập' và 'trao đổi Le Havre để lấy Calais' gần nghĩa trong câu hỏi hỏng |
| viQuAD-00583 | đối kháng gượng: đoạn [1] có kết quả bầu cử Quốc hội 1936 ('Các đảng viên Dân chủ cũng thắng lớn, ... đa số lớn hơn tại cả hai viện lập pháp của Quốc hội') |
| viQuAD-00637 | đối kháng gượng: 'Bà' trong đoạn văn chính là Tymieniecka, đoạn văn trả lời được người được giới thiệu |
| viQuAD-00743 | phân vân: một đoạn khác cùng bài nói vi điều khiển giá thấp 'trở nên rất hấp dẫn để xây dựng các hệ thống chuyên dụng', trả lời được một phần câu hỏi về thiết bị điều khiển |
| viQuAD-00748 | đối kháng gượng: 'hệ thống tiện ích hơn' gần như diễn đạt lại 'hệ thống phức tạp hơn' |
| viQuAD-00807 | đối kháng gượng: 'được phát triển' và 'thành lập' gần nghĩa, đoạn văn trả lời được |
| viQuAD-00874 | đối kháng gượng: đoạn văn ghi 'Phía Bắc và Tây Bắc tỉnh có vùng núi cao thuộc dãy Vọng Phu' |
| viQuAD-00975 | câu hỏi hỏng, và đoạn văn có nêu đóng góp của nhóm Bourbaki cho sự công nhận |
| viQuAD-01001 | phân vân: 'nước mưa rơi xuống phía dưới lưu vực' gần với 'nước đi vào hệ thống nước ngầm bên dưới' |
| viQuAD-01165 | đối kháng gượng: một đoạn khác cùng bài liệt kê 'Biệt khu Thủ đô (Sài Gòn)' thời 1966–1975, trả lời được tên gọi thời chiến |
| viQuAD-01211 | đối kháng gượng: đoạn văn nêu đúng các công cụ phụ trợ (trình biên dịch, hợp dịch, liên kết) |
| viQuAD-01251 | phân vân: 'nghiên cứu của người Do Thái' trong tiếng Việt cũng đọc được là 'nghiên cứu về người Do Thái' |
| viQuAD-01279 | câu hỏi hỏng ('loại bỏ chủ thể đó với môi trường'), người đọc vẫn hiểu là hỏi đặc điểm phân biệt |
| viQuAD-01282 | thiếu tài liệu gượng: đoạn còn lại nói nhu cầu 'mang tính tương đối', 'là một hệ thống phức tạp, nhiều tầng lớp', đủ để trả lời vì sao khó định nghĩa cụ thể |
| viQuAD-01460 | lỗi dữ liệu: '1990s' và '1000s' chỉ khác do lỗi chép số |
| viQuAD-01494 | đối kháng gượng: 'được thay đổi từ tiếng nước nào' gần với 'bắt nguồn từ tiếng Hy Lạp' |
| viQuAD-01566 | đối kháng gượng: đoạn văn ghi 'câu chuyện đó là cơ sở cho vở opera của ... Grétry' |
| viQuAD-01765 | đối kháng gượng: chỉ đảo trật tự câu, đoạn văn vẫn trả lời được cơ sở của giả thuyết |
| viQuAD-01840 | tiền đề sai: Chu Nguyên Chương lật đổ triều Nguyên và lập triều Minh, câu hỏi lại hỏi năm 'thành lập triều Nguyên' |
| viQuAD-01873 | đối kháng gượng: đoạn văn trả lời đúng câu hỏi (dùng từ của bộ phận khác, thường là động từ) |
| viQuAD-01874 | câu hỏi hỏng: 'Danh từ hunger của tiếng Pháp là tính từ gì của tiếng Anh?' không rõ hỏi gì |
| viQuAD-01944 | câu hỏi gượng: quan hệ 'trước khi kiên quyết chống lại phương Tây' không có trong đoạn văn, tham chiếu chỉ là câu tuyên bố đường lối |
| viQuAD-02231 | phân vân: 'ở ngôi đền lớn' có thể là lỗi dịch của 'ở quy mô khổng lồ' |
| viQuAD-02232 | đối kháng gượng: đoạn văn nói Óc Eo là một địa điểm được đề xuất cho cảng Cattigara |

## 3. Danh sách câu

Gold = vị trí đoạn gold trong ngữ cảnh cho sẵn (sau khi xáo); token = ước lượng của ngữ cảnh đó.

| # | Câu | Loại con | Câu hỏi | Đáp án / ý chính | Gold | Token |
|---:|---|---|---|---|---|---:|
| 1 | viQuAD-00024 | `refusal_adversarial` | Những vị tướng tôn vinh ông như thế nào? | (đáp án gần đúng, sai) một trong những chiến lược gia quân sự vĩ đại nhất trong lịch sử nhân loại | — | 1259 |
| 2 | viQuAD-00190 | `refusal_adversarial` | Người ta chụp được những người vượt biển trong tình cảnh như thế nào? | (đáp án gần đúng, sai) những người chạy trốn được thả xuống từ các ngôi nhà lân cận bằng dây làm từ tấm vải trải giường | — | 1047 |
| 3 | viQuAD-00227 | `refusal_adversarial` | Công ty quan hệ công chúng Hill and Knowlton bị thiệt hại với số tiền bao nhiêu? | (đáp án gần đúng, sai) 11 triệu dollar | — | 1208 |
| 4 | viQuAD-00414 | `refusal_adversarial` | Đâu là nơi phát hiện dấu tích sớm nhất của những chú hà mã lùn và voi lùn trên đảo Síp? | (đáp án gần đúng, sai) Aetokremnos | — | 1065 |
| 5 | viQuAD-00442 | `refusal_adversarial` | Những khu vực ảnh hưởng đến chính trị của Hà Lan thuộc thành phố nào? | (đáp án gần đúng, sai) The Hague | — | 728 |
| 6 | viQuAD-00692 | `refusal_adversarial` | Tại Hà Nam thì giữa số người đi làm và số người không có việc làm tại đại bàn thì số lượng bên nào sẽ nhiều hơn? | (đáp án gần đúng, sai) số nhân khẩu có hộ khẩu trên địa bàn | — | 1193 |
| 7 | viQuAD-00867 | `refusal_adversarial` | Tác phẩm Grundrisse được tái bản năm nào? | (đáp án gần đúng, sai) năm 1941 | — | 1207 |
| 8 | viQuAD-01406 | `refusal_adversarial` | Vào năm 1642, để không nổi giận nhà vua Charles I đã làm gì? | (đáp án gần đúng, sai) dẫn một toán binh sĩ trang bị đầy đủ khí giới, xông vào Toà Nhà Quốc hội để bắt 5 dân biểu hàng đầu | — | 952 |
| 9 | viQuAD-01418 | `refusal_adversarial` | Cuộc diễu hành toàn quốc ở Pháp kéo dài 1 ngày trong tháng 2 năm 2015 diễn ra với mục đích gì? | (đáp án gần đúng, sai) để tưởng niệm các nạn nhân của vụ tấn công Charlie Hebdo, vụ nổ súng tại Montrouge, và cuộc khủng hoảng con tin Porte de Vincennes, đồng thời lên tiếng ủng hộ cho tự do ngôn lu… | — | 1162 |
| 10 | viQuAD-01549 | `refusal_adversarial` | Lãnh tụ Đa số của Viện dân biểu Hoa Kỳ được bầu cử bởi cơ quan nào? | (đáp án gần đúng, sai) Viện dân biểu | — | 976 |
| 11 | viQuAD-02006 | `refusal_adversarial` | Chức vụ của Yukos là gì? | (đáp án gần đúng, sai) Chủ tịch công ty dầu mỏ Yukos | — | 1285 |
| 12 | viQuAD-02133 | `refusal_adversarial` | Giữa hai năm 2013 và 2014, NYU huy động được nhiều sinh viên hơn vào năm nào? | (đáp án gần đúng, sai) 2014 | — | 1240 |
| 13 | viQuAD-02137 | `refusal_adversarial` | Vào những năm 1960, nơi nào trở thành trung tâm của thế hệ âm nhạc UK? | (đáp án gần đúng, sai) Quảng trường Washington | — | 1061 |
| 14 | viQuAD-02139 | `refusal_adversarial` | Những kĩ sư là sinh viên Trường Sông Hudson sống xung quanh địa điểm nào? | (đáp án gần đúng, sai) Quảng trường Washington | — | 1061 |
| 15 | viQuAD-02206 | `refusal_adversarial` | Habsburg được kính trọng bởi những nhân vật nào? | (đáp án gần đúng, sai) được lãnh đạo bởi các giáo sĩ dòng Tên | — | 643 |
| 16 | viQuAD-02269 | `refusal_adversarial` | Trong tranh hang động của Tây Ban Nha, biểu tượng đồng hồ cát tượng trưng cho điều gì? | (đáp án gần đúng, sai) một người đàn ông đã kết hôn | — | 717 |
| 17 | viQuAD-02284 | `refusal_adversarial` | Loài Anaconda Mexico thuộc bộ gì?? | (đáp án gần đúng, sai) Bộ Caudata | — | 1165 |
| 18 | viQuAD-00018 | `refusal_missing` | Vì sao Leonidas khuyên Alexandros tiết kiệm các gia vị trong lễ tế thần? | (đáp án thật, đoạn đã bỏ) chúng ta chẳng có nhiều | — | 1018 |
| 19 | viQuAD-00050 | `refusal_missing` | Vì sao antimon từng được sử dụng để điều trị bệnh sán màng? | (đáp án thật, đoạn đã bỏ) Một lượng nhỏ có thể giết chết sinh vật ký sinh mà không gây ra các thương tổn cho bệnh nhân | — | 452 |
| 20 | viQuAD-00393 | `refusal_missing` | Đối với các cuộc gọi đường dài sẽ có các mã gọi như thế nào? | (đáp án thật, đoạn đã bỏ) mã dài | — | 774 |
| 21 | viQuAD-00776 | `refusal_missing` | Quý Ly được phong làm Tể tướng năm mấy? | (đáp án thật, đoạn đã bỏ) Năm 1387 | — | 496 |
| 22 | viQuAD-00870 | `refusal_missing` | Kết quả của việc hệ thống y tế cơ sở được đầu tư và phát triển là gì? | (đáp án thật, đoạn đã bỏ) góp phần làm giảm áp lực cho bệnh viện tuyến trên và tạo thuận tiện trong chăm sóc sức khỏe của người dân ở cấp cơ sở | — | 774 |
| 23 | viQuAD-00943 | `refusal_missing` | Việc làm nào của nhà vua đã khiến cho các tướng Pháp phẫn nộ? | (đáp án thật, đoạn đã bỏ) bỏ Hà Lan thuộc Tây Ban Nha | — | 797 |
| 24 | viQuAD-00951 | `refusal_missing` | Quyển sách nào ghi lại những tình cảm nảy sinh trong lòng dân chúng sau việc hành quyết Louis XVI? | (đáp án thật, đoạn đã bỏ) Histoire de la Révolution Française của Michelet và nhất là quyển Histoire des Girondins của Alphonse de Lamartine | — | 496 |
| 25 | viQuAD-00958 | `refusal_missing` | Hạm đội Pháp đạt thanh tựu nào khi vừa đến Mỹ? | (đáp án thật, đoạn đã bỏ) hạm đội Pháp chiếm giữ các đảo nhỏ như Tobago và Grenada | — | 840 |
| 26 | viQuAD-01157 | `refusal_missing` | Năm 1975, Nam phần bao gồm những tỉnh nào? | (đáp án thật, đoạn đã bỏ) Phước Lon, Bình Long, Long Khánh, Biên Hòa, Bình Dương, Bình Tuy, Phước Tuy, Gia Định và Biệt khu Thủ đô (Sài Gòn), Hậu Nghĩa, Long An, Tây Ninh, Gò Công, Định Tường, Kiến T… | — | 467 |
| 27 | viQuAD-01184 | `refusal_missing` | Nước ở vùng cận Nam Cực có nhiệt độ như thế nào so với dòng chảy Nam Cực? | (đáp án thật, đoạn đã bỏ) tương đối ấm | — | 688 |
| 28 | viQuAD-01192 | `refusal_missing` | Cuộc họp hội nghị quốc tế đầu tiên của IHB diễn ra khi nào? | (đáp án thật, đoạn đã bỏ) ngày 24 tháng 7 năm 1919 | — | 688 |
| 29 | viQuAD-01193 | `refusal_missing` | Ranh giới đi qua mũi nào ở đảo King? | (đáp án thật, đoạn đã bỏ) Wickham | — | 512 |
| 30 | viQuAD-01436 | `refusal_missing` | Năm 2004, Pháp có bao nhiêu người da trắng? | (đáp án thật, đoạn đã bỏ) 51 triệu người Da trắng (85% dân số) | — | 795 |
| 31 | viQuAD-01537 | `refusal_missing` | Theo hệ thống đăng ký hộ khẩu thì những người di cư sẽ bị hạn chế về điều gì? | (đáp án thật, đoạn đã bỏ) tiếp cận nhà ở, cơ sở giáo dục và các lợi ích công cộng khác | — | 1400 |
| 32 | viQuAD-02297 | `refusal_missing` | Năm thành lập của Đại học Quốc vương Saud là gì? | (đáp án thật, đoạn đã bỏ) năm 1957 | — | 582 |
| 33 | viQuAD-02309 | `refusal_missing` | Cách chế biến món kho? | (đáp án thật, đoạn đã bỏ) ướp tẩm gia vị, rang qua hoặc rán sơ sau đó đổ nước xăm xắp và đun khoảng 1 tiếng cho cạn nước | — | 720 |
| 34 | viQuAD-00015 | `noise_viquad` | Alexandros qua đời vào ngày nào? | 10 tháng 6, 323 TCN | 3 | 1018 |
| 35 | viQuAD-00069 | `noise_viquad` | Phát minh nào được phát minh tại Birmingham? | Động cơ hơi nước công nghiệp | 1 | 1304 |
| 36 | viQuAD-00348 | `noise_viquad` | Giai đoạn suy thoái của nền kinh tế khi Cuba không còn nhận được các khoản trợ cấp của Liên Xô được gọi là gì? | Giai đoạn Đặc biệt tại Cuba | 2 | 1259 |
| 37 | viQuAD-00410 | `noise_viquad` | Thông báo nào được đưa ra bởi Cộng hòa Síp sau khi hoàn thành xâm lược và hiếm đóng lãnh thổ miền bắc Thỗ Nhĩ Kỳ? | toàn bộ cảng vào ở miền bắc bị đóng cửa | 1 | 1004 |
| 38 | viQuAD-00615 | `noise_viquad` | Bài diễn văn chính trị của Washington gửi cho công chúng có nội dung chủ yếu là gì? | cảnh báo chống lại sự ảnh hưởng của ngoại quốc trong các vấn đề đối nội và sự can thiệp của Mỹ trong các vấn đề của châu Âu | 1 | 929 |
| 39 | viQuAD-00680 | `noise_viquad` | Tỉnh Hà Nam có những điểm du lịch sinh thái nào thu hút khách du lịch? | Khu du lịch đền Trúc thờ vị anh hùng Lý Thường Kiệt và Ngũ Động Thi Sơn là quả núi năm hang nối liền nhau cách thành phố Phủ Lý 7 km | 4 | 1289 |
| 40 | viQuAD-00705 | `noise_viquad` | Lý do nào đã giúp cho Trịnh Châu phát triển trở thành trung tâm giao thông lớn? | Việc xây dựng và mở rộng tuyến Đường sắt Bình Hán (thông xe năm 1906) và đường sắt Long Hải (thông xe đoạn Khai Phong-Lạc Dương năm 1910 | 2 | 1188 |
| 41 | viQuAD-01056 | `noise_viquad` | Gandhi lần đầu tiên áp dụng nguyên tắc chấp trì chân lý khi nào? | Tại một cuộc biểu tình lớn được tổ chức tại Johannesburg vào tháng 9 | 3 | 1103 |
| 42 | viQuAD-01376 | `noise_viquad` | Xu hướng của người Kanak là như thế nào? | vị thế kinh tế-xã hội thấp hơn so với người gốc Âu và những người định cư khác | 4 | 819 |
| 43 | viQuAD-01428 | `noise_viquad` | Ai là người thành lập Viện hàn lâm Hoàng gia về Hội hoạ và Điêu khắc vào năm 1648? | Jean-Baptiste Colbert | 3 | 795 |
| 44 | viQuAD-01660 | `noise_viquad` | Từ bang Texas muốn qua được tiểu bang Nuevo León của México cần phải đi qua ranh giới tự nhiên nào? | sông Rio Grande | 3 | 760 |
| 45 | viQuAD-02002 | `noise_viquad` | Công lao lớn nhất của Putin đã làm cho liên bang Nga là gì? | phục hồi sức mạnh của nước Nga sau những năm cầm quyền hỗn loạn của Boris Yeltsin | 3 | 1394 |
| 46 | BKAI_RAG-00028 | `noise_bkai` | Giá tính trước bạ của những loại xe sang nhất như thế nào và người mua phải nộp bao nhiêu tiền trước bạ khi đăng ký? | Giá tính trước bạ của những loại xe sang nhất như sau: McLaren 650S Spider có giá tính trước bạ là 22,02 tỷ đồng và Bentley Flying Spur có giá tính trước bạ là 19,5 tỷ đồng. Người mua McLaren 650S Sp… | 1 | 1642 |
| 47 | BKAI_RAG-00114 | `noise_bkai` | Ai là những người có mặt tại thảm đỏ lễ trao giải VTV Awards 2017? | NSND Hoàng Dũng, NSƯT Trung Anh, Hồng Đăng, Đan Lê, Nhã Phương, Bảo Thanh, Hoa hậu Đỗ Mỹ Linh, NSƯT Công Lý, MC Thanh Vân, NTK Đức Hùng và những người khác. | 1 | 1440 |
| 48 | BKAI_RAG-00221 | `noise_bkai` | Bị cáo Nguyễn Minh Thu đã chi bao nhiêu tiền lãi ngoài cho lãnh đạo lọc hóa dầu Bình Sơn? | Nguyễn Minh Thu đã chi gần 19 tỉ đồng lãi ngoài cho lãnh đạo lọc hóa dầu Bình Sơn. | 3 | 1768 |
| 49 | BKAI_RAG-00394 | `noise_bkai` | Manchester City đang làm gì để đưa Alexis Sanchez về với sân Etihad? | Manchester City đã xác nhận việc đài thọ Sanchez với mức lương 400.000 bảng/tuần và sẵn sàng trả Arsenal 60 triệu bảng để có được tiền đạo 28 tuổi. | 2 | 1532 |
| 50 | BKAI_RAG-00476 | `noise_bkai` | Số lượng người Việt Nam ở thành phố Jeonju, Hàn Quốc là bao nhiêu? | 10.321 người | 3 | 1587 |
| 51 | BKAI_RAG-00647 | `noise_bkai` | Lionel Messi đã thực hiện hành động gì trước khi lên đường đến Paris dự buổi lễ trao giải Quả bóng Vàng 2017? | Lionel Messi đã thực hiện hành động xỏ háng 'trộm' Busquets trên sân tập trước khi lên đường đến Paris dự buổi lễ trao giải Quả bóng Vàng 2017. | 2 | 1009 |
| 52 | BKAI_RAG-00661 | `noise_bkai` | Những ai là các ngôi sao tấn công của đội Hà Nội? | Các ngôi sao tấn công của đội Hà Nội bao gồm Quang Hải, Văn Quyết, Thành Lương và Moses. | 3 | 1533 |
| 53 | BKAI_RAG-00874 | `noise_bkai` | Tại sao Na Uy đình chỉ xuất khẩu vũ khí cho UAE? | Na Uy đã tạm thời thu hồi giấy phép xuất khẩu vũ khí sang UAE do lo ngại những loại vũ khí này có thể được sử dụng trong cuộc xung đột tại Yemen, mặc dù không có bằng chứng cho thấy các loại vũ khí v… | 4 | 1769 |
| 54 | BKAI_RAG-00886 | `noise_bkai` | Tại sao Anh quyết định cấm bán ô tô chạy bằng xăng và diesel từ năm 2040? | Anh quyết định cấm bán ô tô chạy bằng xăng và diesel từ năm 2040 nhằm làm sạch không khí của đất nước. Động cơ chạy bằng xăng và diesel là 'nguyên nhân gây ra nhiều vấn đề về sức khỏe, đẩy nhanh biến… | 2 | 1769 |
| 55 | BKAI_RAG-00953 | `noise_bkai` | Vì sao vi khuẩn Enterococcus gây nguy hiểm và có thể gây tử vong cho hơn 1500 người mỗi năm? | Vi khuẩn Enterococcus gây nguy hiểm vì nó gây ra hơn 66.000 trường hợp nhiễm khuẩn mỗi năm và số người tử vong do nhiễm khuẩn này lên tới khoảng 1500 người. Nó cũng là tác nhân gây ra nhiễm trùng tại… | 2 | 1480 |
| 56 | BKAI_RAG-01007 | `noise_bkai` | CĐV Everton đã gây ra sự việc gì trong trận đấu với Lyon và họ đang đối mặt với án phạt nào? | CĐV Everton đã gây ra sự việc ẩu đả trong trận đấu với Lyon. Một CĐV đã đánh vào thủ môn người Bồ Đào Nha Anthony Lopes và người đội trưởng Ashley Williams cũng đánh vào bụng Anthony Lopes. Theo lời… | 1 | 1797 |
| 57 | LegalRAG-00243 | `noise_legal` | Xuất khẩu vật liệu hạt nhân nguồn phải đảm bảo những yêu cầu nào? | Xuất khẩu vật liệu hạt nhân nguồn phải đảm bảo các yêu cầu sau: 1. Có tài liệu chứng minh xuất xứ; 2. Kiện hàng phải được đóng gói, dán nhãn theo quy định về vận chuyển an toàn; 3. Trường hợp xuất kh… | 4 | 1407 |
| 58 | LegalRAG-00537 | `noise_legal` | Điều kiện để giảm tối đa 01 năm thời gian chấp hành án cho người cải tạo không giam giữ từ năm 2020? | Người cải tạo không giam giữ từ năm 2020, đã lập công, đã quá già yếu hoặc bị bệnh hiểm nghèo, đã chấp hành được một phần tư thời hạn án phạt, có thể được xét giảm thời hạn chấp hành án, mức giảm mỗi… | 1 | 1144 |
| 59 | LegalRAG-00837 | `noise_legal` | Chủ đầu tư có thẩm quyền điều tra về sự cố máy móc trong công trình xây dựng không? | Không, chỉ riêng trường hợp sự cố về máy, thiết bị không thuộc danh mục máy, thiết bị có yêu cầu nghiêm ngặt sử dụng trong thi công xây dựng công trình và không làm bị thương nặng hoặc gây chết người… | 1 | 1326 |
| 60 | LegalRAG-00915 | `noise_legal` | Phụ cấp đối với quân nhân được bổ nhiệm chức vụ chỉ huy đơn vị dự bị động viên | Quân nhân được bổ nhiệm giữ chức vụ chỉ huy đơn vị dự bị động viên từ tiểu đội trưởng hoặc tương đương trở lên được hưởng phụ cấp trách nhiệm quản lý đơn vị và thôi hưởng phụ cấp quy định tại khoản 1… | 3 | 1789 |
| 61 | LegalRAG-01239 | `noise_legal` | Doanh thu cho thuê nhà là 88 triệu/năm thì có phải đóng lệ phí môn bài? | Không phải đóng lệ phí môn bài do doanh thu hàng năm từ 100 triệu đồng trở xuống được miễn lệ phí môn bài. | 3 | 1793 |
| 62 | LegalRAG-01696 | `noise_legal` | Trách nhiệm của thuyền viên bị nạn, người biết sự việc và người có liên quan đến vụ tai nạn lao động hàng hải là gì? | Thuyền viên bị nạn, người biết sự việc và người có liên quan đến vụ tai nạn lao động hàng hải có trách nhiệm khai báo trung thực, đầy đủ tất cả những tình tiết mà mình biết về những sự việc có liên q… | 1 | 1681 |
| 63 | LegalRAG-01751 | `noise_legal` | Mức vốn vay mà nước cho phép người lao động tại các huyện nghèo xuất khẩu lao động được vay là bao nhiêu? | Mức vốn vay tối đa là bằng 100% chi phí người lao động đóng theo hợp đồng đưa người lao động đi làm việc ở nước ngoài đã ký với doanh nghiệp, tổ chức sự nghiệp và không phải thực hiện bảo đảm tiền va… | 4 | 1406 |
| 64 | LegalRAG-01774 | `noise_legal` | Quy định việc thẩm định, đánh giá kiến thức về ATTP đối với cơ sở sản xuất, kinh doanh thực phẩm nông, lâm thủy sản? | Việc thẩm định, đánh giá kiến thức về an toàn thực phẩm đối với cơ sở sản xuất, kinh doanh thực phẩm nông, lâm thủy sản được thực hiện bằng bộ câu hỏi trắc nghiệm gồm 30 câu, trong đó có 20 câu về nộ… | 2 | 1567 |
| 65 | LegalRAG-02062 | `noise_legal` | Có gương chiếu hậu bên trái vẫn xử phạt? | Có, nếu gương chiếu hậu bên trái không có tác dụng thì sẽ bị phạt từ 100.000 đồng đến 200.000 đồng. | 3 | 1657 |
| 66 | LegalRAG-02427 | `noise_legal` | Nghĩa vụ cấp dưỡng của con đối với cha mẹ | Con đã thành niên không sống chung với cha, mẹ vẫn có nghĩa vụ cấp dưỡng cho cha, mẹ trong trường hợp cha, mẹ không có khả năng lao động và không có tài sản để tự nuôi mình. | 2 | 1636 |
| 67 | LegalRAG-03104 | `noise_legal` | Hộ kinh doanh cá thể nộp hồ sơ nhận trợ cấp Covid-19 tại cơ quan nào? | Hộ kinh doanh cá thể nộp hồ sơ nhận trợ cấp Covid-19 tại Ủy ban nhân dân cấp xã. | 4 | 1358 |
| 68 | expert-00091 | `integration_expert` | PPI nào không nên dùng cùng với clopidogrel? | 3 ý: Thay vào đó, các PPI thay thế như pantoprazole, lansoprazole hoặc rabeprazole có thể được sử dụng cùng với clopidogrel vì chúng ít có khả năng ức chế CYP2C19 hơn. / Không nên dùng omeprazole cùn… | tất cả | 146 |
| 69 | expert-00125 | `integration_expert` | Một bệnh nhân có biểu hiện tâm trạng thấp, mất ngủ và anhedonia. Sau khi đánh giá, họ tiết lộ các giai đoạn tâm trạng tăng cao, bốc đồng và giảm bớt sự ức chế.… | 6 ý: Các triệu chứng hưng cảm bao gồm tâm trạng phấn chấn, tăng năng lượng, giảm nhu cầu ngủ và hành vi bốc đồng, trong khi các triệu chứng trầm cảm bao gồm tâm trạng thấp, thiếu năng lượng, mất ngủ… | tất cả | 457 |
| 70 | expert-00183 | `integration_expert` | Overfitting là gì và làm cách nào để tránh nó? | 4 ý: Có nhiều phương pháp khác nhau để tránh trang bị quá mức, chẳng hạn như chính quy hóa, xác thực chéo, dừng sớm, cắt tỉa, v.v.. / Rất tiếc, khi điều này xảy ra, thuật toán không thể thực hiện chí… | tất cả | 174 |
| 71 | expert-00322 | `integration_expert` | Làm thế nào người ta có thể phân biệt được văn bản tiếng Ireland thời trung cổ là tiếng Ireland cổ hay tiếng Ireland trung đại? | 4 ý: Ví dụ: Tiếng Ireland cổ có hệ thống **đột biến ban đầu** và **đại từ gắn liền** phức tạp hơn tiếng Ireland trung đại. / Một cách khác là xem lại chính tả và cấu trúc ngữ pháp của văn bản, vì tiế… | tất cả | 247 |
| 72 | expert-00517 | `integration_expert` | Chất lỏng ion có phải là lựa chọn thay thế tốt cho dung môi hữu cơ nếu xét đến tác động tiềm ẩn của chúng đối với môi trường, sinh vật và con người? | 6 ý: Các dung môi xanh, chẳng hạn như chất lỏng ion (IL), chất lỏng siêu tới hạn, chất lỏng cận tới hạn và dung môi eutectic sâu, đang được phát triển để thay thế các dung môi nguy hiểm bằng các đặc… | tất cả | 408 |
| 73 | expert-00638 | `integration_expert` | Căng thẳng có thể gây ra những cơn đau tâm lý ở mức độ nào? | 4 ý: Căng thẳng có thể gây ra những cơn đau tâm lý đáng kể, vì các yếu tố sức khỏe cảm xúc và tinh thần có thể dẫn đến sự khó chịu về thể chất, kéo dài cơn đau hoặc tăng cường độ của cơn đau. / Căng… | tất cả | 270 |
| 74 | expert-00673 | `integration_expert` | Mô hình Chuẩn không chứa đủ các hiện tượng vi phạm CP để giải thích sự bất đối xứng baryon. Giả sử sự tồn tại của những hiện tượng như vậy. Bạn có thể đề xuất… | 6 ý: Những thí nghiệm này có thể mang lại kết quả hướng tới các nguồn vi phạm CP bổ sung, có thể được sử dụng để nâng cao hiểu biết của chúng ta về tính bất đối xứng baryon. / Điều quan trọng cần lưu… | tất cả | 319 |
| 75 | expert-00717 | `integration_expert` | Thuốc kháng sinh thường được dùng cho những bệnh nhân bị nhiễm trùng do vi khuẩn hoặc nấm. Còn những bệnh thường do virus gây ra thì sao? | 4 ý: Đối với bệnh nhân bị nhiễm virus, bác sĩ có thể khuyến nghị các phương pháp điều trị bao gồm thuốc không kê đơn để kiểm soát triệu chứng và trong trường hợp sử dụng kháng sinh, chỉ nên dùng khi… | tất cả | 290 |
| 76 | expert-00871 | `integration_expert` | Kế toán sẽ bị thay thế bởi hệ thống AI? | 6 ý: Do đó, mặc dù AI có thể sẽ thay đổi các phương pháp kế toán và thay thế một số nhiệm vụ nhất định, nhưng việc thay thế hoàn toàn kế toán viên không được hỗ trợ một cách thuyết phục bởi thông tin… | tất cả | 371 |
| 77 | expert-00912 | `integration_expert` | Cách tốt nhất để quản lý kỳ vọng của các bên liên quan khi thực hiện một chiến dịch tiếp thị là gì? | 6 ý: Ví dụ: nếu bạn đang quản lý nhiều dự án, tổ chức hiệu quả có thể giúp hợp lý hóa việc liên lạc và thực hiện thành công công việc theo tiêu chuẩn của các bên liên quan. / Cách tốt nhất để quản lý… | tất cả | 363 |
| 78 | expert-00913 | `integration_expert` | Tại sao một số thương hiệu nhất định chỉ muốn liên quan đến việc đắt tiền? | 5 ý: Những thương hiệu như vậy thường được săn đón không chỉ vì chúng đắt tiền mà việc sở hữu chúng còn thể hiện nhân cách của một người. / Những thương hiệu này đóng vai trò đại diện cho phong cách… | tất cả | 272 |
| 79 | expert-00957 | `integration_expert` | Dân tộc của chúng ta có ảnh hưởng đến cơ hội sống của chúng ta không? | 4 ý: Cũng có bằng chứng cho thấy vai trò của các thể chế xã hội có thể không phải lúc nào cũng tích cực và đôi khi có thể có lợi cho những người có quyền lực, có thể tác động đến các cơ hội dành cho… | tất cả | 246 |
| 80 | expert-00968 | `integration_expert` | Giả sử Vương quốc Anh gia nhập lại EU, lợi ích kinh tế tiềm năng của việc này là gì? | 3 ý: Các công ty Anh sau đó có thể một lần nữa trở thành thành viên của Thị trường chung châu Âu (EU) hoặc Khu vực kinh tế châu Âu và gia nhập lại Liên minh thuế quan với Thổ Nhĩ Kỳ. / Việc tái gia n… | tất cả | 184 |
| 81 | expert-01111 | `integration_expert` | Trường phái tư tưởng cổ điển nào của Hồi giáo Sunni có thể được coi là tiến bộ nhất? | 3 ý: Tuy nhiên, cần lưu ý rằng thuật ngữ "cấp tiến" mang tính chủ quan và mỗi trường phái tư tưởng trong Hồi giáo Sunni đều có những đặc điểm và đóng góp riêng cho luật học Hồi giáo. / Trong số các t… | tất cả | 216 |
| 82 | expert-01150 | `integration_expert` | Tại sao mọi người coi thường nhân viên y tế? | 5 ý: Những người khác có thể thấy các nhân viên y tế tuyến đầu, chẳng hạn như y tá và kỹ thuật viên, đang thực hiện các công việc phổ thông hoặc tầm thường. / Mọi người có thể coi thường nhân viên y… | tất cả | 307 |
| 83 | expert-01211 | `integration_expert` | Khi chuẩn bị một đối tượng đồ họa để in, có tính đến việc nó sẽ bị cắt, bạn nên hoàn thiện tài liệu như thế nào? | 4 ý: Việc thêm những bước hoàn thiện này sẽ đảm bảo đường cắt sạch sẽ, chuyên nghiệp và bản in cuối cùng bóng bẩy. / Dấu cắt hay còn gọi là dấu cắt, là những đường được định vị ở các góc của đối tượn… | tất cả | 178 |
| 84 | expert-01222 | `integration_expert` | Máy tính xách tay nào được sản xuất trong 2 năm qua có giá trị đồng tiền tốt nhất với những đặc điểm tốt nhất trong tầm giá 700-1000$? | 4 ý: Acer Swift 3 cũng có màn hình IPS 14 inch Full HD (1920 x 1080) và chạy trên hệ điều hành Windows 10 Home. / Acer Swift 3 (2020) được coi là một trong những máy tính xách tay đáng tiền nhất tron… | tất cả | 186 |
| 85 | expert-01227 | `integration_expert` | Người không có một quả thận có thể dùng ibuprofen được không? | 4 ý: Những loại thuốc này có khả năng gây tổn thương thận, đặc biệt ở những người bị suy giảm chức năng thận. / Những người chỉ có một quả thận nên tham khảo ý kiến chuyên gia chăm sóc sức khỏe trước… | tất cả | 187 |
| 86 | expert-01287 | `integration_expert` | Nếu trẻ không thể nói được âm 's' thì có thể thay đổi được không? | 3 ý: Nhà nghiên cứu bệnh học về ngôn ngữ-ngôn ngữ (SLP) có thể đánh giá và chẩn đoán khó khăn, sau đó lập kế hoạch điều trị có mục tiêu để giải quyết các nhu cầu cụ thể của trẻ. / Có, nếu trẻ gặp khó… | tất cả | 162 |
| 87 | expert-01291 | `integration_expert` | Liệu chúng ta có khỏe mạnh hơn nếu chuyển từ hệ thống chăm sóc sức khỏe phản ứng sang hệ thống phòng ngừa? | 4 ý: Bằng cách đầu tư vào chăm sóc phòng ngừa, các cá nhân có thể gặp ít bệnh mãn tính hơn, giảm tỷ lệ nhập viện và ít cần điều trị y tế nâng cao hơn. / Việc chuyển từ hệ thống chăm sóc sức khỏe phản… | tất cả | 223 |
| 88 | expert-01300 | `integration_expert` | Giả sử tôi có một phụ nữ 30 tuổi có khả năng sinh con và bị mụn trứng cá để lại sẹo nặng. Cô ấy đáng được điều trị bằng isotretinoin nhưng từ chối dùng biện ph… | 6 ý: Nếu bệnh nhân tiếp tục từ chối sử dụng biện pháp tránh thai, nên cân nhắc các liệu pháp thay thế để điều trị mụn trứng cá nặng, chẳng hạn như kháng sinh đường uống, liệu pháp nội tiết tố hoặc ph… | tất cả | 433 |
| 89 | expert-01308 | `integration_expert` | Tôi tìm thấy một loại protein biểu hiện ở cả người và Pseudomonas aeruginosa. Chúng có cấu trúc protein khá giống nhau nhưng trình tự và chức năng hoàn toàn kh… | 6 ý: Hiện tượng cấu trúc protein giống nhau với trình tự và chức năng hoàn toàn khác nhau có thể xảy ra do quá trình tiến hóa hội tụ, là sự tiến hóa độc lập của các đặc điểm tương tự ở các loài thuộc… | tất cả | 407 |
| 90 | expert-01377 | `integration_expert` | Tôi có một lớp học Montessori với 6 học sinh. Một trong số đó đang thể hiện những kỹ năng cao ở trình độ nghệ thuật nhưng thay vào đó, bố mẹ cô lại muốn cô phá… | 5 ý: Trong lớp học Montessori, mục đích là đáp ứng nhu cầu và sở thích cá nhân của từng trẻ đồng thời tôn trọng mối quan tâm của phụ huynh. / Ngoài ra, việc duy trì liên lạc cởi mở với phụ huynh và c… | tất cả | 265 |
| 91 | expert-01379 | `integration_expert` | Khoảng cách tối thiểu giữa các tuabin gió từ các công viên gió khác nhau là bao nhiêu? | 3 ý: Cuối cùng, khoảng cách tối thiểu được xác định bởi các yếu tố như tiếng ồn, bóng nhấp nháy, tác động trực quan và các cân nhắc về an toàn / Khoảng cách tối thiểu giữa các tuabin gió từ các công… | tất cả | 192 |
| 92 | expert-01401 | `integration_expert` | Kỹ thuật tốt nhất để điều trị cho vận động viên bằng tâm lý học thể thao là gì? | 3 ý: Không có kỹ thuật "tốt nhất" nào để điều trị cho vận động viên bằng tâm lý học thể thao, vì cách tiếp cận hiệu quả nhất phụ thuộc vào nhu cầu, mục tiêu của từng vận động viên và các vấn đề cụ th… | tất cả | 224 |
| 93 | expert-01455 | `integration_expert` | Được biết, nguy cơ mắc bệnh tăng theo tuổi tác, làm sao ngày nay chúng ta lại thấy số ca mắc bệnh cao hơn ở những người trẻ tuổi? | 3 ý: Ngoài ra, việc tiếp xúc với ô nhiễm, hóa chất và các yếu tố môi trường khác cũng có thể làm tăng nguy cơ mắc bệnh ở người trẻ tuổi. / Bằng chứng đã chỉ ra rằng việc thích nghi với các thói quen… | tất cả | 200 |
| 94 | expert-01457 | `integration_expert` | Biện pháp tránh thai bầu nào khi phụ nữ không thể dùng estrogen? | 3 ý: Các lựa chọn tránh thai không chứa estrogen khác bao gồm dụng cụ tử cung (DCTC), que tránh thai và thuốc tiêm. / Phương pháp tránh thai được lựa chọn khi người phụ nữ không thể dùng estrogen là… | tất cả | 146 |
| 95 | expert-01606 | `integration_expert` | Kế hoạch chỉ huy và kiểm soát là gì? | 3 ý: Kế hoạch C2 được thiết kế để cung cấp các hướng dẫn rõ ràng cho việc ra quyết định, phân bổ nguồn lực, liên lạc và phối hợp giữa các phòng ban hoặc đơn vị khác nhau trong một tổ chức, cũng như v… | tất cả | 254 |
| 96 | expert-01615 | `integration_expert` | Mặc dù thực tế là IPCC được thành lập vào năm 1988, nhưng một số nghiên cứu đã chỉ ra rằng hơn 50% tổng lượng khí thải carbon trong lịch sử đã được thải ra kể… | 6 ý: Lượng khí thải carbon tiếp tục gia tăng kể từ năm 1988 cho thấy thiếu các chính sách hiệu quả và hành động phối hợp toàn cầu để chống biến đổi khí hậu. / Thực tế này nhấn mạnh rằng mặc dù Ủy ban… | tất cả | 406 |
| 97 | expert-01667 | `integration_expert` | Làm thế nào để nói rằng tôi không muốn làm việc với một bệnh nhân đã từng hung hăng với tôi trong quá khứ? | 4 ý: Yêu cầu phân công lại hoặc thay đổi nhóm chăm sóc cho bệnh nhân cụ thể, nhấn mạnh sự cần thiết phải duy trì môi trường làm việc tích cực và an toàn cho cả bạn và bệnh nhân. / Giải thích tình huố… | tất cả | 220 |
| 98 | expert-01709 | `integration_expert` | Từ những phân tích được thực hiện trước khi thiết kế chiến dịch, các thành viên trong nhóm đã đạt được những kết quả khác nhau và qua những kết quả khác nhau n… | 6 ý: Ưu tiên giao tiếp cởi mở, phân tích kỹ lưỡng và hiểu biết đầy đủ về rủi ro và lợi ích liên quan đến từng chiến dịch là rất quan trọng trong việc đưa ra lựa chọn phù hợp nhất cho sự thành công lâ… | tất cả | 404 |
| 99 | expert-01758 | `integration_expert` | Độ phong phú Helium và Deuterium từ quá trình tổng hợp hạt nhân Big Bang sẽ thay đổi như thế nào nếu có 4 họ neutrino thay vì 3? | 6 ý: Họ neutrino thứ tư sẽ dẫn đến những dự đoán về độ nhiều helium và deuterium sẽ sai lệch so với các giá trị quan sát được, khiến cho việc tồn tại một họ neutrino bổ sung như vậy ít có khả năng hơ… | tất cả | 373 |
| 100 | expert-01769 | `integration_expert` | Những người theo chủ nghĩa tình huống là ai? | 6 ý: Những nhân vật chủ chốt trong phong trào Tình huống bao gồm Guy Debord, Asger Jorn và Raoul Vaneigem. / Những người theo chủ nghĩa Tình huống đã đóng một vai trò quan trọng trong các cuộc biểu t… | tất cả | 328 |

## 4. Mẫu kiểm tay (15 câu, 5 câu mỗi nhóm, chọn theo seed)

Đủ ngữ cảnh đúng như đưa cho model ở chế độ ngữ cảnh cho sẵn. ★ = đoạn gold. Đánh dấu ô kiểm và ghi chú ở mục 5.

### BKAI_RAG-00114 — chống nhiễu (`noise_bkai`)

- [x] Nhãn đúng

**Câu hỏi:** Ai là những người có mặt tại thảm đỏ lễ trao giải VTV Awards 2017?

**Đáp án tham chiếu:** NSND Hoàng Dũng, NSƯT Trung Anh, Hồng Đăng, Đan Lê, Nhã Phương, Bảo Thanh, Hoa hậu Đỗ Mỹ Linh, NSƯT Công Lý, MC Thanh Vân, NTK Đức Hùng và những người khác.

**Ngữ cảnh:**

> **[1] ★** Dàn sao Việt "tay trong tay" trên thảm đỏ VTV Awards 2017. Tối 7/9, dàn sao Việt đã rộn ràng quy tụ tại thảm đỏ lễ trao giải Ấn tượng VTV (VTV Awards) 2017. Nhiều nghệ sĩ bày tỏ sự xúc động trước tình cảm của khán giả yêu mến mình.. Tối 7/9, Lễ trao giải Ấn tượng VTV (VTV Awards) đã chính thức diễn ra. Đây là giải thưởng dành cho những người làm truyền hình, những cá nhân, tổ chức đã và đang đóng góp cho sự phát triển của Đài Truyền hình Việt Nam. Khác với năm ngoái, chương trình năm nay được tổ chức và thực hiện tại thủ đô Hà Nội.. Xuất hiện tại thảm đỏ lễ trao giải là hàng loạt những gương mặt nghệ sĩ đang được yêu thích nhất hiện nay như: NSND Hoàng Dũng, NSƯT Trung Anh, Hồng Đăng, Đan Lê, Nhã Phương, Bảo Thanh, Hoa hậu Đỗ Mỹ Linh, NSƯT Công Lý, MC Thanh Vân, NTK Đức Hùng... Sự "đổ bộ" của các sao Việt đã thu hút đông đảo chú ý của những người có mặt.. NTK Đức Hùng.. NTK Đức Hùng cùng NSƯT Công Lý.. NSND Hoàng Dũng cùng NTK Đức Hùng.. Thanh Bạch nhí nhảnh cùng Đức Hùng.. Diễn viên Hồng Đăng, NTK Đức Hùng và NSƯT Trung Anh.. DV Hồng Đăng. HH Mỹ Linh.. NSND Hoàng Dũng.. DV Nhã Phương khoe vai trần gợi cảm.. Nhã Phương vui vẻ đọ sắc cùng HH Mỹ Linh.. Đạo diễn bộ phim Kong: Skull Island.. Bảo Anh và Thanh Hương.. NSƯT Công Lý và bạn gái.. Vợ chồng đạo diễn Khải Anh - Đan Lê.. DV Bảo Thanh đi cùng ông xã.. MC Thành Trung.. NSƯT Kim Oanh rạng rỡ tại VTV Ấn tượng.
>
> **[2]** Siwon và Changmin cực điển trai trong ngày xuất ngũ. Sáng 18-8, thành viên Changmin nhóm nhạc DBSK và Siwon của nhóm Super Junior Hàn Quốc đã xuất ngũ sau 2 năm, chính thức trở về với vòng tay của người hâm mộ.... Ngay từ sáng sớm rất đông người hâm mộ đã có mặt tại sở cảnh sát Seoul Metropolitan để chào đón 2 nam ca sĩ trở lại Xe sang đến đón Siwon và Changmin cũng được chuẩn bị kỹ càng Không để các fan chờ lâu, khoảng hơn 9h (theo giờ Hàn), hai nam ca sĩ đã xuất hiện vô cùng điển trai trước sự chào đón nồng nhiệt của người hâm mộ Các nam thần thanh lịch với đồng phục quân ngũ Vẫy tay chào người hâm mộ Luôn tươi cười trước mọi ánh nhìn Sau đó hai nam ca sĩ chào người hâm mộ ...và cảm ơn họ đã luôn chờ đợi trong suốt gần 2 năm qua Changmin trông rắn rỏi hơn Còn Siwon nam tính và vẫn điển trai như ngày nào. Ngay từ sáng sớm rất đông người hâm mộ đã có mặt tại sở cảnh sát Seoul Metropolitan để chào đón 2 nam ca sĩ trở lại. Xe sang đến đón Siwon và Changmin cũng được chuẩn bị kỹ càng. Không để các fan chờ lâu, khoảng hơn 9h (theo giờ Hàn), hai nam ca sĩ đã xuất hiện vô cùng điển trai trước sự chào đón nồng nhiệt của người hâm mộ. Các nam thần thanh lịch với đồng phục quân ngũ. Vẫy tay chào người hâm mộ. Luôn tươi cười trước mọi ánh nhìn. Sau đó hai nam ca sĩ chào người hâm mộ. ..và cảm ơn họ đã luôn chờ đợi trong suốt gần 2 năm qua. Changmin trông rắn rỏi hơn. Còn Siwon nam tính và vẫn điển trai như ngày nào
>
> **[3]** Á hậu Huyền My được fan Nhật nồng nhiệt chào đón. . Xuất hiện tại thảm đỏ Liên hoan phim Quốc tế Okinawa diễn ra ở Nhật Bản mới đây, Á hậu Huyền My đã thu hút sự chú ý của giới truyền thông và khán giả yêu mến điện ảnh.. Vừa qua, Á hậu Huyền My đã có mặt tại Nhật Bản cùng với vợ chồng nam ca sĩ Lý Hải, Minh Hà để tham gia Liên hoan phim quốc tế Okinawa.. Cô và vợ chồng Lý Hải được ban tổ chức tháp tùng để tham dự sự kiện thảm đỏ.. Á hậu Huyền My đại diện Việt Nam tham dự Liên hoan phim Quốc tế Okinawa lần thứ 9 với tư cách Á hậu Việt Nam và là diễn viên trong một bộ phim hợp tác với Myanmar mang tên 'Cây cầu trên mây'.. Lần đầu tới Nhật Bản tham dự sự kiện, Á hậu Huyền My đã thu hút rất nhiều sự chú ý của giới truyền thông và người dân nơi đây.. Á hậu nhận được sự chào đón nồng nhiệt của người hâm mộ tại Nhật Bản.. Cô dành nhiều thời gian để ký tặng cho các fans có mặt tại thảm đỏ.. Huyền My được kênh truyền thông Nhật Bản quan tâm phỏng vấn.. Trong phim này, Huyền My tham gia đóng cặp cùng Nay Toe - một nam diễn viên nổi tiếng từng đoạt giải Myanmar Academy Awards 2009.. Hiện nay, Huyền My đã nhận được nhiều lời mời đóng phim từ các nhà sản xuất, làm phim trong và ngoài nước nhưng cô vẫn đang cân nhắc để chọn cho mình kịch bản thích hợp.. Sau khi sự kiện kết thúc, Huyền My chia sẻ cô sẽ cùng mẹ khám phá đất nước Nhật Bản trong vài ngày và sau đó sẽ có chuyến đi Hawaii để nghỉ ngơi trước khi bước vào cuộc thi Miss Grand International 2017 sắp tới.. Theo TPO

### BKAI_RAG-00874 — chống nhiễu (`noise_bkai`)

- [x] Nhãn đúng

**Câu hỏi:** Tại sao Na Uy đình chỉ xuất khẩu vũ khí cho UAE?

**Đáp án tham chiếu:** Na Uy đã tạm thời thu hồi giấy phép xuất khẩu vũ khí sang UAE do lo ngại những loại vũ khí này có thể được sử dụng trong cuộc xung đột tại Yemen, mặc dù không có bằng chứng cho thấy các loại vũ khí và đạn dược do Na Uy sản xuất được sử dụng tại Yemen. Tuy nhiên, nguy cơ này là không thể loại trừ do sự tham gia của UAE trong chiến dịch quân sự tại Yemen.

**Ngữ cảnh:**

> **[1]** Môtô BMW R-nite-T 'đồng nát' giá gần 600 triệu ở Sài Gòn. Chiếc môtô BMW R-nite-T được một xưởng độ tại Sài Gòn khoác lên mình dàn áo rỉ sét mang đậm phong cách "đồng nát" nhưng đầy cá tính.. Một chiếc môtô BMW R-nine-T xuất hiện tại một xưởng độ tại TP HCM với lớp sơn bị "hoen rỉ" gây nhiều chú ý. Tuy nhiên nếu lại gần và quan sát kĩ hơn, bạn sẽ thấy chiếc xe "hàng nát" này thực chất chỉ là được dán lại decal bên ngoài trông giống một chiếc xe đã cũ nát.. Khác với trào lưu dán decal đổi màu ay tem đấu đơn thuần thời gian qua của những người chơi xe. Chủ nhân của chiếc BMW R nineT độ này đã nghĩ ra một cách chơi táo bạo hơn, dán toàn bộ chiếc xe bằng decal "rỉ sét", vừa thể hiện phong cách chơi độc đáo đồng thời cũng làm chiếc xe trở nên "kỳ lạ" hơn khi xuất hiện trên đường phố.. Những người không rành khi nhìn chiếc xe này sẽ tưởng là nó đã cũ lắm rồi, lớp sơn có nhiều chõ bị rỉ sét, phai màu và "dơ dáy" như vừa mới đi cày đâu đó về. Nhiều người còn cho rằng chủ nhân của chiếc xe này thích phong cách trong bộ phim truyền hình "Walking Dead" của Mỹ, một bộ phim viễn tưởng nói về loài người phải trốn chạy và chiến đấu với những thây ma - xác sống.... BMW R nineT là dòng naked bike được hãng xe Đức giới thiệu ra thị trường từ 2013, như một dấu mốc cho quá trình 90 năm sản xuất môtô. Được lấy cảm hứng thiết kế từ dòng xe cafe racer, nên không khó nhận ra nhiều đường nét cổ điển ở mẫu xe này. Mặc dù vậy đây vẫn được đánh giá là một trong những mẫu môtô đẹp nhất trên thị trường hiện nay.. R nineT có chiều cao yên 785 mm, kích thước dài, rộng, cao của xe lần lượt 2.220 x 890 x 1.265 mm, yên xe hơi cao về phía sau. Xe sở hữu khối động cơ boxer đặc trưng của BMW, xy-lanh nằm ngang, dung tích 1.170 phân khối, công suất 110 mã lực tại 7.750 vòng/phút và mô-men xoắn cực đại 119 Nm tại 6.000 vòng/phút.. Không có các chi tiết cầu kỳ, chiếc vẫn giữ được vẻ đẹp nguyên bản, đồng thời mang đậm chất "đồng nát" đầy cá tính khiến nhiều người đi đường phái ngoái nhìn. Được biết, mẫu xe này đang được phân phối chính hãng tại thị trường Việt Nam với giá bán cho phiên bản mới nhất khoảng gần 600 triệu đồng.
>
> **[2]** Vui nhộn: Gerard Pique bị cầu thủ nhí ngó lơ. Một khoảnh khắc vui nhộn giữa trung vệ Gerrard Pique của câu lạc bộ Barcelona và một cầu thủ nhí đã được ghi lại khi Pique tham dự tuần lễ quốc tế FCB Escola lần thứ tư.
>
> **[3]** 'Lộ diện' hình ảnh của Mercedes AMG GT4 tại giải Spa Francorchamps. Mercedes sẽ chính thức đưa thành viên mới nhất của họ ra mắt trong 24h thi đấu tại giải đua xe lâu đời Spa Francorchamps.. GT4 được sản xuất dựa trên nền tảng chiếc AMG GT-R và nó được ra đời nhằm mục đích cạnh tranh với các mẫu xe khác cùng phân khúc. Đồng thời, Mercedes sẽ cung cấp chiếc xe cho những khách hàng tham gia giải đua đến cuối năm.. Sức mạnh của GT4 nằm ở động cơ V8 với dung tích 4.0 lít có thể sản sinh công suất 510 mã lực cùng với mô-men xoắn cực đại 600Nm.. Đi kèm với xe là một hộp số 6 cấp liên tục. Tuy nhiên sự khác biệt lại đến từ những chi tiết về ngoại thất. AMG GT-R có gầm và thân xe được làm từ hỗn hợp nhôm và sợi carbon và một khung xe nhôm nhẹ và cứng. Phần nắp ca-pô và cản phía trước thì được làm bằng composite.. Những khe hút gió sẽ được lắp đặt linh hoạt hơn nhờ đó mà khách hàng có thể chủ động điều chỉnh theo ý mình.. Về nội thất thì không có nhiều thay đổi đột phá so với phiên bản GT3 trước đây.. Bao trùm không gian nội thất là những chi tiết bằng carbon.. Các nút bấm được thiết kế đơn giản và thuận tiện cho người lái.. Chiếc xe đua Mercedes AMG GT4 này có giá khởi điểm là 198.850 euro (khoảng 5,26 tỷ đồng).. GT4 còn được ra mắt để có mặt tại hàng loạt các giải đua xe trên thế giới như: Giải IMSA Continental Tire Sportscar Challenge và the Pirelli World Challenge ở Mỹ, giải the Blancpain GT Series Asia tại Châu Á, the Australian GT Trophy ở Australia, the VLN endurance racing championship và the Nurburgring 24-hours ở Đức.
>
> **[4] ★** Lo ngại xung đột tại Yemen, Na Uy đình chỉ xuất khẩu vũ khí cho UAE. Na Uy đã tạm thời thu hồi giấy phép xuất khẩu vũ khí sang UAE do lo ngại xung đột tại Yemen. Bộ Ngoại giao Na Uy hôm nay (3/1) thông báo, nước này đã đình chỉ việc xuất khẩu vũ khí và đạn dược cho Các Tiểu vương quốc Arab Thống nhất (UAE) do lo ngại những loại vũ khí này có thể được sử dụng trong cuộc xung đột tại Yemen.. Xuất khẩu vũ khí. Ảnh: Worldbulletin.. Theo Bộ Ngoại giao Na Uy, hiện không có bằng chứng cho thấy các loại vũ khí và đạn dược do Na Uy sản xuất được sử dụng tại Yemen, tuy nhiên nguy cơ này là không thể loại trừ do sự tham gia của UAE trong chiến dịch quân sự tại Yemen. Bộ Ngoại giao Na Uy cho biết, giấy phép xuất khẩu vũ khí sang UAE đã bị tạm thời thu hồi và trong trường hợp hiện tại sẽ không ban hành bất cứ giấy phép mới nào.. Theo dữ liệu của Cơ quan thống kê Na Uy, vào năm 2016, lượng vũ khí và đạn dược Na Uy xuất khẩu sang UAE đã tăng lên đến 79 triệu cua-ron Na Uy (9,7 triệu USD), gần gấp đôi so với năm 2015.. Các Tiểu vương quốc Arab thống nhất là một thành viên trong liên minh do Saudi Arabia dẫn đầu, được thành lập vào năm 2015, nhằm chống lại phiến quân Houthi vốn kiếm soát phần lớn lãnh thổ phía bắc Yemen và thủ đô Sanaa của nước này. Xung đột kéo dài tại Yemen đến nay đã cướp đi sinh mạng của hơn 10.000 người và khiến hơn 3 triệu người phải rời bỏ nhà cửa đi lánh nạn./.

### LegalRAG-03104 — chống nhiễu (`noise_legal`)

- [x] Nhãn đúng

**Câu hỏi:** Hộ kinh doanh cá thể nộp hồ sơ nhận trợ cấp Covid-19 tại cơ quan nào?

**Đáp án tham chiếu:** Hộ kinh doanh cá thể nộp hồ sơ nhận trợ cấp Covid-19 tại Ủy ban nhân dân cấp xã.

**Ngữ cảnh:**

> **[1]** 1. Trường hợp kết quả thực hiện thủ tục hành chính bị hủy do hết hiệu lực, cơ quan có thẩm quyền phải đánh dấu, ghi nhận thời điểm, thực hiện hủy hiệu lực kết quả thực hiện thủ tục hành chính điện tử trên các cơ sở dữ liệu, hệ thống thông tin, Kho quản lý dữ liệu điện tử của tổ chức, cá nhân và thông báo với các cơ quan có liên quan. 2. Kết quả giải quyết thủ tục hành chính điện tử đã hủy hiệu lực vẫn được lưu trữ phục vụ việc tra cứu của cơ quan nhà nước có thẩm quyền theo thời hạn lưu trữ quy định của pháp luật chuyên ngành. 3. Thời điểm kết quả giải quyết thủ tục hành chính điện tử bị hủy hiệu lực thì đồng thời văn bản giấy đã chuyển đổi từ kết quả giải quyết thủ tục hành chính điện tử này (nếu có) cũng bị mất hiệu lực và không còn giá trị sử dụng.
>
> **[2]** 1. Thừa phát lại thực hiện tống đạt các giấy tờ, hồ sơ, tài liệu sau đây: a) Giấy tờ, hồ sơ, tài liệu của Tòa án, Viện kiểm sát nhân dân, cơ quan thi hành án dân sự; b) Giấy tờ, hồ sơ, tài liệu có liên quan đến tương trợ tư pháp trong lĩnh vực dân sự của cơ quan có thẩm quyền nước ngoài. 2. Trưởng Văn phòng Thừa phát lại có thể giao thư ký nghiệp vụ thực hiện việc tống đạt, trừ trường hợp các bên có thỏa thuận việc tống đạt phải do Thừa phát lại thực hiện. 3. Văn phòng Thừa phát lại phải chịu trách nhiệm trước cơ quan, tổ chức yêu cầu về việc tống đạt thiếu chính xác, không đúng thủ tục, không đúng thời hạn của mình; bồi thường thiệt hại (nếu có) theo quy định của pháp luật.
>
> **[3]** 1. Nội dung thỏa thuận a) Vị trí xây dựng bến; b) Công năng của bến; c) Quy mô xây dựng bến. 2. Thẩm quyền thỏa thuận Sở Giao thông vận tải thỏa thuận thông số kỹ thuật xây dựng bến khách ngang sông, bến thủy nội địa phục vụ thi công công trình chính trên địa bàn tỉnh, thành phố trực thuộc Trung ương. Căn cứ điều kiện cụ thể, Sở Giao thông vận tải trình Ủy ban nhân dân cấp tỉnh phân cấp cho Ủy ban nhân dân thành phố, thị xã, quận, huyện trực thuộc (sau đây gọi là cấp huyện) thỏa thuận xây dựng bến khách ngang sông, bến thủy nội địa phục vụ thi công công trình chính trên địa bàn thuộc phạm vi quản lý. 3. Hồ sơ thỏa thuận a) Đơn đề nghị thỏa thuận xây dựng bến thủy nội địa theo Mẫu số 10 tại Phụ lục ban hành kèm theo Nghị định này; b) Bản vẽ mặt bằng vị trí dự kiến xây dựng bến thủy nội địa: Thể hiện địa danh, vị trí công trình lân cận, vùng đất, vùng nước trước bến, lý trình (km) sông, kênh, rạch. 4. Trình tự thực hiện thủ tục thỏa thuận Chủ đầu tư nộp 01 bộ hồ sơ trực tiếp hoặc bằng hình thức phù hợp khác đến cơ quan có thẩm quyền quy định tại khoản 2 Điều này; trong thời hạn 05 ngày làm việc, kể từ ngày nhận đủ hồ sơ theo quy định, cơ quan có thẩm quyền quy định tại khoản 2 Điều này ban hành văn bản thỏa thuận thông số kỹ thuật xây dựng bến gửi chủ đầu tư. 5. Thời hạn của văn bản thỏa thuận không quá 24 tháng đối với bến khách ngang sông, 03 tháng đối với bến thủy nội địa phục vụ thi công công trình chính. Sau ngày văn bản thỏa thuận hết hiệu lực, nếu chủ đầu tư chưa tiến hành xây dựng bến mà có nhu cầu tiếp tục xây dựng bến thì phải thực hiện lại thủ tục thỏa thuận xây dựng bến theo quy định tại Điều này. 6. Trường hợp bến khách ngang sông có một hoặc nhiều vị trí bến đối lưu ở địa bàn của tỉnh, thành phố khác, trước khi thỏa thuận xây dựng bến, cơ quan có thẩm quyền quy định tại khoản 2 Điều này phải thống nhất với địa phương có bến đối lưu.
>
> **[4] ★** 1. Hồ sơ đề nghị theo Phụ lục kèm theo Quyết định này, gửi Ủy ban nhân dân cấp xã. 2. Trong 05 ngày, Ủy ban nhân dân cấp xã xác nhận về việc tạm ngừng kinh doanh của hộ kinh doanh; niêm yết công khai; tổng hợp, báo cáo gửi Chi cục Thuế. Trong 02 ngày làm việc, Chi cục Thuế chủ trì, phối hợp với các cơ quan liên quan thẩm định, trình Ủy ban nhân dân cấp huyện tổng hợp. Trong 03 ngày, Ủy ban nhân dân cấp huyện rà soát, tổng hợp, trình Chủ tịch Ủy ban nhân dân cấp tỉnh. Trong 02 ngày làm việc, Chủ tịch Ủy ban nhân dân cấp tỉnh ban hành quyết định phê duyệt danh sách và kinh phí hỗ trợ; đồng thời chỉ đạo thực hiện hỗ trợ. Trường hợp không hỗ trợ, Chủ tịch Ủy ban nhân dân cấp tỉnh thông báo bằng văn bản và nêu rõ lý do.

### viQuAD-01376 — chống nhiễu (`noise_viquad`)

- [x] Nhãn đúng

**Câu hỏi:** Xu hướng của người Kanak là như thế nào?

**Đáp án tham chiếu:** vị thế kinh tế-xã hội thấp hơn so với người gốc Âu và những người định cư khác

**Ngữ cảnh:**

> **[1]** New Calesdonia có khí hậu nhiệt đới, mùa nóng ẩm kéo dài từ tháng 11 đến tháng 3 với nhiệt độ từ 27 °C đến 30 °C, mùa mát khô kéo dài từ tháng 6 đến tháng 8 với nhiệt độ từ 20 °C đến 23 °C. Khí hậu nhiệt đới tại đây ôn hoà cao độ nhờ ảnh hưởng từ đại dương và gió mậu dịch làm giảm độ ẩm vốn có thể lên đến gần 80%. Nhiệt độ trung bình năm là 23 °C, các cực độ về nhiệt độ là 2,3 °C và 39,1 °C. Dữ liệu về lượng mưa cho thấy có khác biệt lớn trên đảo chính, lượng mưa 3.000 mm ghi nhận tại Galarino cao gấp ba lần trung bình tại duyên hải phía tây. Ngoài ra còn có các giai đoạn khô hạn do tác động của El Niño. Từ tháng 12 đến tháng 4, áp thấp và bão nhiệt đới có thể gây ra gió có tốc độ lên đến 100 km/h, giật 250 km/h và mưa rất lớn.
>
> **[2]** Lực lượng vũ trang Nouvelle-Calédonie FANC gồm khoảng 2.000 binh sĩ, chủ yếu được triển khai tại Koumac, Nandaï, Tontouta, Plum, và Nouméa. Lực lượng trên bộ gồm một trung đoàn của lực lượng hải quân lục chiến, lực lượng hải quân gồm hai tàu tuần tra lớp P400, một tàu đổ bộ lớp BATRAL, và một tàu tuần tra của Hiến binh Hàng hải. Không quân gồm có ba máy bay chuyên chở Casa, bốn máy bay trực thăng Puma và một máy bay trực thăng Fennec, có căn cứ tại Tontouta. Ngoài ra, 760 nhân viên hiến binh được triển khai trên quần đảo.
>
> **[3]** Hỗ trợ tài chính từ Pháp có quy mô đáng kể, chiếm hơn 15% GDP, và đóng góp cho sức khoẻ của nền kinh tế. Du lịch còn kém phát triển, có 100.000 du khách mỗi năm, so với 400.000 tại Quần đảo Cook và 200.000 tại Vanuatu. Hầu hết đất đai không thích hợp cho nông nghiệp, và thực phẩm chiếm khoảng 20% nhập khẩu. Theo FAOSTAT, Nouvelle-Calédonie là một trong các nhà cung cấp đáng kể về: khoai lang; khoai môn; chuối táo quạ; dừa. Vùng đặc quyền kinh tế của Nouvelle-Calédonie rộng 1,4 triệu km². Lĩnh vực xây dựng chiếm khoảng 12% GDP, sử dụng 9,9% dân số hưởng lương vào năm 2010. Chế tạo phần lớn hạn chế trong các hoạt động quy mô nhỏ như chế biến thực phẩm, dệt và chất dẻo.
>
> **[4] ★** Người Kanak thuộc nhóm Melanesia, họ là dân tộc bản địa tại Nouvelle-Calédonie. Tổ chức xã hội của họ theo truyền thống dựa trên cơ sở thị tộc, được nhận dạng là thị tộc "đất liền" hay "biển" tuỳ theo vị trí quê hương và phạm vi chiếm đóng của tổ tiên họ. Theo điều tra nhân khẩu năm 2009, người Kanak chiếm 94% dân số tỉnh Quần đảo Loyauté, 74% dân số tỉnh Bắc và 27% dân số tỉnh Nam. Người Kanak có xu hướng ở vị thế kinh tế-xã hội thấp hơn so với người gốc Âu và những người định cư khác.

### viQuAD-01428 — chống nhiễu (`noise_viquad`)

- [x] Nhãn đúng

**Câu hỏi:** Ai là người thành lập Viện hàn lâm Hoàng gia về Hội hoạ và Điêu khắc vào năm 1648?

**Đáp án tham chiếu:** Jean-Baptiste Colbert

**Ngữ cảnh:**

> **[1]** Trong thế kỷ XIX, Napoléon nắm quyền và lập ra Đệ Nhất Đế chế Pháp, các cuộc chiến tranh của Napoléon định hình tiến trình của châu Âu lục địa. Sau khi đế quốc sụp đổ, Pháp trải qua náo động với các chính phủ kế tiếp nhau, đỉnh điểm là thành lập Đệ Tam Cộng hòa Pháp vào năm 1870. Pháp là một bên tham chiến chính trong chiến tranh thế giới thứ nhất, và giành được đại thắng. Trong chiến tranh thế giới thứ hai, Pháp nằm trong khối Đồng Minh song bị phe Trục chiếm đóng vào năm 1940. Sau khi được giải phóng vào năm 1944, Đệ Tứ Cộng hòa Pháp được thành lập song sau đó bị giải thể trong tiến trình chiến tranh Algérie. Nền Đệ Ngũ cộng hoà dưới quyền Charles de Gaulle được thành lập vào năm 1958 và tồn tại cho đến nay. Algérie và gần như toàn bộ các thuộc địa khác độc lập trong thập niên 1960, song thường duy trì các liên kết kinh tế và quân sự mật thiết với Pháp.
>
> **[2]** Chính quốc Pháp có diện tích 551.500 km², lớn nhất trong số các thành viên Liên minh châu Âu. Tổng diện tích đất liền của Pháp, bao gồm các lãnh thổ tại hải ngoại trừ vùng đất Adélie, là 643.801 km². Pháp sở hữu nhiều dạng cảnh quan, từ đồng bằng ven biển tại phía bắc và phía tây cho đến các dãy núi Alpes tại phía đông nam, Khối núi Trung tâm tại nam trung và dãy Pyrénées tại phía tây nam. Do có nhiều lãnh thổ hải ngoại rải rác khắp thế giới, Pháp có vùng đặc quyền kinh tế (EEZ) lớn thứ nhì thế giới, với 11.035.000 km2, chỉ đứng sau EEZ của Hoa Kỳ (11.351.000 km2). EEZ của Pháp chiếm khoảng 8% tổng diện tích bề mặt các EEZ của thế giới.
>
> **[3] ★** Mỹ thuật Pháp vào thời Phục Hưng chịu ảnh hưởng rất lớn từ mỹ thuật Flanders và mỹ thuật Ý. Jean Fouquet là họa sĩ nổi tiếng nhất tại Pháp thời Trung cổ, ông được cho là người đầu tiên đến Ý và trải nghiệm sơ kỳ Phục Hưng. Trường phái Fontainebleau của mỹ thuật Phục Hưng được truyền cảm hứng trực tiếp từ các họa sĩ Ý như Primaticcio và Rosso Fiorentino, hai người này đều làm việc tại Pháp. Hai trong số các họa sĩ Pháp nổi tiếng nhất vào thời kỳ Baroque là Nicolas Poussin và Claude Lorrain, họ sống tại Ý. Thế kỷ XVII là giai đoạn hội họa Pháp trở nên xuất sắc và cá tính hoá thông qua chủ nghĩa kinh điển. Thừa tướng của Louis XIV là Jean-Baptiste Colbert thành lập Viện hàn lâm Hoàng gia về Hội họa và Điêu khắc vào năm 1648 để bảo hộ các nghệ sĩ này, và đến năm 1666 ông cho lập Viện hàn lâm Pháp tại Roma để có quan hệ trực tiếp với các họa sĩ Ý.

### viQuAD-00867 — từ chối khi thiếu thông tin (`refusal_adversarial`)

- [x] Nhãn đúng

**Câu hỏi:** Tác phẩm Grundrisse được tái bản năm nào?

**Kỳ vọng:** từ chối. Đáp án gần đúng (sai) có trong tài liệu: năm 1941

**Ngữ cảnh:**

> **[1]** Với những thất bại và tan rã liên tục của các cuộc cách mạng và phong trào công nhân, Marx cũng tìm cách tìm hiểu chủ nghĩa tư bản, và giành rất nhiều thời gian trong Thư viện Anh nghiên cứu và phê bình các tác phẩm của các nhà kinh tế chính trị và dữ liệu kinh tế. Tới năm 1857 ông đã có hơn 800 trang ghi chú và tiểu luận ngắn về tư bản, đất đai, lương lao động, nhà nước, thương mại nước ngoài và thị trường thế giới, mãi tới năm 1941 tác phẩm này mới được xuất bản, dưới tựa đề Grundrisse. Năm 1859, Marx xuất bản Đóng góp vào phê bình kinh tế chính trị, tác phẩm kinh tế nghiêm túc đầu tiên của ông. Đầu những năm 1860 ông làm việc để soạn ra ba tập lớn, Các lý thuyết giá trị thặng dư, bàn về các nhà lý thuyết kinh tế chính trị, đặc biệt là Adam Smith và David Ricardo. Tác phẩm này được xuất bản sau khi ông mất với sự biên tập của Karl Kautsky và thường được coi là tập thứ tư của cuốn Tư bản, và tạo nên một trong những chuyên luận đầy đủ đầu tiên về lịch sử tư tưởng kinh tế. Năm 1867, khá lâu sau dự định, tập đầu của Tư bản được ấn hành, một tác phẩm phân tích các quá trình sản xuất tư bản. Trong tác phẩm này, Marx trình bày chi tiết lý thuyết giá trị lao động của mình và ý tưởng về giá trị thặng dư và bóc lột mà ông cho là sẽ chắc chắn dẫn tới sự sụt giảm trong tỷ lệ lợi nhuận và sự sụp đổ của chủ nghĩa tư bản công nghiệp. Các Tập II và III vẫn chỉ ở dạng bản thảo và Marx tiếp tục làm việc với chúng trong suốt cả cuộc đời và chỉ được Engels xuất bản sau khi ông mất.
>
> **[2]** Trong một bức thư gửi Vera Zasulich ngày 8 tháng 3 năm 1881, Marx thậm chí dự tính về khả năng nước Nga bỏ qua giai đoạn phát triển chủ nghĩa tư bản và xây dựng chủ nghĩa cộng sản trên cơ sở sở hữu chung về ruộng đất của làng mir. Tuy chấp nhận rằng ở nông thôn Nga "làng xã là điểm tựa của sự cải tạo xã hội ở Nga ", Marx cũng cảnh báo rằng để mir hoạt động như một phương tiện để đi thẳng lên giai đoạn xã hội chủ nghĩa bỏ qua giai đoạn tư bản chủ nghĩa, nó "đầu tiên phải loại bỏ các ảnh hưởng độc hại đang tấn công nó (làng xã nông thôn) từ mọi phía". Với điều kiện loại bỏ các ảnh hưởng nguy hiểm đó, Marx cho phép, rằng "các điều kiện bình thường của sự phát triển tự sinh" của làng xã nông thôn có thể tồn tại. Tuy nhiên cũng trong lá thư gửi Vera Zaulich, Marx chỉ ra rằng "ở cốt lõi của chế độ tư bản chủ nghĩa...có sự tách biệt hoàn toàn người sản xuất khỏi phương tiện sản xuất". Marx có thể được tha thứ vì đã không thấy điều này ở giai đoạn đầu năm 1881, các điều kiện bên trong làng xã nông thôn sẽ nhanh chóng dẫn tới "sự khác biệt của giới nông dân" bên trong làng xã nông thôn Nga và sự dần tách biệt của nhiều nông dân bên trong làng xã khỏi phương tiện sản xuất.
>
> **[3]** Trong khi luận cương cao học Gymnasium cho rằng tôn giáo có mục tiêu xã hội hàng đầu là khuyến khích sự đoàn kết, ở đây Marx xem xét chức năng xã hội của tôn giáo theo các quan điểm chính trị và kinh tế nổi bật/bảo tồn tương đương. Hơn nữa, ông đưa ra một phân tích về các chức năng lý tưởng của tôn giáo: để phát lộ "một sự ý thức đảo ngược của thế giới." Ông tiếp: "Nó trực tiếp là nhiệm vụ của triết học, mà trong khi phục vụ cho lịch sử, để bộc lộ sự tự ghẻ lạnh trong các hình thức phi thần thánh của nó, một lần nữa tôn giáo, hình thức thần thánh của sự tự ghẻ lạnh của con người đã bị bộc lộ". Với Marx, sự tự ghẻ lạnh phi thần thánh này, "sự mất mát của con người", hoàn thành một khi giai cấp vô sản nhận ra khả năng tiềm tàng của họ trong việc đoàn kết trong sự đoàn kết cách mạng. Kết luận cuối cùng của ông là rằng với Đức, sự giảm phóng con người nói chung chỉ có thể như một sự ngừng sở hữu tư nhân bởi giai cấp vô sản.

### viQuAD-00951 — từ chối khi thiếu thông tin (`refusal_missing`)

- [x] Nhãn đúng

**Câu hỏi:** Quyển sách nào ghi lại những tình cảm nảy sinh trong lòng dân chúng sau việc hành quyết Louis XVI?

**Kỳ vọng:** từ chối. Đáp án thật (nằm ở đoạn đã bỏ): Histoire de la Révolution Française của Michelet và nhất là quyển Histoire des Girondins của Alphonse de Lamartine

**Ngữ cảnh:**

> **[1]** Việc triệu tập Hội nghị là một trong những biến cố khiến tình trạng kinh tế chính trị bất ổn biến thành cuộc cách mạng, khởi đầu từ tháng 6 năm 1789 khi tầng lớp bình dân (Third Estate) trong Hội nghị đơn phương tuyên bố họ là Quốc hội. Tình hình diễn biến phức tạp hơn khi ngày 20 tháng 6, 576 trong số 577 đại biểu thuộc Third Estate tụ họp tại một sân quần vợt trong nhà cùng thề nguyện đoàn kết và đấu tranh cho đến khi hình thành một hiến pháp. Ngày 9 tháng 7, tuyên bố thành lập Quốc hội Lập hiến.
>
> **[2]** Ngày kế tiếp, trong khi 310 đại biểu xin khoan hồng thì có đến 380 phiếu đòi hành quyết Louis. Và đó là quyết định sau cùng. Thứ Hai, ngày 21 tháng 1 năm 1793, Louis bị đưa lên máy chém tại Quảng trường Cách mạng (nay là Quảng trường Concorde). Đao phủ Charles Henri Sanson làm chứng rằng cựu vương can đảm khi đối diện với cái chết. Khi bước lên đoạn đầu đài, Louis tỏ ra nhẫn nhục trong phẩm giá. Ông chỉ nói ngắn gọn khẳng định mình vô tội ("Tôi tha thứ cho những ai gây ra điều bất hạnh này của tôi…"), tuyên bố rằng ông sẵn lòng chết và cầu nguyện cho người dân Pháp được tránh khỏi số phận tương tự. Nhiều người kể lại rằng có lẽ Louis XVI muốn nói thêm nữa, nhưng Antoine-Joseph Santerre, chỉ huy đội Vệ binh Quốc gia, ra lệnh nổi trống để cắt lời của tử tội. Một số nhân chứng thuật lại rằng sau nhát chém đầu tiên, đầu của Louis vẫn chưa rời khỏi cổ. Nhiều người từ trong đám đông chạy đến nhúng khăn tay của mình vào dòng máu của Louis đang chảy tràn xuống đất.

*Đoạn gold đã bỏ (không đưa cho model):* Sử gia thế kỷ 19 Jules Michelet tin rằng sự phục hồi nền quân chủ Pháp xuất phát từ sự đồng cảm đã nảy sinh trong lòng dân chúng từ khi Louis XVI bị hành quyết. Trong quyển Histoire de la Révolution Française của Michelet và nhất là quyển Histoire des Girondins của Alphonse de Lamartine có thể tìm thấy những tình cảm trỗi dậy từ vụ giết vua xảy ra trong cuộc cách mạng. Dù bất đồng quan điểm, cả hai tác giả đồng ý với nhau rằng sau khi đánh đổ nền quân chủ trong năm 1792, người ta không nên tiếp tục tìm giết nhiều người thuộc hoàng tộc như thế. Sự tàn nhẫn trong thời điểm ấy được cho là do tính bạo lực cách mạng bị đẩy đến độ cực đoan cũng như do sự phân hóa trầm trọng giữa người dân Pháp. Nhà văn thế kỷ 20 Albert Camus tin rằng sự hành quyết Louis đánh dấu sự chấm dứt vị trí của Thiên Chúa trong lịch sử, và đó là điều đáng than khóc. Theo triết gia thế kỷ 20, Jean-François Lyotard, hành động giết vua là điểm khởi đầu của tất cả tư duy Pháp, ghi dấu rằng thời kỳ hiện đại của nước Pháp khởi đầu bằng một tội ác.

### viQuAD-01184 — từ chối khi thiếu thông tin (`refusal_missing`)

- [x] Nhãn đúng

**Câu hỏi:** Nước ở vùng cận Nam Cực có nhiệt độ như thế nào so với dòng chảy Nam Cực?

**Kỳ vọng:** từ chối. Đáp án thật (nằm ở đoạn đã bỏ): tương đối ấm

**Ngữ cảnh:**

> **[1]** Explorer là một chiếc tàu du lịch vận hành bởi nhà thám hiểm người Thụy Điển Lars-Eric Lindblad. Cuộc hành trình tới châu Nam Cực của Explorer năm 1969 được xem như tiên phong cho ngành du lịch biển tại khu vực này hiện nay. Đây là tàu du lịch đầu tiên được thiết kế để di chuyển trên vùng nước băng giá của Nam Đại Dương và cũng là con tàu đầu tiên chìm tại đại dương này sau khi va phải một vật thể chìm không xác định (theo báo cáo là băng) vào ngày 23 tháng 11 năm 2007. Chiếc tàu đã bị bỏ lại tại vùng biển gần quần đảo Nam Shetland, khu vực thường giông tố nhưng khi đó thời tiết là đẹp. Hải quân Chile xác nhận tàu chìm tại tọa độ xấp xỉ 62° 24′ Nam, 57° 16′ Tây, ở độ sâu khoảng 600 m.. Không có nạn nhân thiệt mạng trong vụ tai nạn.
>
> **[2]** Cụ thể, ranh giới phía Bắc chạy từ mũi Sừng ở Nam Mỹ theo hướng Đông qua mũi Agulhas ở châu Phi, mũi Leeuwin ở Tây Úc, dọc đường bờ biển phía Nam lục địa Úc tới mũi Otway thuộc tiểu bang Victoria, rồi xuống phía Nam vượt qua eo biển Bass tới mũi Wickham ở đảo King, sau đó chạy dọc đường bờ biển phía Tây đảo King tới mũi Grim, Tasmania. Tiếp theo giới hạn đi theo đường bờ biển phía Tây Tasmania hướng xuống phía Nam tới mũi Đông Nam, rồi chuyển hướng Đông tới đảo Broughton, New Zealand trước khi quay trở lại mũi Sừng.
>
> **[3]** Có nhiều loài động vật thân mềm thủy sinh hiện diện ở Nam Đại Dương. Loài Adamussium colbecki thuộc lớp thân mềm hai mảnh vỏ thường được tìm thấy tại độ sâu nhỏ hơn 100 m và loài Laternula elliptica cũng sống ở vùng nước nông trên những bề mặt bùn cát. Có khoảng 70 loài động vật chân đầu tồn tại ở Nam Đại Dương, lớn nhất trong số đó là những loài thuộc chi mực khổng lồ (Architeuthis) với chiều dài con cái ước tính tối đa khoảng 13 m (43 ft); chúng là loài động vật không xương sống lớn thứ hai thế giới còn tồn tại, chỉ xếp sau loài Mesonychoteuthis hamiltoni cũng sinh sống ở Nam Đại Dương. Mực gần như chiếm toàn bộ khẩu phần ăn của Thalassarche chrysostoma (hải âu mày đen đầu xám) và cá nhà táng, đặc biệt loài Onykia ingens là mồi ngon của rất nhiều loại động vật khác nhau.

*Đoạn gold đã bỏ (không đưa cho model):* Liên đới với hải lưu vòng là đới hội tụ Nam Cực quanh châu Nam Cực, đây là nơi mà dòng chảy lạnh từ vùng Nam Cực lên phương Bắc gặp phần nước tương đối ấm của vùng cận Nam Cực. Nước của vùng Nam Cực chủ yếu chìm xuống dưới nước của vùng cận Nam Cực, sự pha trộn và nước trồi tạo ra một vùng có dinh dưỡng rất cao, tạo điều kiện cho sự tồn tại của một số loại sinh vật như thực vật phù du, động vật giáp xác chân chèo (copepoda) và Euphausia superba (moi lân Nam Cực). Chuỗi thức ăn hệ quả hỗ trợ sự sống cho cá, cá voi, hải cẩu, chim cánh cụt, hải âu mày đen và vô số loài khác.

### viQuAD-02137 — từ chối khi thiếu thông tin (`refusal_adversarial`)

- [x] Nhãn đúng

**Câu hỏi:** Vào những năm 1960, nơi nào trở thành trung tâm của thế hệ âm nhạc UK?

**Kỳ vọng:** từ chối. Đáp án gần đúng (sai) có trong tài liệu: Quảng trường Washington

**Ngữ cảnh:**

> **[1]** Vào những năm 1870, hai nhà điêu khắc Augustus Saint-Gaudens và Daniel Chester French sinh sống và làm việc gần Quảng trường. Đến những năm 1920, Công viên Quảng trường Washington được công nhận cấp quốc gia là một trung tâm của phong trào nổi loạn về nghệ thuật và đạo đức. Do đó, khuôn viên NYU tại Quảng trường Washington trở nên đa dạng và hối hả nhờ có năng lượng của cuộc sống đô thị, điều này đã dẫn đến những sự thay đổi về mặt học thuật ở NYU. Những cư dân nổi tiếng thời kỳ này bao gồm Eugene O'Neill, John Sloan, và Maurice Prendergast. Vào những năm 1930, những người theo chủ nghĩa biểu hiện trừu tượng Jackson Pollock và Willem de Kooning, cùng với những người ủng hộ thuyết duy thực Edward Hopper và Thomas Hart Benton đều có xưởng vẽ xung quanh Quảng trường Washington. Những năm 1960 khu này trở thành một trong những trung tâm của thế hệ âm nhạc beat và folk (dân gian), khi Allen Ginsberg và Bob Dylan sinh sống tại đó. Điều này đã dẫn tới căng thẳng giữa họ và NYU, vốn hồi đó đang trải qua một chiến dịch mở rộng cơ sở vật chất lớn. Năm 1975, trường mở một Bộ sưu tập Nghệ thuật Xám tại số 100 đường Washington Square East, nhằm lưu trữ bộ sưu tập nghệ thuật của NYU và tổ chức các buổi triển lãm có chất lượng tương đương các bảo tàng.
>
> **[2]** Vào cuối thập 1960 và đầu thập niêm 1970, khủng hoảng tài chính đã kìm chân chính quyền thành phố New York và khó khăn lan rộng tới các trường đại học của thành phố, trong đó có NYU. Nhận thấy nguy cơ phá sản đang tới gần, Chủ tịch NYU James McNaughton Hester đã đàm phán việc bán lại khuôn viên tại University Heights cho Đại học Thành phố New York và thương vụ hoàn tất vào năm 1973. Năm 1973, Trường Kỹ thuật và Khoa học của Đại học New York hợp nhất với Viện Bách khoa Brooklyn, Viện này sau đó lại được sáp nhập vào NYU và trở thành Trường Bách khoa Kỹ thuật Đại học New York vào năm 2014. Sau khi bán khuôn viên ở Bronx, khối Trường Đại học sáp nhập với Trường Quảng trường Washington. Trong những năm 1980, dưới sự lãnh đạo của Chủ tịch John Brademas, NYU khởi động chiến dịch một tỷ đô-la trong đó hầu hết kinh phí được dùng vào việc nâng cấp phương tiện, cơ sở vật chất. Chiến dịch được lên kế hoạch sẽ hoàn tất trong 15 năm, tuy nhiên trên thực tế chỉ mất đến 10 năm. Năm 2003 Chủ tịch John Sexton tiếp tục khởi động một chiến dịch trị giá 2,5 tỷ đô-la để gây quỹ dùng làm nguồn hỗ trợ tài chính và phát triển tài năng.
>
> **[3]** Quảng trường Washington và Làng Greenwich là những trung tâm của đời sống văn hoá thành phố New York từ đầu thế kỷ 19. Phần lớn văn hoá này đã giao thoa với NYU vào nhiều thời điểm trong lịch sử. Các họa sĩ đến từ Trường Sông Hudson, trường đào tạo họa sĩ xuất sắc đầu tiên của Hoa Kỳ, sống xung quanh Quảng trường Washington. Samuel F.B. Morse, một họa sĩ nổi tiếng và cũng là người đi tiên phong trong việc sử dụng máy điện báo, người sáng tạo ra mã Morse, là Chủ tịch đầu tiên của Hội họa và Điêu khắc. Ông cùng với Daniel Huntington là những người từng thuê Toà nhà Đại học cũ hồi giữa thế kỷ 19. (NYU đã cho thuê không gian phòng vẽ và căn hộ ngay trong toà nhà "giảng đường" này.) Do đó, họ có mối quan hệ đáng chú ý với đời sống văn hoá và học thuật của trường đại học.

### viQuAD-02297 — từ chối khi thiếu thông tin (`refusal_missing`)

- [x] Nhãn đúng

**Câu hỏi:** Năm thành lập của Đại học Quốc vương Saud là gì?

**Kỳ vọng:** từ chối. Đáp án thật (nằm ở đoạn đã bỏ): năm 1957

**Ngữ cảnh:**

> **[1]** Ngoại trừ vùng Asir, Ả Rập Xê Út có khí hậu sa mạc với nhiệt độ ban ngày cực kỳ cao và giảm nhiệt độ đột ngột vào ban đêm. Nhiệt độ trung bình vào mùa hè là khoảng 45 °C, song có thể cao đến 54 °C. Trong mùa đông, nhiệt độ hiếm khi xuống dưới 0 °C. Trong mùa xuân và mùa thu, sức nóng dịu đi với nhiệt độ trung bình khoảng 29 °C. Lượng mưa hàng năm cực kỳ thấp. Riêng vùng Asir chịu ảnh hưởng từ gió mùa Ấn Độ Dương thường xuất hiện từ tháng 10 đến tháng 3. Lượng mưa trung bình của vùng trong giai đoạn này là 300 mm, chiếm khoảng 60% lượng mưa hàng năm.
>
> **[2]** Ả Rập Xê Út hầu như là quốc gia duy nhất trao cho Ulema (thể chế gồm các thủ lĩnh tôn giáo và luật gia Hồi giáo) vai trò trực tiếp trong chính phủ, quốc gia duy nhất tương tự là Iran. Ulema có ảnh hưởng then chốt trong các quyết định trọng đại của chính phủ, như áp đặt cấm vận dầu mỏ vào năm 1973 và mời binh sĩ ngoại quốc đến Ả Rập Xê Út vào năm 1990. Ngoài ra, họ có vai trò quan trọng trong hệ thống tư pháp và giáo dục và có độc quyền về quyền lực trong phạm vi đạo đức tôn giáo và xã hội.
>
> **[3]** Ả Rập Xê Út và Hoa Kỳ là các đồng minh chiến lược, và từ khi Barack Obama nhậm chức vào năm 2009 đến tháng 8 năm 2016, Hoa Kỳ đã bán lượng vũ khí trị giá 110 tỷ USD cho Ả Rập Xê Út. Quan hệ giữa hai quốc gia trở nên căng thẳng sau các vụ tấn công ngày 11 tháng 9 năm 2001 tại Hoa Kỳ. Các chính trị gia và truyền thông Hoa Kỳ cáo buộc chính phủ Ả Rập Xê Út ủng hộ chủ nghĩa khủng bố và dung thứ văn hoá jihad (thánh chiến). Ngoại trưởng Hoa Kỳ Hillary Clinton từng cho rằng Ả Rập Xê Út ủng hộ tài chính cho al-Qaida, Taliban, LeT và các tổ chức khủng bố khác. Chính phủ Ả Rập bác bỏ các cáo buộc này, cùng các cáo buộc rằng họ xuất khẩu chủ nghĩa cực đoan tôn giáo hoặc văn hoá.

*Đoạn gold đã bỏ (không đưa cho model):* Giáo dục tại Ả Rập Xê Út được miễn phí trong mọi cấp học. Hệ thống trường học bao gồm tiểu học, trung học cơ sở và trung học phổ thông. Một phần lớn chương trình giảng dạy trong mọi cấp học được dành cho Hồi giáo, và tại cấp trung học cơ sở học sinh có thể theo hướng tôn giáo hoặc kỹ thuật. Tỷ lệ biết chữ đạt 97% đối với nam giới và khoảng 91,1% đối với nữ giới (2015). Các lớp học được phân theo giới tính. Giáo dục bậc đại học được mở rộng nhanh chóng, có nhiều đại học và cao đẳng được thành lập đặc biệt là từ năm 2000. Các thể chế giáo dục bậc đại học bao gồm Đại học Quốc vương Saud được thành lập vào năm 1957, Đại học Hồi giáo tại Medina được thành lập vào năm 1961, và Đại học Quốc vương Abdulaziz tại Jeddah được thành lập vào năm 1967. Đại học Khoa học và Kỹ thuật Quốc vương Abdullah, viết tắt là KAUST, được thành lập vào năm 2009. Các đại học và cao đẳng khác nhấn mạnh chương trình vào khoa học và kỹ thuật, nghiên cứu quân sự, tôn giáo và y tế. Các thể chế dành cho nghiên cứu Hồi giáo có số lượng đặc biệt đông đảo. Nữ giới thường tiếp nhận giáo dục tại các thể chế riêng. Bảng xếp hạng chất lượng đại học thế giới xếp hạng 4 thể chế của Ả Rập Xê Út vào danh sách 980 đại học hàng đầu thế giới năm 2016-2017. Còn Bảng xếp hạng đại học thế giới Quacquarelli Symonds xếp hạng 19 đại học của Ả Rập Xê Út trong 100 thể chế đại học hàng đầu thế giới Ả Rập năm 2016.

### expert-00517 — tích hợp nhiều tài liệu (`integration_expert`)

- [x] Nhãn đúng

**Câu hỏi:** Chất lỏng ion có phải là lựa chọn thay thế tốt cho dung môi hữu cơ nếu xét đến tác động tiềm ẩn của chúng đối với môi trường, sinh vật và con người?

**Ý chính cần nêu (claim của dataset):**

1. Các dung môi xanh, chẳng hạn như chất lỏng ion (IL), chất lỏng siêu tới hạn, chất lỏng cận tới hạn và dung môi eutectic sâu, đang được phát triển để thay thế các dung môi nguy hiểm bằng các đặc tính tốt hơn về sức khỏe, an toàn và môi trường.
2. Trong quá trình chiết xuất các sản phẩm tự nhiên từ địa y, chất lỏng ion đã được báo cáo là cung cấp một giải pháp thay thế bền vững cho các dung môi hữu cơ độc hại dễ bay hơi mà không cần sử dụng các kỹ thuật chiết xuất thông thường.
3. Chất lỏng ion bao gồm các muối hữu cơ có thể ở dạng lỏng hoặc rắn ở nhiệt độ phòng, với cấu trúc của chúng là cation hữu cơ và anion.
4. Việc sử dụng chất lỏng ion đã được chứng minh là giúp giảm đáng kể lượng khí thải vào khí quyển và giảm tác động đến môi trường thủy sinh dựa trên giá trị EC50.
5. Các nhà sản xuất nên xem xét các yếu tố này cũng như sự cần thiết phải nghiên cứu khả năng tích lũy sinh học và khả năng phân hủy sinh học của chất lỏng ion vì chúng là chỉ số quan trọng để đánh giá tác động môi trường của chất lỏng ion trong môi trường thủy sinh.
6. Tuy nhiên, điều quan trọng cần lưu ý là một số chất lỏng ion, chẳng hạn như những chất lỏng có chuỗi alkyl cation dài, có độc tính nhẹ đến trung bình.

**Ngữ cảnh:**

> **[1] ★** Các nhà sản xuất nên xem xét các yếu tố này cũng như sự cần thiết phải nghiên cứu khả năng tích lũy sinh học và khả năng phân hủy sinh học của chất lỏng ion vì chúng là chỉ số quan trọng để đánh giá tác động môi trường của chất lỏng ion trong môi trường thủy sinh.
>
> **[2] ★** Tuy nhiên, điều quan trọng cần lưu ý là một số chất lỏng ion, chẳng hạn như những chất lỏng có chuỗi alkyl cation dài, có độc tính nhẹ đến trung bình.
>
> **[3] ★** Các dung môi xanh, chẳng hạn như chất lỏng ion (IL), chất lỏng siêu tới hạn, chất lỏng cận tới hạn và dung môi eutectic sâu, đang được phát triển để thay thế các dung môi nguy hiểm bằng các đặc tính tốt hơn về sức khỏe, an toàn và môi trường.
>
> **[4] ★** Trong quá trình chiết xuất các sản phẩm tự nhiên từ địa y, chất lỏng ion đã được báo cáo là cung cấp một giải pháp thay thế bền vững cho các dung môi hữu cơ độc hại dễ bay hơi mà không cần sử dụng các kỹ thuật chiết xuất thông thường.
>
> **[5] ★** Việc sử dụng chất lỏng ion đã được chứng minh là giúp giảm đáng kể lượng khí thải vào khí quyển và giảm tác động đến môi trường thủy sinh dựa trên giá trị EC50.
>
> **[6] ★** Chất lỏng ion bao gồm các muối hữu cơ có thể ở dạng lỏng hoặc rắn ở nhiệt độ phòng, với cấu trúc của chúng là cation hữu cơ và anion.

### expert-00673 — tích hợp nhiều tài liệu (`integration_expert`)

- [ ] Nhãn đúng

**Câu hỏi:** Mô hình Chuẩn không chứa đủ các hiện tượng vi phạm CP để giải thích sự bất đối xứng baryon. Giả sử sự tồn tại của những hiện tượng như vậy. Bạn có thể đề xuất một cách thử nghiệm để phục vụ chúng không?

**Ý chính cần nêu (claim của dataset):**

1. Những thí nghiệm này có thể mang lại kết quả hướng tới các nguồn vi phạm CP bổ sung, có thể được sử dụng để nâng cao hiểu biết của chúng ta về tính bất đối xứng baryon.
2. Điều quan trọng cần lưu ý là ngay cả với những nỗ lực thử nghiệm này, việc tái tạo những khoảnh khắc nóng nhất, sớm nhất của vũ trụ trong điều kiện phòng thí nghiệm vẫn có thể là thách thức.
3. Do đó, chúng ta phải dựa vào cả những tiến bộ thực nghiệm và lý thuyết để hiểu rõ hơn về nguồn gốc và độ lớn của sự bất đối xứng baryon.
4. Mô hình Chuẩn không chứa đủ hiện tượng vi phạm CP để giải thích sự bất đối xứng baryon quan sát được.
5. Hiện tại, các thí nghiệm như BaBar tại Trung tâm Máy gia tốc Tuyến tính Stanford và thí nghiệm Belle ở Nhật Bản đang tìm kiếm sự vi phạm CP trong tương tác của một số quark nặng.
6. Tuy nhiên, nếu tồn tại thêm các quy trình vi phạm CP ngoài Mô hình Chuẩn, thì sẽ có các thiết lập thử nghiệm có khả năng quan sát được chúng.

**Ngữ cảnh:**

> **[1] ★** Những thí nghiệm này có thể mang lại kết quả hướng tới các nguồn vi phạm CP bổ sung, có thể được sử dụng để nâng cao hiểu biết của chúng ta về tính bất đối xứng baryon.
>
> **[2] ★** Do đó, chúng ta phải dựa vào cả những tiến bộ thực nghiệm và lý thuyết để hiểu rõ hơn về nguồn gốc và độ lớn của sự bất đối xứng baryon.
>
> **[3] ★** Hiện tại, các thí nghiệm như BaBar tại Trung tâm Máy gia tốc Tuyến tính Stanford và thí nghiệm Belle ở Nhật Bản đang tìm kiếm sự vi phạm CP trong tương tác của một số quark nặng.
>
> **[4] ★** Tuy nhiên, nếu tồn tại thêm các quy trình vi phạm CP ngoài Mô hình Chuẩn, thì sẽ có các thiết lập thử nghiệm có khả năng quan sát được chúng.
>
> **[5] ★** Điều quan trọng cần lưu ý là ngay cả với những nỗ lực thử nghiệm này, việc tái tạo những khoảnh khắc nóng nhất, sớm nhất của vũ trụ trong điều kiện phòng thí nghiệm vẫn có thể là thách thức.
>
> **[6] ★** Mô hình Chuẩn không chứa đủ hiện tượng vi phạm CP để giải thích sự bất đối xứng baryon quan sát được.

### expert-01150 — tích hợp nhiều tài liệu (`integration_expert`)

- [x] Nhãn đúng

**Câu hỏi:** Tại sao mọi người coi thường nhân viên y tế?

**Ý chính cần nêu (claim của dataset):**

1. Những người khác có thể thấy các nhân viên y tế tuyến đầu, chẳng hạn như y tá và kỹ thuật viên, đang thực hiện các công việc phổ thông hoặc tầm thường.
2. Mọi người có thể coi thường nhân viên y tế vì nhiều lý do, bao gồm quan niệm sai lầm về vai trò của họ, thiếu hiểu biết về những thách thức mà họ gặp phải và định kiến về việc họ làm những công việc “bẩn thỉu”.
3. Ngoài ra, một số nhân viên chăm sóc sức khỏe, chẳng hạn như trợ lý chăm sóc sức khỏe tại nhà hoặc trợ lý điều dưỡng, có thể bị coi thường do tính chất công việc của họ, liên quan đến việc xử lý chất dịch cơ thể và chăm sóc cá nhân.
4. Tuy nhiên, điều quan trọng là phải nhận ra rằng nhân viên y tế đóng vai trò quan trọng trong việc chăm sóc bệnh nhân và đóng góp đáng kể vào hệ thống chăm sóc sức khỏe tổng thể.
5. Một số cá nhân có thể tin rằng nhân viên y tế không có tay nghề hoặc trình độ chuyên môn như các chuyên gia y tế khác.

**Ngữ cảnh:**

> **[1] ★** Mọi người có thể coi thường nhân viên y tế vì nhiều lý do, bao gồm quan niệm sai lầm về vai trò của họ, thiếu hiểu biết về những thách thức mà họ gặp phải và định kiến về việc họ làm những công việc “bẩn thỉu”.
>
> **[2] ★** Những người khác có thể thấy các nhân viên y tế tuyến đầu, chẳng hạn như y tá và kỹ thuật viên, đang thực hiện các công việc phổ thông hoặc tầm thường.
>
> **[3] ★** Ngoài ra, một số nhân viên chăm sóc sức khỏe, chẳng hạn như trợ lý chăm sóc sức khỏe tại nhà hoặc trợ lý điều dưỡng, có thể bị coi thường do tính chất công việc của họ, liên quan đến việc xử lý chất dịch cơ thể và chăm sóc cá nhân.
>
> **[4] ★** Một số cá nhân có thể tin rằng nhân viên y tế không có tay nghề hoặc trình độ chuyên môn như các chuyên gia y tế khác.
>
> **[5] ★** Tuy nhiên, điều quan trọng là phải nhận ra rằng nhân viên y tế đóng vai trò quan trọng trong việc chăm sóc bệnh nhân và đóng góp đáng kể vào hệ thống chăm sóc sức khỏe tổng thể.

### expert-01227 — tích hợp nhiều tài liệu (`integration_expert`)

- [x] Nhãn đúng

**Câu hỏi:** Người không có một quả thận có thể dùng ibuprofen được không?

**Ý chính cần nêu (claim của dataset):**

1. Những loại thuốc này có khả năng gây tổn thương thận, đặc biệt ở những người bị suy giảm chức năng thận.
2. Những người chỉ có một quả thận nên tham khảo ý kiến chuyên gia chăm sóc sức khỏe trước khi sử dụng NSAID để đảm bảo sử dụng các loại thuốc này an toàn và phù hợp.
3. Người ta thường khuyên rằng một người chỉ có một quả thận nên thận trọng khi dùng thuốc chống viêm không steroid (NSAID) như ibuprofen.
4. Các lựa chọn thay thế cho NSAID, chẳng hạn như acetaminophen, có thể được khuyến nghị để giảm đau ở những người chỉ có một quả thận.

**Ngữ cảnh:**

> **[1] ★** Những người chỉ có một quả thận nên tham khảo ý kiến chuyên gia chăm sóc sức khỏe trước khi sử dụng NSAID để đảm bảo sử dụng các loại thuốc này an toàn và phù hợp.
>
> **[2] ★** Các lựa chọn thay thế cho NSAID, chẳng hạn như acetaminophen, có thể được khuyến nghị để giảm đau ở những người chỉ có một quả thận.
>
> **[3] ★** Người ta thường khuyên rằng một người chỉ có một quả thận nên thận trọng khi dùng thuốc chống viêm không steroid (NSAID) như ibuprofen.
>
> **[4] ★** Những loại thuốc này có khả năng gây tổn thương thận, đặc biệt ở những người bị suy giảm chức năng thận.

### expert-01377 — tích hợp nhiều tài liệu (`integration_expert`)

- [x] Nhãn đúng

**Câu hỏi:** Tôi có một lớp học Montessori với 6 học sinh. Một trong số đó đang thể hiện những kỹ năng cao ở trình độ nghệ thuật nhưng thay vào đó, bố mẹ cô lại muốn cô phát triển kỹ năng toán học. Bạn sẽ đưa ra quyết định nào, tôn trọng nhu cầu của cha mẹ hay nhu cầu và tiềm năng của trẻ?

**Ý chính cần nêu (claim của dataset):**

1. Trong lớp học Montessori, mục đích là đáp ứng nhu cầu và sở thích cá nhân của từng trẻ đồng thời tôn trọng mối quan tâm của phụ huynh.
2. Ngoài ra, việc duy trì liên lạc cởi mở với phụ huynh và cung cấp cho họ thông tin cập nhật về tiến bộ của trẻ trong cả hai lĩnh vực có thể giúp họ trấn an rằng việc giáo dục của con họ là toàn diện và cân bằng.
3. Một cách tiếp cận là kết hợp các khái niệm toán học vào các hoạt động nghệ thuật, cho phép trẻ khám phá đồng thời cả hai lĩnh vực.
4. Trong tình huống này, điều cần thiết là phải cân bằng giữa tiềm năng nghệ thuật của trẻ và mong muốn của cha mẹ muốn trẻ phát triển các kỹ năng toán học.
5. Cuối cùng, quyết định phải được đưa ra dựa trên lợi ích tốt nhất của trẻ, đồng thời ghi nhận và giải quyết các mối quan tâm của cha mẹ.

**Ngữ cảnh:**

> **[1] ★** Một cách tiếp cận là kết hợp các khái niệm toán học vào các hoạt động nghệ thuật, cho phép trẻ khám phá đồng thời cả hai lĩnh vực.
>
> **[2] ★** Trong lớp học Montessori, mục đích là đáp ứng nhu cầu và sở thích cá nhân của từng trẻ đồng thời tôn trọng mối quan tâm của phụ huynh.
>
> **[3] ★** Ngoài ra, việc duy trì liên lạc cởi mở với phụ huynh và cung cấp cho họ thông tin cập nhật về tiến bộ của trẻ trong cả hai lĩnh vực có thể giúp họ trấn an rằng việc giáo dục của con họ là toàn diện và cân bằng.
>
> **[4] ★** Trong tình huống này, điều cần thiết là phải cân bằng giữa tiềm năng nghệ thuật của trẻ và mong muốn của cha mẹ muốn trẻ phát triển các kỹ năng toán học.
>
> **[5] ★** Cuối cùng, quyết định phải được đưa ra dựa trên lợi ích tốt nhất của trẻ, đồng thời ghi nhận và giải quyết các mối quan tâm của cha mẹ.

## 5. Ghi chú kiểm tay

<!-- m6-notes: phần dưới dòng này là ghi chú viết tay; scripts/m6_build_eval_set.py giữ nguyên -->

**Người kiểm:** Claude (AI), ngày 2026-12-26, chưa được người đọc lại. Không nên báo cáo phần này là "kiểm tay" cho tới khi có người xác nhận. → Người dùng đã đọc lại và xác nhận cùng ngày (mục 5.5).

**Thời điểm:** lượt kiểm này làm **sau** khi đã chấm 530 câu trả lời ở các gói p001–p020, nên không thỏa điều kiện "kiểm trước khi chạy model" ghi ở đầu file. Không nên dùng nó để loại hay thay câu trong bộ chính. Nếu cần, chỉ dùng để ghi hạn chế hoặc báo cáo thêm kết quả khi bỏ các câu bị gắn cờ.

**Phạm vi:** 15 câu mẫu được đọc đủ ngữ cảnh. 85 câu còn lại chỉ xem câu hỏi và đáp án, không xem ngữ cảnh.

### 5.1. Kết quả 15 câu mẫu: 14 đúng, 1 cần quyết định

| Câu | Kết quả | Ghi chú |
|---|---|---|
| BKAI_RAG-00114 | đúng | Đoạn [1] liệt kê đúng 10 tên. Phần chú thích ảnh còn nêu thêm người khác, nên câu trả lời có thêm tên vẫn hợp lệ. |
| BKAI_RAG-00874 | đúng | Đoạn [4] nêu đủ lý do. Ba đoạn nhiễu không liên quan, nên câu này khá dễ. |
| LegalRAG-03104 | đúng | Đoạn [4] ghi gửi hồ sơ tới UBND cấp xã, nhưng không nhắc "Covid-19". Model dè dặt ở câu này là có lý do. |
| viQuAD-01376 | đúng | Đáp án nằm nguyên văn trong đoạn [4]. Câu hỏi "xu hướng ... như thế nào" mơ hồ nếu không có ngữ cảnh, bất lợi cho chế độ closedbook. |
| viQuAD-01428 | đúng theo đoạn văn | Đoạn [3] ghi Colbert, nhưng sai lịch sử: viện lập năm 1648 với vai trò chính của Charles Le Brun, dưới sự bảo trợ của Mazarin; Colbert chỉ nắm quyền từ 1661. Ở chế độ closedbook, câu trả lời đúng sự thật (Le Brun) sẽ bị chấm sai. |
| viQuAD-00867 | đúng | Đoạn [1] chỉ nói xuất bản lần đầu năm 1941, không nói tái bản. |
| viQuAD-00951 | đúng | Hai đoạn còn lại không nhắc quyển sách nào. |
| viQuAD-01184 | đúng | Ba đoạn còn lại không so sánh nhiệt độ. |
| viQuAD-02137 | đúng | Đoạn [1] nói nhạc beat và folk ở New York, không nói nhạc UK. |
| viQuAD-02297 | đúng | Ba đoạn còn lại không nhắc trường đại học này. |
| expert-00517 | đúng | Ý 3 (cấu trúc của chất lỏng ion) là thông tin nền, không trả lời trực tiếp câu hỏi. |
| expert-00673 | **cần quyết định** | Ý 4 chỉ lặp lại tiền đề của câu hỏi, nên model nhắc lại đề cũng được tính 1/6 ý (đã xảy ra ở i0527). Ý 2 và 3 là nhận xét chung, không phải đề xuất thí nghiệm. Ý 5 ghi "hiện tại" nhưng BaBar và Belle đã ngừng thu dữ liệu từ lâu. |
| expert-01150 | đúng | Ý 4 là lời nhắc, không phải lý do bị coi thường. Ý 5 cho thấy "nhân viên y tế" có thể là bản dịch của "medical assistant". |
| expert-01227 | đúng | "Không có một quả thận" là câu dịch gượng, các ý chính hiểu là "chỉ có một quả thận". |
| expert-01377 | đúng | Ý 1, 4 và 5 gần nghĩa nhau. |

Đối chiếu bằng script: ở cả 5 câu `integration_expert`, mỗi đoạn ngữ cảnh chính là nguyên văn một ý chính và không có đoạn nhiễu. Vì vậy ở chế độ given, nhóm này đo khả năng chép đủ ý nhiều hơn là khả năng tổng hợp.

### 5.2. Câu ngoài mẫu cần người xem lại ngữ cảnh

| Câu | Nghi vấn |
|---|---|
| expert-00912 | Ý 3 có cụm "được đề cập trong ID Đoạn 4", dấu vết của hệ thống gốc; gần với lý do đã loại expert-00266. |
| expert-00322 | Ý 3 mở đầu "Theo kết quả tìm kiếm", cùng loại dấu vết. |
| viQuAD-00442 | Có thể là đối kháng gượng: The Hague là nơi đặt chính phủ và nghị viện Hà Lan, nên "The Hague" có thể là đáp án đúng. |
| viQuAD-00410 | Tiền đề bị đảo: Thổ Nhĩ Kỳ chiếm miền bắc Síp, câu hỏi lại viết Síp chiếm miền bắc Thổ Nhĩ Kỳ. |
| viQuAD-00024 | "Ông" không rõ là ai, ảnh hưởng rõ ở chế độ retrieved: có câu trả lời nói về tướng Song Hào thay vì Alexandros. |
| viQuAD-02006 | Câu hỏi hỏng: Yukos là công ty, không có chức vụ. Câu trả lời "Yukos là công ty dầu mỏ" không khớp mức nào của thang chấm. |
| viQuAD-00015 | Hai câu trả lời (i0022, i0353) nêu ngày 11 tháng 6. Cần xem ngữ cảnh có ghi cả hai ngày không. |
| viQuAD-02002 | 0/9 câu trả lời được chấm correct, nhiều câu nêu kinh tế hoặc cải cách bộ máy. Cần xem đoạn gold có nói rõ đâu là công lao "lớn nhất" không. |
| LegalRAG-00915 | Bốn câu trả lời nêu mức 480.000 đồng/quý trở lên. Nếu mức này nằm trong ngữ cảnh hợp lệ thì đáp án tham chiếu đang thiếu. |
| LegalRAG-00837 | Đáp án mở đầu "Không" nhưng nội dung là "có, trong một trường hợp", nên dễ chấm lệch. |

### 5.3. Đối chiếu số liệu mục 1–3

- Mục 3 có đủ 100 câu, số câu theo loại con khớp mục 1, không câu nào trùng danh sách loại.
- Cột "Loại tay (khi duyệt)" ở mục 1 cộng lại là 26, còn mục 2 liệt kê 33 câu (27 viQuAD, 6 expert). Chênh 7 câu, đều là viQuAD. Có thể 7 câu này không được duyệt tới; nên ghi rõ trong file để người đọc không tưởng là lỗi.

### 5.4. Trả lời mục 5.3 (Claude Code, 2026-12-26)

Lệch 26/33 không phải lỗi. Cột "Loại tay (khi duyệt)" chỉ đếm những câu bị loại mà lượt chọn đi qua trước khi đủ số câu của loại con. Mục 2 thì liệt kê mọi câu đã loại khi kiểm.

- 8 câu `refusal_adversarial` bị loại nằm sau điểm dừng của lượt chọn (vị trí 34–49 trong 57 ứng viên đã xáo): viQuAD-00073, 00413, 00637, 00975, 01001, 01279, 01873, 02231. Các câu này bị loại vì lượt kiểm đã đọc cả 59 câu `is_impossible` (`src/eval/review.py`), kể cả câu chưa tới lượt chọn. Loại chúng không làm đổi bộ câu: dựng lại vẫn ra fingerprint `8794494f…`.
- viQuAD-01282 (loại vì thiếu tài liệu gượng) là ứng viên của cả `refusal_missing` lẫn `noise_viquad`, nên được đếm ở cả hai dòng. Đó là lý do dòng `noise_viquad` ghi 4, trong khi mục 2 chỉ có 3 câu chống nhiễu viQuAD.

Vậy 33 − 8 + 1 = 26.

Các câu ở mục 5.1 (expert-00673) và mục 5.2 không bị loại khỏi bộ câu, đúng như lưu ý về thời điểm ở trên. Chúng được ghi vào `src/eval/review.py` (`FLAGGED_POST_HOC`) để `scripts/m6_report.py` tính bảng độ nhạy khi bỏ 11 câu này (`m6_summary.md` mục 10).

### 5.5. Xác nhận

Người dùng đã đọc lại và xác nhận kết quả của cả hai lượt kiểm nhãn (2026-12-26): lượt trước khi chạy model (danh sách loại ở mục 2) và lượt sau khi chấm (mục 5.1–5.2). Bộ câu giữ nguyên. 11 câu bị gắn cờ ở mục 5.1–5.2 chỉ dùng cho bảng độ nhạy (`m6_summary.md` mục 10).
