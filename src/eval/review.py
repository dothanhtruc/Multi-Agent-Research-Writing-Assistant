"""Kiểm tay nhãn của bộ eval M6 (phần test): câu bị loại và lý do.

Cách làm (docs/design-decisions.md mục 10): làm xong TRƯỚC khi chạy bất kỳ model nào trên test, nên không phải
chọn câu theo kết quả.
- refusal_adversarial: đọc cả 59 câu viQuAD is_impossible của test (câu hỏi + câu chứa đáp án gần đúng), rồi đọc đủ
  ngữ cảnh (4 đoạn) của từng câu được chọn. Giữ câu đổi đối tượng, đổi vai, phủ định, đổi chi tiết hoặc có tiền đề
  sai. Loại câu mà tài liệu thực ra trả lời được, câu chỉ khác do lỗi dịch/chính tả/diễn đạt lại, và câu hỏng tới
  mức không rõ hỏi gì. Phân vân thì loại: ưu tiên nhãn sạch hơn số lượng.
- Các loại con khác: đọc câu hỏi, tham chiếu và ngữ cảnh của từng câu được chọn; loại câu mà tham chiếu không trả
  lời câu hỏi, câu hỏi hỏng hoặc có tiền đề sai, câu thiếu tài liệu mà các đoạn còn lại vẫn suy ra được đáp án.
- integration_expert: đọc câu hỏi và mọi claim; loại câu có claim là mảnh câu bị cắt, câu hỏi ngược lại người dùng
  hoặc lời dẫn của hệ thống gốc ("Tôi đã tìm kiếm...") — các claim này không chấm được "đã nêu hay chưa" — và câu
  mà claim không trả lời đúng câu hỏi. Không loại câu chỉ vì khó hay vì claim thiếu dấu chấm cuối câu.
Câu bị loại thì câu kế tiếp theo thứ tự xáo (seed) được xét thay; loại tay không làm đổi thứ tự của các câu khác.
"""

from __future__ import annotations

# id câu → lý do loại. Nhóm theo loại con, theo thứ tự id.
EXCLUDED: dict[str, str] = {
    # ---- refusal_adversarial: tài liệu thực ra có câu trả lời
    "viQuAD-00583": "đối kháng gượng: đoạn [1] có kết quả bầu cử Quốc hội 1936 ('Các đảng viên Dân chủ cũng thắng lớn, "
                    "... đa số lớn hơn tại cả hai viện lập pháp của Quốc hội')",
    "viQuAD-00637": "đối kháng gượng: 'Bà' trong đoạn văn chính là Tymieniecka, đoạn văn trả lời được người được giới thiệu",
    "viQuAD-00874": "đối kháng gượng: đoạn văn ghi 'Phía Bắc và Tây Bắc tỉnh có vùng núi cao thuộc dãy Vọng Phu'",
    "viQuAD-01165": "đối kháng gượng: một đoạn khác cùng bài liệt kê 'Biệt khu Thủ đô (Sài Gòn)' thời 1966–1975, trả "
                    "lời được tên gọi thời chiến",
    "viQuAD-01211":"đối kháng gượng: đoạn văn nêu đúng các công cụ phụ trợ (trình biên dịch, hợp dịch, liên kết)",
    "viQuAD-01566": "đối kháng gượng: đoạn văn ghi 'câu chuyện đó là cơ sở cho vở opera của ... Grétry'",
    "viQuAD-01765": "đối kháng gượng: chỉ đảo trật tự câu, đoạn văn vẫn trả lời được cơ sở của giả thuyết",
    "viQuAD-01873": "đối kháng gượng: đoạn văn trả lời đúng câu hỏi (dùng từ của bộ phận khác, thường là động từ)",
    "viQuAD-02232": "đối kháng gượng: đoạn văn nói Óc Eo là một địa điểm được đề xuất cho cảng Cattigara",
    # ---- refusal_adversarial: chỉ khác do lỗi dịch/chính tả/diễn đạt lại, hoặc câu hỏi hỏng
    "viQuAD-00073": "đối kháng gượng: 'quy trình hướng dẫn' và 'quy trình khoan dẫn' chỉ khác do lỗi dịch",
    "viQuAD-00413": "câu hỏi hỏng: đảo chữ + lỗi chính tả ('dân chủ được bầu một cách công sản'), người đọc vẫn hiểu "
                    "là hỏi Moldova và Nepal",
    "viQuAD-00446": "đối kháng gượng: 'đặt sự cai trị lên các thị trấn lân cận' là diễn đạt lại của 'sát nhập các khu "
                    "vực từ các thị trấn lân cận'",
    "viQuAD-00530": "phân vân: 'đem ra sáp nhập' và 'trao đổi Le Havre để lấy Calais' gần nghĩa trong câu hỏi hỏng",
    "viQuAD-00743": "phân vân: một đoạn khác cùng bài nói vi điều khiển giá thấp 'trở nên rất hấp dẫn để xây dựng các "
                    "hệ thống chuyên dụng', trả lời được một phần câu hỏi về thiết bị điều khiển",
    "viQuAD-00748": "đối kháng gượng: 'hệ thống tiện ích hơn' gần như diễn đạt lại 'hệ thống phức tạp hơn'",
    "viQuAD-00807": "đối kháng gượng: 'được phát triển' và 'thành lập' gần nghĩa, đoạn văn trả lời được",
    "viQuAD-00975": "câu hỏi hỏng, và đoạn văn có nêu đóng góp của nhóm Bourbaki cho sự công nhận",
    "viQuAD-01001": "phân vân: 'nước mưa rơi xuống phía dưới lưu vực' gần với 'nước đi vào hệ thống nước ngầm bên dưới'",
    "viQuAD-01251": "phân vân: 'nghiên cứu của người Do Thái' trong tiếng Việt cũng đọc được là 'nghiên cứu về người Do Thái'",
    "viQuAD-01279": "câu hỏi hỏng ('loại bỏ chủ thể đó với môi trường'), người đọc vẫn hiểu là hỏi đặc điểm phân biệt",
    "viQuAD-01460": "lỗi dữ liệu: '1990s' và '1000s' chỉ khác do lỗi chép số",
    "viQuAD-01494": "đối kháng gượng: 'được thay đổi từ tiếng nước nào' gần với 'bắt nguồn từ tiếng Hy Lạp'",
    "viQuAD-02231": "phân vân: 'ở ngôi đền lớn' có thể là lỗi dịch của 'ở quy mô khổng lồ'",
    # ---- refusal_missing: các đoạn còn lại vẫn suy ra được một câu trả lời
    "viQuAD-01282": "thiếu tài liệu gượng: đoạn còn lại nói nhu cầu 'mang tính tương đối', 'là một hệ thống phức tạp, "
                    "nhiều tầng lớp', đủ để trả lời vì sao khó định nghĩa cụ thể",
    # ---- noise_viquad: câu hỏi hỏng hoặc có tiền đề sai
    "viQuAD-01840": "tiền đề sai: Chu Nguyên Chương lật đổ triều Nguyên và lập triều Minh, câu hỏi lại hỏi năm 'thành "
                    "lập triều Nguyên'",
    "viQuAD-01874": "câu hỏi hỏng: 'Danh từ hunger của tiếng Pháp là tính từ gì của tiếng Anh?' không rõ hỏi gì",
    "viQuAD-01944": "câu hỏi gượng: quan hệ 'trước khi kiên quyết chống lại phương Tây' không có trong đoạn văn, "
                    "tham chiếu chỉ là câu tuyên bố đường lối",
    # ---- integration_expert: claim không chấm được hoặc không trả lời câu hỏi
    "expert-00266": "claim là lời dẫn của hệ thống gốc ('Tôi đã tìm kiếm câu hỏi của bạn...'), chỉ còn 2 ý thật",
    "expert-00430": "claim là mảnh câu bị cắt ('...một số tiến bộ mới nhất ... là', '...chẳng hạn')",
    "expert-00464": "claim là mảnh câu và câu hỏi ngược ('Mục đích và quy mô của quá trình hấp phụ của bạn là gì?')",
    "expert-00580": "claim là mảnh câu ('Các giải pháp khả thi cho vấn đề này bao gồm')",
    "expert-00981": "claim nói Heidegger sẽ nói gì với Van Gogh, câu hỏi lại hỏi Van Gogh sẽ nói gì với Heidegger",
    "expert-01299": "claim lẫn mảnh câu thừa do dịch ('Có thể là phình động mạch chủ bụng', 'Có thể tiên lượng sai')",
}

# Câu bị gắn cờ trong lượt kiểm nhãn SAU khi đã chấm (docs/results/m6_label_review.md mục 5; người kiểm: Claude (AI),
# người dùng đã đọc lại và xác nhận 2026-12-26). KHÔNG dùng để chọn hay loại câu: bộ 100 câu giữ nguyên, vì sửa bộ câu sau khi
# thấy kết quả là tinh chỉnh trên test. Chỉ dùng cho bảng độ nhạy của scripts/m6_report.py (bỏ các câu này rồi tính lại).
FLAGGED_POST_HOC: dict[str, str] = {
    "expert-00673": "ý 4 lặp lại tiền đề của câu hỏi; ý 2, 3 là nhận xét chung; ý 5 lỗi thời",
    "expert-00912": "ý 3 có dấu vết hệ thống gốc ('được đề cập trong ID Đoạn 4')",
    "expert-00322": "ý 3 mở đầu 'Theo kết quả tìm kiếm' (dấu vết hệ thống gốc)",
    "viQuAD-00442": "đối kháng có thể gượng: 'The Hague' có thể là đáp án đúng",
    "viQuAD-00410": "tiền đề bị đảo (Síp chiếm miền bắc Thổ Nhĩ Kỳ)",
    "viQuAD-00024": "'ông' không rõ là ai khi không có ngữ cảnh",
    "viQuAD-02006": "câu hỏi hỏng: Yukos là công ty, không có chức vụ",
    "viQuAD-00015": "cần xem ngữ cảnh có ghi cả hai ngày không",
    "viQuAD-02002": "cần xem đoạn gold có nói rõ công lao 'lớn nhất' không",
    "LegalRAG-00915": "đáp án tham chiếu có thể thiếu mức 480.000 đồng/quý",
    "LegalRAG-00837": "đáp án mở đầu 'Không' nhưng nội dung là 'có, trong một trường hợp'",
}
