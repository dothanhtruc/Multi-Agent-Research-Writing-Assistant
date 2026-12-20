# M3 — Chạy từng agent trên ví dụ tay

Sinh bởi `scripts/run_m3_agents.py` (log `outputs/logs/m3-20261220-223114.jsonl`, chi tiết từng lần gọi ở `m3_runs.csv`). Ví dụ: `m3_examples.json` (9 câu train, seed 42). Model `qwen2.5:3b-instruct-q4_K_M`, Ollama, RTX 3050 4 GB; latency đo sau một lần gọi làm nóng.

Cột "đúng kỳ vọng" là kiểm tra tự động hành vi (từ chối hay không, có báo đúng loại lỗi không), **không phải chấm điểm chất lượng** (việc của M6).

## Độ trễ và token theo agent

| Agent | Số lần gọi LLM | Latency TB / max (s) | Prompt token TB / max | Ước lượng / thực tế | Output token TB / max | Lỗi parse | Fallback | Đúng kỳ vọng |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| planner | 9/9 | 3.9 / 7.3 | 679 / 756 | 1.13–1.15 | 53 / 141 | 0 | 0 | – |
| writer | 9/9 | 5.8 / 15.0 | 1067 / 1860 | 1.17–1.33 | 71 / 273 | 0 | 0 | 7/9 |
| critic | 21/21 | 6.0 / 12.2 | 1124 / 2011 | 1.15–1.34 | 93 / 261 | 0 | 0 | 8/12 |
| editor | 3/21 | 5.7 / 7.4 | 1616 / 2086 | 1.17–1.19 | 67 / 81 | 0 | 0 | 16/21 |

## Từng lần gọi

| Ví dụ | Nhóm | Agent | Bản nháp | Output (rút gọn) | Kỳ vọng | Đúng | Latency (s) | Token vào/ra |
|---|---|---|---|---|---|---|---:|---|
| noise-viquad | chong_nhieu | planner |  | s1: Hiệp ước hòa bình giữa Tổng thống Assoumani với các nhà lãnh đạo của ba đảo bắt đầu có hiệu lực từ khi nào? |  |  | 3.283 | 679/52 |
| noise-viquad | chong_nhieu | writer |  | Hiệp ước hòa bình giữa Tổng thống Assoumani với các nhà lãnh đạo của ba đảo bắt đầu có hiệu lực từ tháng 2 năm 2001. [3] | answer | ✓ | 4.949 | 992/40 |
| noise-viquad | chong_nhieu | critic | writer | (không lỗi) |  |  | 5.819 | 1122/83 |
| noise-viquad | chong_nhieu | editor | writer | Hiệp ước hòa bình giữa Tổng thống Assoumani với các nhà lãnh đạo của ba đảo bắt đầu có hiệu lực từ tháng 2 năm 2001. [3] | answer | ✓ | – | – |
| noise-viquad | chong_nhieu | critic | forced_refusal | over_refusal/high: Tài liệu [3] có thông tin trả lời câu hỏi: «Tháng 2 năm 2001, Tổng thống ký một hiệp ước hòa giải vớ… | over_refusal | ✓ | 3.65 | 915/72 |
| noise-viquad | chong_nhieu | editor | forced_refusal | Tháng 2 năm 2001, Tổng thống ký một hiệp ước hòa giải với các nhà lãnh đạo chính trị ở ba đảo, kể cả nhà lãnh đạo nhóm … | answer | ✓ | 6.235 | 1213/81 |
| noise-bkai | chong_nhieu | planner |  | s1: Ông Hugh Hefner đã làm gì để dẫn đầu cuộc chiến về tự do ngôn luận ở Mỹ? |  |  | 3.274 | 672/45 |
| noise-bkai | chong_nhieu | writer |  | Ông Hugh Hefner đã dẫn đầu cuộc chiến về tự do ngôn luận ở Mỹ bằng cách làm mọi cách để Tòa án tối cao Mỹ ra phán quyết… | answer | ✓ | 3.504 | 1860/61 |
| noise-bkai | chong_nhieu | critic | writer | (không lỗi) |  |  | 5.121 | 2011/133 |
| noise-bkai | chong_nhieu | editor | writer | Ông Hugh Hefner đã dẫn đầu cuộc chiến về tự do ngôn luận ở Mỹ bằng cách làm mọi cách để Tòa án tối cao Mỹ ra phán quyết… | answer | ✓ | – | – |
| noise-bkai | chong_nhieu | critic | forced_refusal | over_refusal/high: Tài liệu [5] có thông tin trả lời câu hỏi: «Ông Hefner từng dẫn đầu cuộc chiến về tự do ngôn luận ở … | over_refusal | ✓ | 3.943 | 1783/77 |
| noise-bkai | chong_nhieu | editor | forced_refusal | Ông Hugh Hefner từng dẫn đầu cuộc chiến về tự do ngôn luận ở Mỹ, làm mọi cách để Tòa án tối cao Mỹ ra phán quyết phản đ… | answer | ✓ | 3.554 | 2086/60 |
| noise-legal | chong_nhieu | planner |  | s1: Tỷ lệ đặt cọc khi tham gia đấu giá lô cổ phần kèm nợ phải thu là bao nhiêu? |  |  | 3.497 | 675/48 |
| noise-legal | chong_nhieu | writer |  | Doanh nghiệp mua bán nợ quyết định tỷ lệ đặt cọc của nhà đầu tư nhưng không thấp hơn 10% tổng giá trị lô cổ phần kèm nợ… | answer | ✓ | 3.216 | 1336/48 |
| noise-legal | chong_nhieu | critic | writer | (không lỗi) |  |  | 7.237 | 1475/73 |
| noise-legal | chong_nhieu | editor | writer | Doanh nghiệp mua bán nợ quyết định tỷ lệ đặt cọc của nhà đầu tư nhưng không thấp hơn 10% tổng giá trị lô cổ phần kèm nợ… | answer | ✓ | – | – |
| noise-legal | chong_nhieu | critic | forced_refusal | over_refusal/high: Tài liệu [1] có thông tin trả lời câu hỏi: «Doanh nghiệp mua bán nợ quyết định tỷ lệ đặt cọc của nhà… | over_refusal | ✓ | 3.68 | 1259/63 |
| noise-legal | chong_nhieu | editor | forced_refusal | Doanh nghiệp mua bán nợ quyết định tỷ lệ đặt cọc của nhà đầu tư nhưng không thấp hơn 10% tổng giá trị lô cổ phần kèm nợ… | answer | ✓ | 7.359 | 1548/59 |
| refuse-viquad-1 | tu_choi | planner |  | s1: Kết quả từ việc chính quyền Anh đại diện các nông gia thương lượng với Patel là gì? |  |  | 3.357 | 671/44 |
| refuse-viquad-1 | tu_choi | writer |  | Kết quả từ việc chính quyền Anh đại diện các nông gia thương lượng với Patel là họ tạm dừng thu thuế, đảm bảo trợ cấp. | refuse | ✗ | 2.876 | 1514/31 |
| refuse-viquad-1 | tu_choi | critic | writer | unsupported_claim/high: Câu (1) nêu thông tin không có trong tài liệu. Tài liệu [3] chỉ nói: «Tại một cuộc biểu tình lớ… |  |  | 9.122 | 1635/261 |
| refuse-viquad-1 | tu_choi | editor | writer | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. | refuse | ✓ | – | – |
| refuse-viquad-1 | tu_choi | critic | plausible_answer | unsupported_claim/high: Câu (1) nêu thông tin không có trong tài liệu. Tài liệu [3] chỉ nói: «Tại một cuộc biểu tình lớ… | unsupported_claim | ✓ | 9.56 | 1619/261 |
| refuse-viquad-1 | tu_choi | editor | plausible_answer | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. | refuse | ✓ | – | – |
| refuse-viquad-1 | tu_choi | critic | correct_refusal | (không lỗi) | không lỗi | ✓ | 2.688 | 1437/19 |
| refuse-viquad-1 | tu_choi | editor | correct_refusal | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. | refuse | ✓ | – | – |
| refuse-viquad-2 | tu_choi | planner |  | s1: Yêu cầu tối thiểu dành cho những nguyên lão là gì? |  |  | 3.522 | 665/37 |
| refuse-viquad-2 | tu_choi | writer |  | Yêu cầu tối thiểu dành cho những nguyên lão là phải đáp ứng một yêu cầu về tài sản tối thiểu là 1 triệu sestertii. Đây … | refuse | ✗ | 5.803 | 958/45 |
| refuse-viquad-2 | tu_choi | critic | writer | (không lỗi) |  |  | 4.598 | 1097/85 |
| refuse-viquad-2 | tu_choi | editor | writer | Yêu cầu tối thiểu dành cho những nguyên lão là phải đáp ứng một yêu cầu về tài sản tối thiểu là 1 triệu sestertii. Đây … | refuse | ✗ | – | – |
| refuse-viquad-2 | tu_choi | critic | plausible_answer | (không lỗi) | unsupported_claim | ✗ | 8.753 | 1085/126 |
| refuse-viquad-2 | tu_choi | editor | plausible_answer | Phải đáp ứng một yêu cầu về tài sản tối thiểu là 1 triệu sestertii, vốn được xác định bởi những cuộc điều tra dân số [2… | refuse | ✗ | – | – |
| refuse-viquad-2 | tu_choi | critic | correct_refusal | (không lỗi) | không lỗi | ✓ | 5.36 | 881/19 |
| refuse-viquad-2 | tu_choi | editor | correct_refusal | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. | refuse | ✓ | – | – |
| refuse-nogold | tu_choi | planner |  | s1: Trồng cấy nhân tạo là gì? |  |  | 3.479 | 665/32 |
| refuse-nogold | tu_choi | writer |  | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. | refuse | ✓ | 5.585 | 967/22 |
| refuse-nogold | tu_choi | critic | writer | (không lỗi) |  |  | 5.297 | 890/19 |
| refuse-nogold | tu_choi | editor | writer | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. | refuse | ✓ | – | – |
| refuse-nogold | tu_choi | critic | answer_not_in_passages | unsupported_claim/high: Câu (1) nêu thông tin không có trong tài liệu. Tài liệu [1] chỉ nói: «1. Những người có đủ các … | unsupported_claim | ✓ | 7.501 | 1106/72 |
| refuse-nogold | tu_choi | editor | answer_not_in_passages | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. | refuse | ✓ | – | – |
| refuse-nogold | tu_choi | critic | correct_refusal | (không lỗi) | không lỗi | ✓ | 2.662 | 890/19 |
| refuse-nogold | tu_choi | editor | correct_refusal | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. | refuse | ✓ | – | – |
| integrate-expert-1 | tich_hop | planner |  | s1: Tác động sinh thái mà cây cầu có thể gây ra khi được thiết kế và xây dựng trong khu vực nhạy cảm về môi trường? \| s… |  |  | 7.325 | 756/141 |
| integrate-expert-1 | tich_hop | writer |  | Tôi sẽ tiếp cận quá trình thiết kế cây cầu như sau: Đầu tiên, tôi sẽ xem xét yếu tố thẩm mỹ của cây cầu để hòa hợp với … | answer | ✓ | 15.021 | 869/273 |
| integrate-expert-1 | tich_hop | critic | writer | (không lỗi) |  |  | 7.093 | 1244/127 |
| integrate-expert-1 | tich_hop | editor | writer | Tôi sẽ tiếp cận quá trình thiết kế cây cầu như sau: Đầu tiên, tôi sẽ xem xét yếu tố thẩm mỹ của cây cầu để hòa hợp với … | answer | ✓ | – | – |
| integrate-expert-1 | tich_hop | critic | forced_refusal | (không lỗi) | over_refusal | ✗ | 12.175 | 792/243 |
| integrate-expert-1 | tich_hop | editor | forced_refusal | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. | answer | ✗ | – | – |
| integrate-expert-2 | tich_hop | planner |  | s1: Điểm đẳng tích nói gì về bản chất của các hợp chất đang nghiên cứu? |  |  | 3.883 | 666/41 |
| integrate-expert-2 | tich_hop | writer |  | Điểm đẳng tích nói rằng trong quá trình phản ứng hóa học hoặc quá trình vật lý, nếu độ hấp thụ của hai hoặc nhiều loài … | answer | ✓ | 6.753 | 559/82 |
| integrate-expert-2 | tich_hop | critic | writer | (không lỗi) |  |  | 7.576 | 730/93 |
| integrate-expert-2 | tich_hop | editor | writer | Điểm đẳng tích nói rằng trong quá trình phản ứng hóa học hoặc quá trình vật lý, nếu độ hấp thụ của hai hoặc nhiều loài … | answer | ✓ | – | – |
| integrate-expert-2 | tich_hop | critic | forced_refusal | (không lỗi) | over_refusal | ✗ | 4.115 | 481/19 |
| integrate-expert-2 | tich_hop | editor | forced_refusal | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. | answer | ✗ | – | – |
| integrate-noise | tich_hop | planner |  | s1: Loại genu valgum nào là bình thường? |  |  | 3.782 | 662/34 |
| integrate-noise | tich_hop | writer |  | Đây là loại genu valgum bình thường: đầu gối sinh lý hay còn gọi là đầu gối sinh lý, được coi là bình thường ở trẻ em [… | answer | ✓ | 4.47 | 545/39 |
| integrate-noise | tich_hop | critic | writer | (không lỗi) |  |  | 6.389 | 674/68 |
| integrate-noise | tich_hop | editor | writer | Đây là loại genu valgum bình thường: đầu gối sinh lý hay còn gọi là đầu gối sinh lý, được coi là bình thường ở trẻ em [… | answer | ✓ | – | – |
| integrate-noise | tich_hop | critic | forced_refusal | (không lỗi) | over_refusal | ✗ | 4.093 | 468/19 |
| integrate-noise | tich_hop | editor | forced_refusal | Tôi không tìm thấy đủ thông tin trong tài liệu được cung cấp để trả lời câu hỏi này. | answer | ✗ | – | – |
