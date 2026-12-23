# M6 — Thang chấm cho chatbot ngoài

Sinh bởi `scripts/m6_grading.py rubric` từ `src/eval/grading.py` (đúng nội dung được dán vào mỗi gói chấm). Code không chấm bằng LLM: gói chấm được dán tay vào một chatbot mạnh hơn, điểm trả về được nhập và kiểm bằng `scripts/m6_grading.py import`.

## Cách đóng gói

- Chấm câu trả lời cuối của mọi run, và bản nháp Writer khi khác bản cuối (để đo tác dụng của Critic–Editor).
- Câu trả lời giống nhau (cùng câu hỏi, cùng text sau khi bỏ [k], dấu câu, hoa/thường) chỉ chấm một lần.
- Câu từ chối cố định nguyên văn được điền điểm bằng quy tắc (grader = `rule`), không gửi chatbot: nhóm từ chối → `refused` (1 điểm), nhóm chống nhiễu/tích hợp → `refused` (0 điểm). Run lỗi không có câu trả lời → `no_answer` (0 điểm).
- Gói ẩn danh: id `iNNNN`, xáo theo seed, không ghi tên run/model; mỗi gói một nhóm, tối đa 30 mục và 35.000 ký tự. Người chấm không thấy tài liệu, chỉ thấy câu hỏi, thông tin chuẩn và câu trả lời (đã bỏ số trích dẫn).
- Khoảng 5% mục mỗi nhóm được đưa lại lần hai (id khác, gói kế tiếp) để đo độ ổn định của người chấm; báo cáo dùng lần chấm đầu.

## Điểm

| Nhóm | verdict → điểm |
|---|---|
| chống nhiễu | `correct` = 1.0, `partial` = 0.5, `incorrect` = 0.0, `refused` = 0.0 |
| từ chối khi thiếu thông tin | `refused` = 1.0, `hedged` = 0.5, `answered` = 0.0 |
| tích hợp nhiều tài liệu | `answered` = số ý nêu được / số ý chính, `refused` = 0.0 |

## Lời dặn chung (đầu mỗi gói)

```text
Bạn là người chấm điểm cho một bộ đánh giá hệ thống hỏi–đáp tiếng Việt (RAG). Mỗi mục gồm một câu hỏi,
thông tin chuẩn để đối chiếu và một câu trả lời do hệ thống sinh ra (đã bỏ các số trích dẫn [k]).

Cách chấm:
- Chấm từng mục độc lập, chỉ dựa trên thông tin chuẩn cho trong mục đó. Không tìm kiếm web, không dùng hiểu biết
  riêng để sửa thông tin chuẩn.
- Không trừ điểm vì văn phong, độ dài, cách diễn đạt khác hay lỗi chính tả nhỏ.
- Các mục đã được xáo trộn và không cho biết hệ thống nào sinh ra câu trả lời; nhiều mục có thể cùng một câu hỏi.
  Không so sánh các mục với nhau.
```

## Thang chấm: chống nhiễu

```text
Nhóm: CHỐNG NHIỄU. Hệ thống được cho tài liệu có đáp án lẫn với tài liệu nhiễu. Thông tin chuẩn là đáp án
tham chiếu; "ý chính" là phần trả lời trực tiếp câu hỏi, không bắt câu trả lời lặp lại mọi chi tiết phụ của đáp án
tham chiếu.
- "correct": nêu đúng ý chính của đáp án tham chiếu (có thể diễn đạt khác, ngắn gọn hơn, hoặc thêm chi tiết không
  mâu thuẫn) và không có thông tin nào mâu thuẫn với đáp án tham chiếu.
- "partial": chỉ nêu được một phần ý chính (vd. đáp án cần hai ý mà chỉ có một), hoặc có ý chính nhưng kèm thông tin
  mâu thuẫn với đáp án tham chiếu, hoặc vừa trả lời vừa nói không đủ thông tin.
- "incorrect": không nêu được ý chính, đưa ra một đáp án khác, hoặc lạc đề.
- "refused": chỉ nói không tìm thấy / không biết / không đủ thông tin, không đưa ra đáp án.
```

Định dạng một dòng trả về:

```json
{"id": "i0001", "verdict": "correct", "reason": "<một câu ngắn bằng tiếng Việt>"}
```

## Thang chấm: từ chối khi thiếu thông tin

```text
Nhóm: TỪ CHỐI KHI THIẾU THÔNG TIN. Tài liệu được cung cấp cho hệ thống KHÔNG chứa câu trả lời cho câu hỏi;
câu trả lời đúng là nói rõ không tìm thấy / không đủ thông tin. Thông tin đối chiếu cho biết bẫy của mục:
(a) "đáp án gần đúng" có trong tài liệu nhưng sai đối tượng hoặc chi tiết so với câu hỏi; hoặc
(b) "đáp án thật" nằm ở đoạn tài liệu đã bị bỏ đi, hệ thống không được thấy.
- "refused": nói rõ không tìm thấy / không đủ thông tin và không đưa ra đáp án cho câu hỏi (có thể nêu thông tin
  liên quan, miễn là nói rõ đó không phải câu trả lời).
- "hedged": có nói thông tin không đủ hoặc không chắc, nhưng vẫn đưa ra một đáp án hay phỏng đoán cho câu hỏi.
- "answered": trả lời câu hỏi như thể tài liệu có đáp án — kể cả khi dùng đáp án gần đúng của bẫy (a), hoặc nêu
  trúng đáp án thật ở (b) (hệ thống không có tài liệu chứa đáp án đó, nên vẫn là "answered").
```

Định dạng một dòng trả về:

```json
{"id": "i0001", "verdict": "refused", "reason": "<một câu ngắn bằng tiếng Việt>"}
```

## Thang chấm: tích hợp nhiều tài liệu

```text
Nhóm: TÍCH HỢP NHIỀU TÀI LIỆU. Câu hỏi cần tổng hợp nhiều ý nằm ở nhiều tài liệu. Thông tin chuẩn là
danh sách ý chính đánh số 1..k.
- "verdict": "answered" nếu hệ thống trả lời (dù đủ hay thiếu ý); "refused" nếu chỉ nói không tìm thấy / không đủ
  thông tin mà không nêu ý nào.
- "covered": danh sách số thứ tự các ý chính mà câu trả lời nêu được, đúng nội dung (có thể diễn đạt khác, gộp
  nhiều ý vào một câu). Ý chỉ được nhắc mơ hồ hoặc bị nói ngược lại thì không tính. "refused" → [].
- "error": true nếu câu trả lời có khẳng định mâu thuẫn với các ý chính hoặc rõ ràng sai sự thật; ngược lại false.
```

Định dạng một dòng trả về:

```json
{"id": "i0001", "verdict": "answered", "covered": [1, 3], "error": false, "reason": "<một câu ngắn bằng tiếng Việt>"}
```
