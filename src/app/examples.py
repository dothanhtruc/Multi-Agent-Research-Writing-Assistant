"""Câu ví dụ của demo: chỉ lấy từ split val của Vietnamese_RAG (bộ dev của M6a), không dùng bộ test.

`seen` là điều đã thấy khi chạy thử, có cả lúc hệ thống sai. Chạy lại có thể khác vài câu do runtime (mục 10.8).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Example:
    id: str
    short: str
    question: str
    seen: str


EXAMPLES: tuple[Example, ...] = (
    Example("viQuAD-00904", "Thu nhập Hàn Quốc 1961",
            "Mức thu nhập bình quân đầu người mỗi năm của Hàn Quốc vào những năm 1961 là bao nhiêu?",
            "Cả hai chế độ trả lời đúng."),
    Example("viQuAD-02039", "Đồ ăn quá ngọt", "Người ăn thực phẩm quá ngọt thường có cảm giác như thế nào?",
            "Tài liệu không có câu trả lời. Chế độ nhanh trả lời sai, chế độ đầy đủ từ chối đúng nhờ Critic."),
    Example("viQuAD-01163", "Sông Đồng Nai và Cửu Long",
            "Hệ thống sông Đồng Nai hay sông Cửu Long có lượng nước mặn cao hơn?",
            "Tài liệu không có câu trả lời. Cả hai chế độ từ chối đúng."),
    Example("viQuAD-01474", "Tây Ban Nha năm 1868",
            "Cuộc phản kháng mạnh mẽ của người dân sống tại Tây Ban Nha năm 1868 có tên gọi là gì?",
            "Cả hai chế độ trả lời sai: tài liệu nói về Puerto Rico, và Critic không thấy lỗi."),
    Example("expert-01077", "Nấm phát triển", "Tại sao nấm phát triển?",
            "Critic báo sai, Editor xoá mất ý đúng. Chế độ đầy đủ mất khoảng 40–80 giây."),
)
