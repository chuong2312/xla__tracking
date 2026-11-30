"""Bảng màu cố định cho ID chung: cùng một ID luôn cùng một màu ở mọi camera và trên bản đồ nhìn từ trên.

Người xem video đánh giá hệ thống bằng mắt: "một người có giữ một màu không?". Vì vậy màu chỉ phụ thuộc
vào số ID (không phụ thuộc camera, frame hay thứ tự xuất hiện). ID âm (−1, chưa có ID chung) luôn là màu xám.
Màu theo thứ tự BGR của OpenCV. Công thức: màu = BẢNG_MÀU[(gid − 1) mod số màu].
"""
from __future__ import annotations

# 10 màu đậm, khác nhau rõ (BGR).
PALETTE: tuple[tuple[int, int, int], ...] = (
    (40, 40, 220),    # đỏ
    (200, 110, 20),   # xanh dương
    (50, 160, 50),    # xanh lá
    (0, 140, 255),    # cam
    (170, 50, 150),   # tím
    (170, 170, 0),    # xanh ngọc
    (30, 200, 230),   # vàng
    (130, 130, 255),  # hồng
    (20, 90, 140),    # nâu
    (200, 60, 200),   # tím hồng
)

UNKNOWN_COLOR: tuple[int, int, int] = (128, 128, 128)


def color_for(gid: int) -> tuple[int, int, int]:
    """Màu BGR của một ID chung; ID âm (chưa gán) là xám."""
    if gid < 0:
        return UNKNOWN_COLOR
    return PALETTE[(gid - 1) % len(PALETTE)]


def label_for(gid: int) -> str:
    """Nhãn hiển thị: "ID 3" hoặc "?" khi chưa có ID chung."""
    return "?" if gid < 0 else f"ID {gid}"


def text_color(background: tuple[int, int, int]) -> tuple[int, int, int]:
    """Chữ đen trên nền sáng, chữ trắng trên nền tối (độ sáng = 0,114·B + 0,587·G + 0,299·R, ngưỡng 150)."""
    blue, green, red = background
    luminance = 0.114 * blue + 0.587 * green + 0.299 * red
    return (0, 0, 0) if luminance > 150 else (255, 255, 255)
