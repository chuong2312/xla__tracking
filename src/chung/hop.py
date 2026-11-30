"""Hình học hộp dùng chung: scale, IoU, tâm, điểm chân, hợp, độ phủ, chạm mép, cắt ảnh theo hộp.

Mọi hộp có dạng (x, y, w, h): (x, y) là góc trên trái, tính bằng pixel.
"""
from collections.abc import Sequence

import numpy as np

Box = tuple[int, int, int, int]


def scale_rect(rect: Sequence[float], sx: float, sy: float) -> tuple[int, int, int, int]:
    """Scale box theo trục ngang/dọc và làm tròn từng thành phần."""
    if len(rect) != 4:
        raise ValueError("rect phải có 4 phần tử")
    scaled = []
    for index, value in enumerate(rect):
        factor = sx if index % 2 == 0 else sy
        scaled.append(int(round(value * factor)))
    return tuple(scaled)  # type: ignore[return-value]


def iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """IoU = diện tích giao / diện tích hợp của hai box (x, y, w, h); box suy biến cho IoU bằng 0."""
    if len(box_a) != 4 or len(box_b) != 4:
        raise ValueError("Box phải có dạng (x,y,w,h)")
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def iou_matrix(boxes_a: Sequence[Sequence[float]], boxes_b: Sequence[Sequence[float]]) -> np.ndarray:
    """Tạo ma trận IoU kích thước len(A) x len(B)."""
    rows = [[iou(a, b) for b in boxes_b] for a in boxes_a]
    return np.array(rows, dtype=float).reshape((len(boxes_a), len(boxes_b)))


def coverage(inner: Sequence[float], outer: Sequence[float]) -> float:
    """Tỉ lệ diện tích của `inner` nằm trong `outer` (0–1): diện tích giao / diện tích `inner`.

    Khác IoU ở chỗ chỉ chia cho diện tích `inner`, nên một box nhỏ nằm gọn trong box lớn cho 1.
    """
    ix, iy, iw, ih = inner
    ox, oy, ow, oh = outer
    if iw <= 0 or ih <= 0:
        return 0.0
    overlap_w = max(0.0, min(ix + iw, ox + ow) - max(ix, ox))
    overlap_h = max(0.0, min(iy + ih, oy + oh) - max(iy, oy))
    return overlap_w * overlap_h / (iw * ih)


def center(box: Sequence[float]) -> tuple[float, float]:
    """Tâm của box (x, y, w, h): (x + w/2, y + h/2)."""
    x, y, w, h = box
    return (x + w / 2.0, y + h / 2.0)


def foot_point(box: Sequence[float]) -> tuple[float, float]:
    """Điểm chân của box (x, y, w, h): điểm giữa cạnh dưới, tức chỗ chân chạm sàn."""
    x, y, w, h = box
    return (x + w / 2.0, y + h)


def union_box(boxes: Sequence[Sequence[float]]) -> Box:
    """Box nhỏ nhất bao tất cả các box, làm tròn xuống số nguyên (cắt phần thập phân)."""
    left = min(b[0] for b in boxes)
    top = min(b[1] for b in boxes)
    right = max(b[0] + b[2] for b in boxes)
    bottom = max(b[1] + b[3] for b in boxes)
    return (int(left), int(top), int(right - left), int(bottom - top))


def stacked_vertically(a: Sequence[float], b: Sequence[float], min_overlap: float = 0.5) -> bool:
    """Hai box có nằm chồng theo chiều dọc không: phần chung theo chiều ngang ≥ min_overlap × bề rộng box hẹp hơn.

    Mảnh thân và mảnh chân của một người nằm trên dưới nhau; hai người đi cạnh nhau nằm ngang hàng.
    """
    overlap = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    return overlap >= min_overlap * min(a[2], b[2])


def touches_border(box: Sequence[float], image_size: Sequence[int], border_px: float) -> bool:
    """Box có chạm (hoặc cách mép ảnh trong vòng `border_px` pixel) mép ảnh không.

    `image_size` là (rộng, cao). Lưu ý numpy `shape` là (cao, rộng): phải đảo lại trước khi gọi.
    """
    x, y, w, h = box
    width, height = image_size
    return x <= border_px or y <= border_px or x + w >= width - border_px or y + h >= height - border_px


def clipped_slices(left: int, top: int, right: int, bottom: int) -> tuple[slice, slice]:
    """Cặp slice (hàng, cột) của vùng [left, right) x [top, bottom), chặn cạnh âm về 0.

    Chỉ chặn phía 0 (cạnh vượt phía lớn thì numpy tự cắt), nên dùng được để cắt ảnh hoặc tô mask:
    ảnh[clipped_slices(...)]. Người gọi tự quyết cách làm tròn các cạnh.
    """
    return (slice(max(0, top), max(0, bottom)), slice(max(0, left), max(0, right)))
