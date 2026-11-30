"""Bản sao ĐÓNG BĂNG của iter_video và iou từ src/chung (QĐ-36).

Hệ thống cũ (legacy/) không còn phụ thuộc cấu trúc thư mục src/ của hệ thống mới, nên dù src/ đổi
tên hay tách file thì hệ thống cũ vẫn chạy như trước. Không sửa file này.
"""
from pathlib import Path
from collections.abc import Iterator, Sequence
import cv2
import numpy as np

def iter_video(path: str | Path, resize_to: tuple[int, int] | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Đọc video lần lượt, trả chỉ số frame và ảnh BGR."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Không mở được video: {path}")
    try:
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok: break
            if resize_to is not None: frame = cv2.resize(frame, resize_to)
            yield index, frame
            index += 1
    finally: cap.release()

def iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Tính IoU cho hai box (x,y,w,h), box suy biến cho IoU bằng 0."""
    if len(box_a) != 4 or len(box_b) != 4: raise ValueError("Box phải có dạng (x,y,w,h)")
    ax, ay, aw, ah = box_a; bx, by, bw, bh = box_b
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0: return 0.0
    iw = max(0.0, min(ax+aw,bx+bw)-max(ax,bx)); ih = max(0.0,min(ay+ah,by+bh)-max(ay,by))
    inter = iw*ih; union = aw*ah+bw*bh-inter
    return inter/union if union > 0 else 0.0
