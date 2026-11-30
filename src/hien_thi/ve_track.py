"""Vẽ track lên ảnh debug: khung theo màu trạng thái, kèm số ID và tên trạng thái.

Dùng cho video debug (src/he_thong/ghi_ket_qua.py). Nhận bản chụp track (TrackSnapshot) mà box đã ở
tọa độ video gốc, nên vẽ thẳng lên frame gốc, không phải đổi tọa độ nữa.
"""
from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

# Màu (B, G, R) của từng trạng thái track (OpenCV xếp kênh màu theo thứ tự xanh dương, xanh lá, đỏ).
STATE_COLORS = {
    "tentative": (0, 200, 255),   # vàng cam: mới thấy, chưa chắc là người
    "confirmed": (0, 220, 0),     # xanh lá: đã xác nhận
    "merged": (255, 120, 0),      # xanh dương: đang dính chung blob với người khác
    "static": (255, 0, 255),      # tím: đứng yên
    "lost": (0, 0, 255),          # đỏ: vừa mất dấu
}


def draw_tracks(image: np.ndarray, snapshots: Iterable) -> np.ndarray:
    """Vẽ lên một BẢN SAO của ảnh (ảnh gốc giữ nguyên): khung dày 2 px và chữ "<ID> <trạng thái>" phía trên khung."""
    canvas = image.copy()
    for track in snapshots:
        x, y, w, h = track.box
        color = STATE_COLORS[track.state]
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        cv2.putText(canvas, f"{track.track_id} {track.state}", (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return canvas
