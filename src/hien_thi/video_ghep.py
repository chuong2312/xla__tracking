"""Vẽ một camera (khung màu theo ID chung) và ghép các camera thành một khung hình video.

Chỉ là code vẽ, không có thuật toán. Ảnh gốc 360×288 nhỏ nên được phóng `scale` lần trước khi vẽ để chữ
"ID n" đọc được. Cách ghép: 1 camera một ô, 2 camera cạnh nhau, 3–4 camera lưới 2×2 (ô trống tô đen).
Các camera có thể khác cỡ (cảnh hành lang: 1280×720 và 640×368): mọi ô được co về CÙNG chiều cao (chiều cao nhỏ
nhất), giữ tỉ lệ rộng/cao; hàng nào hẹp hơn hàng rộng nhất thì phần thừa bên phải tô đen.
"""
from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from src.hien_thi.mau_id import color_for, label_for, text_color

FONT = cv2.FONT_HERSHEY_SIMPLEX
BOX_THICKNESS = 3
LEGEND_HEIGHT = 36  # nhãn ID không được chồng lên dòng chú thích ở mép trên (pixel)


def grid_shape(count: int) -> tuple[int, int]:
    """(số hàng, số cột) lưới ô camera: 1 → 1×1, 2 → 1×2, 3 hoặc 4 → 2×2."""
    if count <= 1:
        return (1, 1)
    if count == 2:
        return (1, 2)
    return (2, 2)


def same_height_sizes(sizes: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Cỡ (rộng, cao) của từng ô sau khi co về cùng chiều cao H = chiều cao nhỏ nhất: rộng' = round(rộng · H / cao)."""
    height = min(h for _, h in sizes)
    return [(max(1, int(round(w * height / h))), height) for w, h in sizes]


def tiled_size(sizes: Sequence[tuple[int, int]]) -> tuple[int, int]:
    """(rộng, cao) của ảnh ghép các ô có cỡ (rộng, cao) `sizes`: rộng = hàng rộng nhất, cao = số hàng × H."""
    rows, cols = grid_shape(len(sizes))
    scaled = same_height_sizes(sizes)
    widths = [sum(w for w, _ in scaled[row * cols:(row + 1) * cols]) for row in range(rows)]
    return (max(widths), scaled[0][1] * rows)


def draw_label(image: np.ndarray, text: str, origin: tuple[int, int], background: tuple[int, int, int],
               font_scale: float = 0.9, thickness: int = 2) -> None:
    """Chữ trên nền tô đặc; `origin` là góc trên-trái của nền. Nền bị ép nằm trong ảnh."""
    (width, height), baseline = cv2.getTextSize(text, FONT, font_scale, thickness)
    pad = 4
    box_w = width + 2 * pad
    box_h = height + baseline + 2 * pad
    x = int(min(max(origin[0], 0), max(image.shape[1] - box_w, 0)))
    y = int(min(max(origin[1], 0), max(image.shape[0] - box_h, 0)))
    cv2.rectangle(image, (x, y), (x + box_w, y + box_h), background, -1)
    cv2.putText(image, text, (x + pad, y + pad + height), FONT, font_scale, text_color(background),
                thickness, cv2.LINE_AA)


def draw_camera(image: np.ndarray, boxes: Sequence[tuple[int, tuple[int, int, int, int]]], camera: str,
                frame: int, scale: float = 2) -> np.ndarray:
    """Ảnh camera đã phóng `scale` lần, vẽ khung dày màu theo ID, nhãn "ID n", dòng chú thích tên camera + frame.

    `boxes`: các cặp (gid, (x, y, w, h)) ở tọa độ video gốc; gid âm vẽ xám với nhãn "?". `scale` có thể lẻ (để các
    camera khác cỡ ra cùng chiều cao); chữ vẽ SAU khi phóng nên luôn cùng cỡ chữ.
    """
    canvas = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    for gid, (x, y, w, h) in boxes:
        color = color_for(gid)
        top_left = (int(round(x * scale)), int(round(y * scale)))
        bottom_right = (int(round((x + w) * scale)), int(round((y + h) * scale)))
        cv2.rectangle(canvas, top_left, bottom_right, color, BOX_THICKNESS)
        draw_label(canvas, label_for(gid), (top_left[0] - 1, max(top_left[1] - 30, LEGEND_HEIGHT)), color)
    draw_label(canvas, f"{camera} | frame {frame}", (0, 0), (0, 0, 0))
    return canvas


def tile(images: Sequence[np.ndarray]) -> np.ndarray:
    """Ghép các ảnh thành lưới (xem grid_shape): co về cùng chiều cao, ghép từng hàng, hàng hẹp đệm đen bên phải."""
    rows, cols = grid_shape(len(images))
    sizes = same_height_sizes([(image.shape[1], image.shape[0]) for image in images])
    width, height = tiled_size([(image.shape[1], image.shape[0]) for image in images])
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    for index, (image, (tile_w, tile_h)) in enumerate(zip(images, sizes)):
        row, col = divmod(index, cols)
        if image.shape[:2] != (tile_h, tile_w):
            image = cv2.resize(image, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        left = sum(w for w, _ in sizes[row * cols:row * cols + col])
        canvas[row * tile_h:(row + 1) * tile_h, left:left + tile_w] = image
    return canvas
