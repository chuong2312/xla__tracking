"""Bản đồ nhìn từ trên: vị trí chân (mét) của từng người, chấm màu theo ID chung, vệt đi ngắn, lưới 1 m.

Quy ước: x sang phải, y xuống dưới (cùng chiều với bản đồ sàn của EPFL). Mỗi camera có một dấu riêng
(tròn, vuông, tam giác, thoi) để thấy hai camera cùng thấy một người có đặt hai chấm gần nhau không.
Phạm vi bản đồ lấy từ dữ liệu + lề, cố định cả video để chấm không "nhảy". Chỉ là code vẽ.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Iterable, Sequence

import cv2
import numpy as np

from src.hien_thi.mau_id import color_for, label_for
from src.hien_thi.video_ghep import draw_label

BACKGROUND = (35, 35, 35)
GRID_COLOR = (80, 80, 80)
GRID_TEXT = (200, 200, 200)
MARKERS = ("tron", "vuong", "tam_giac", "thoi")
MARKER_NAMES = ("tron", "vuong", "tam giac", "thoi")
MAX_TRAIL_GAP = 5  # hai điểm cách nhau quá số frame này thì không nối (người biến mất rồi hiện lại)


def bounds_from_points(points: Iterable[tuple[float, float]], margin_m: float = 0.5,
                       trim_percent: float = 1.0) -> tuple[float, float, float, float]:
    """(x_min, x_max, y_min, y_max) mét bao các điểm + lề; không có điểm thì khung 0–4 m.

    Bỏ `trim_percent`% điểm xa nhất mỗi đầu (điểm chiếu sai ra rất xa làm bản đồ co nhỏ lại); điểm nằm
    ngoài khung vẫn được vẽ nhưng bị cắt bởi mép ảnh.
    """
    points = list(points)
    if not points:
        return (0.0, 4.0, 0.0, 4.0)
    xs = np.array([p[0] for p in points])
    ys = np.array([p[1] for p in points])
    low, high = trim_percent, 100.0 - trim_percent
    return (float(np.percentile(xs, low)) - margin_m, float(np.percentile(xs, high)) + margin_m,
            float(np.percentile(ys, low)) - margin_m, float(np.percentile(ys, high)) + margin_m)


def fit_scale(bounds: tuple[float, float, float, float], panel_size: tuple[int, int]) -> float:
    """Số pixel cho 1 mét sao cho cả khung `bounds` vừa ô (rộng, cao) = panel_size, giữ đúng tỉ lệ."""
    width_m = max(bounds[1] - bounds[0], 1e-6)
    height_m = max(bounds[3] - bounds[2], 1e-6)
    return min(panel_size[0] / width_m, panel_size[1] / height_m)


def draw_marker(image: np.ndarray, center: tuple[int, int], kind: str, color: tuple[int, int, int], radius: int) -> None:
    """Một dấu tô đặc viền trắng: tròn, vuông, tam giác hoặc thoi."""
    x, y = center
    if kind == "tron":
        cv2.circle(image, center, radius, color, -1, cv2.LINE_AA)
        cv2.circle(image, center, radius, (255, 255, 255), 1, cv2.LINE_AA)
        return
    shapes = {
        "vuong": [(x - radius, y - radius), (x + radius, y - radius), (x + radius, y + radius), (x - radius, y + radius)],
        "tam_giac": [(x, y - radius - 2), (x + radius + 2, y + radius), (x - radius - 2, y + radius)],
        "thoi": [(x, y - radius - 3), (x + radius + 3, y), (x, y + radius + 3), (x - radius - 3, y)],
    }
    polygon = np.array(shapes[kind], dtype=np.int32)
    cv2.fillPoly(image, [polygon], color, cv2.LINE_AA)
    cv2.polylines(image, [polygon], True, (255, 255, 255), 1, cv2.LINE_AA)


class TopView:
    """Bản đồ trên xuống: gọi `render(frame, points)` mỗi frame; vệt đi dài `trail_frames` frame gần nhất."""

    def __init__(self, bounds: tuple[float, float, float, float], panel_size: tuple[int, int],
                 cameras: Sequence[str], trail_frames: int = 50) -> None:
        self.bounds = bounds
        self.panel_size = panel_size
        self.cameras = list(cameras)
        self.trail_frames = trail_frames
        self.scale = fit_scale(bounds, panel_size)
        self.offset = ((panel_size[0] - self.scale * (bounds[1] - bounds[0])) / 2,
                       (panel_size[1] - self.scale * (bounds[3] - bounds[2])) / 2)
        self.trails: dict[tuple[int, str], deque] = defaultdict(deque)

    def to_pixel(self, x_m: float, y_m: float) -> tuple[int, int]:
        """Mét → pixel của ô bản đồ."""
        return (int(round(self.offset[0] + (x_m - self.bounds[0]) * self.scale)),
                int(round(self.offset[1] + (y_m - self.bounds[2]) * self.scale)))

    def _draw_grid(self, canvas: np.ndarray) -> None:
        """Lưới mỗi 1 m, ghi số mét ở mép dưới (cột) và mép trái (hàng)."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        for x in range(math.ceil(self.bounds[0]), math.floor(self.bounds[1]) + 1):
            px = self.to_pixel(x, self.bounds[2])[0]
            cv2.line(canvas, (px, 0), (px, canvas.shape[0]), GRID_COLOR, 1)
            cv2.putText(canvas, f"{x} m", (px + 3, canvas.shape[0] - 8), font, 0.5, GRID_TEXT, 1, cv2.LINE_AA)
        for y in range(math.ceil(self.bounds[2]), math.floor(self.bounds[3]) + 1):
            py = self.to_pixel(self.bounds[0], y)[1]
            cv2.line(canvas, (0, py), (canvas.shape[1], py), GRID_COLOR, 1)
            cv2.putText(canvas, f"{y} m", (4, py - 4), font, 0.5, GRID_TEXT, 1, cv2.LINE_AA)

    def _remember(self, frame: int, points: Sequence[tuple[int, str, float, float]]) -> None:
        """Thêm điểm của frame này vào vệt và bỏ các điểm cũ hơn `trail_frames` frame."""
        for gid, camera, x_m, y_m in points:
            self.trails[(gid, camera)].append((frame, x_m, y_m))
        for trail in self.trails.values():
            while trail and frame - trail[0][0] > self.trail_frames:
                trail.popleft()

    def _draw_trails(self, canvas: np.ndarray) -> None:
        """Nối các điểm liên tiếp của cùng (ID, camera) bằng đoạn thẳng cùng màu ID."""
        for (gid, _camera), trail in self.trails.items():
            points = list(trail)
            for (f0, x0, y0), (f1, x1, y1) in zip(points, points[1:]):
                if f1 - f0 <= MAX_TRAIL_GAP:
                    cv2.line(canvas, self.to_pixel(x0, y0), self.to_pixel(x1, y1), color_for(gid), 2, cv2.LINE_AA)

    def _draw_legend(self, canvas: np.ndarray, frame: int) -> None:
        """Dòng đầu: tiêu đề + frame; dòng hai: dấu nào là camera nào."""
        draw_label(canvas, f"Ban do san (nhin tu tren) | frame {frame}", (0, 0), (0, 0, 0), 0.7)
        names = ", ".join(f"{m} = {c}" for m, c in zip(MARKER_NAMES, self.cameras))
        draw_label(canvas, names, (0, 34), (0, 0, 0), 0.55, 1)

    def render(self, frame: int, points: Sequence[tuple[int, str, float, float]]) -> np.ndarray:
        """Vẽ một frame. `points`: các (gid, tên camera, x mét, y mét) đang thấy ở frame này."""
        canvas = np.full((self.panel_size[1], self.panel_size[0], 3), BACKGROUND, dtype=np.uint8)
        self._draw_grid(canvas)
        self._remember(frame, points)
        self._draw_trails(canvas)
        for gid, camera, x_m, y_m in points:
            index = self.cameras.index(camera) if camera in self.cameras else 0
            center = self.to_pixel(x_m, y_m)
            draw_marker(canvas, center, MARKERS[index % len(MARKERS)], color_for(gid), 8)
            draw_label(canvas, label_for(gid), (center[0] + 10, center[1] - 12), color_for(gid), 0.5, 1)
        self._draw_legend(canvas, frame)
        return canvas
