"""Màu áo, quần của một track, cộng dồn dần khi video chạy (dùng cho chế độ trực tuyến, QĐ-38).

Chế độ ngoại tuyến có cả video nên chọn được gallery (vài ảnh đẹp nhất, src/dac_trung/bo_anh_mau.py). Chế độ
trực tuyến không biết trước ảnh nào đẹp, nên cứ vài frame lại lấy mẫu một lần trên box "sạch" rồi cộng dồn:
    H = chuẩn_hóa(Σ H_k)
với H_k là histogram H-S của thân trên hoặc thân dưới ở lần lấy mẫu thứ k. Chuẩn hóa để tổng bằng 1 thì Σ H_k và
trung bình (1/n)·Σ H_k cho cùng một kết quả, giống src/dac_trung/mau_sac.mean_histograms. Mỗi lần lấy mẫu làm đúng
như khi mô tả track ngoại tuyến: nhân hệ số gray-world của camera, cắt crop chuẩn, tính histogram thân trên/dưới.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import cv2
import numpy as np

from src.dac_trung.diem_dac_trung import normalize_crop
from src.dac_trung.mau_sac import BODY_PARTS, apply_gains, body_histograms


def sample_colors(frame_bgr: np.ndarray, box: Sequence[int], gains: Sequence[float],
                  features_cfg: Mapping) -> dict[str, np.ndarray] | None:
    """Histogram màu thân trên/dưới của một box, làm giống hệt bước mô tả track (src/dac_trung/mo_ta_track.py).

    Chỉ cân màu phần ảnh quanh box (kết quả như cân cả ảnh rồi cắt, vì gray-world nhân từng pixel độc lập).
    """
    x, y, w, h = (int(v) for v in box)
    top, left = max(0, y), max(0, x)
    piece = frame_bgr[top:y + h, left:x + w]
    if piece.size == 0:
        return None
    balanced = apply_gains(piece, gains)
    local_box = (x - left, y - top, w, h)
    crop, mask = normalize_crop(balanced, local_box, features_cfg["crop_size"])
    return body_histograms(crop, mask, features_cfg)


class ColorAccumulator:
    """Cộng dồn histogram của nhiều lần lấy mẫu; `mean()` trả histogram đã chuẩn hóa hoặc None nếu chưa có mẫu."""

    def __init__(self) -> None:
        self._sums: dict[str, np.ndarray] | None = None
        self.count = 0

    def add(self, histograms: Mapping[str, np.ndarray] | None) -> None:
        """Thêm một lần lấy mẫu (bỏ qua nếu None)."""
        if histograms is None:
            return
        if self._sums is None:
            self._sums = {part: histograms[part].astype(np.float64).copy() for part in BODY_PARTS}
        else:
            for part in BODY_PARTS:
                self._sums[part] += histograms[part]
        self.count += 1

    def mean(self) -> dict[str, np.ndarray] | None:
        """Histogram trung bình (tổng bằng 1) của các lần lấy mẫu."""
        if self._sums is None:
            return None
        return {part: cv2.normalize(self._sums[part].astype(np.float32), None, alpha=1.0, norm_type=cv2.NORM_L1)
                for part in BODY_PARTS}

    def merge(self, other: "ColorAccumulator") -> None:
        """Gộp mẫu của một bộ cộng dồn khác (khi hai track được xác định là cùng một người)."""
        if other._sums is None:
            return
        if self._sums is None:
            self._sums = {part: other._sums[part].copy() for part in BODY_PARTS}
        else:
            for part in BODY_PARTS:
                self._sums[part] += other._sums[part]
        self.count += other.count
