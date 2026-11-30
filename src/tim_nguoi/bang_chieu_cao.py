"""Bảng chiều cao dự phòng: chiều cao người mong đợi theo vị trí chân, KHÔNG ép thành đường thẳng (QĐ-43).

Vấn đề: mô hình đường thẳng h(y) = a·y + b (src/tim_nguoi/chieu_cao.py) bị loại ở nhiều camera thật,
vì cảnh không hợp giả định "sàn phẳng, camera nhìn xuống" (camera nhìn cầu thang: người đứng ở nhiều
độ cao) hoặc vì dữ liệu bị nhiễu. Khi đó cửa chặn mảnh vụn sinh track mới (QĐ-27) mất hẳn, và mỗi mảnh
đầu/chân chập chờn lại sinh một ID mới.

Ý tưởng: vẫn dùng chính các điểm phân vị theo khoảng y_chân như mô hình đường thẳng, nhưng nối các
điểm kề nhau bằng đoạn thẳng thay cho một đường thẳng chung. Không cần cả cảnh thẳng hàng, chỉ cần
từng khoảng có chiều cao người rõ ràng.

Cách dựng (thống kê đếm, không phải học máy):
1. Chia box theo y_chân thành các khoảng `bin_px` (chung với mô hình đường thẳng: height_bins).
2. Mỗi khoảng có ≥ `min_count` box: h_i = P_q (phân vị q = `quantile`, mặc định 90) của chiều cao, và
   độ tản PHẦN TRÊN
       tản_i = (P_q − P75) / P_q
   Phần trên của khoảng là người nguyên vẹn; người thật cùng hàng chân chỉ cao thấp hơn nhau cỡ 10%,
   nên P75 và P90 gần nhau. Khoảng có tản_i > `fallback_max_spread` là MƠ HỒ (người nguyên vẹn mà cao
   thấp lẫn lộn, ví dụ cầu thang: cùng hàng y có người đứng bậc trên lẫn bậc dưới; hoặc box dính
   nhiều người) nên bị bỏ: ở đó bảng không nói gì.
   Vì sao không dùng (P75 − P25)/P50: nửa dưới của khoảng toàn mảnh vụn (đầu, chân), nên số đó lớn cả
   ở sàn phẳng. Đo trên EPFL (sàn phẳng, đường thẳng khớp 1–2%): (P75 − P25)/P50 lên tới 1,84, còn
   (P90 − P75)/P90 ≤ 0,15.
3. Chiều cao mong đợi tại y nằm giữa hai điểm được giữ KỀ NHAU (y_i ≤ y ≤ y_{i+1}, cách nhau một khoảng):
       h(y) = h_i + (h_{i+1} − h_i) · (y − y_i) / (y_{i+1} − y_i)
   Trong vòng nửa khoảng quanh một điểm ở rìa thì lấy luôn h của điểm đó. Ngoài các chỗ đó (ngoài
   vùng đo, khoảng thiếu box, khoảng mơ hồ) trả None: cửa sinh track để MỞ, không chặn nhầm người thật.

Bảng chỉ dùng cho cửa sinh track, với ngưỡng yếu hơn mô hình đường thẳng
(h ≥ `fallback_min_height_ratio` × h(y), mặc định 0,5 so với 0,7). Không dùng để gộp mảnh (gộp sai thì
hai người trước – sau thành một, QĐ-26) và không dùng cho điểm chân trên sàn.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from src.chung.hop import touches_border
from src.tim_nguoi.chieu_cao import height_bins

# Hai điểm được nối khi cách nhau không quá bấy nhiêu lần bề rộng khoảng (tức là hai khoảng liền nhau;
# 1,5 thay cho 1 để không vấp sai số làm tròn số thực).
ADJACENT_BINS = 1.5


def bin_spread(heights: np.ndarray, quantile: float) -> float:
    """Độ tản phần trên của một khoảng: (P_q − P75) / P_q; vô cùng nếu P_q bằng 0."""
    top, p75 = np.percentile(heights, [quantile, 75])
    return float((top - p75) / top) if top > 0 else float("inf")


@dataclass
class HeightTable:
    """Các điểm (y_chân giữa khoảng, chiều cao phân vị) của những khoảng được giữ, y tăng dần."""

    points: list[tuple[float, float]]
    bin_px: float
    min_ratio: float    # = fallback_min_height_ratio: box phải cao ít nhất min_ratio × h(y) mới được sinh track

    def expected(self, foot_y: float) -> float | None:
        """Chiều cao người mong đợi (pixel) tại hàng chân `foot_y`, hoặc None nếu bảng không biết."""
        half = self.bin_px / 2.0
        for (y1, h1), (y2, h2) in zip(self.points, self.points[1:]):
            if y1 <= foot_y <= y2 and y2 - y1 <= ADJACENT_BINS * self.bin_px:
                return h1 + (h2 - h1) * (foot_y - y1) / (y2 - y1)
        for y, h in self.points:
            if abs(foot_y - y) <= half:
                return h
        return None


def fit_height_table(boxes: Sequence[Sequence[int]], cfg: Mapping) -> HeightTable | None:
    """Dựng bảng từ box (không gộp mảnh) của lượt ước lượng chiều cao; None nếu không giữ được khoảng nào.

    `cfg` là section detection.height_model: bin_px, min_count, quantile, fallback_max_spread,
    fallback_min_height_ratio.
    """
    limit = float(cfg["fallback_max_spread"])
    quantile = float(cfg["quantile"])
    points = [(y, float(np.percentile(heights, quantile))) for y, heights in height_bins(boxes, cfg)
              if bin_spread(heights, quantile) <= limit]
    if not points:
        return None
    return HeightTable(points, float(cfg["bin_px"]), float(cfg["fallback_min_height_ratio"]))


def fallback_tall_enough(box: Sequence[float], table: HeightTable, image_shape: tuple[int, int], border_px: float) -> bool:
    """Box có đủ cao để sinh track theo bảng dự phòng không.

    Đúng khi box chạm mép ảnh (cách mép ≤ border_px: người đang bước vào, bị cắt), hoặc bảng không biết
    chiều cao ở hàng chân đó (cửa mở), hoặc  h ≥ min_ratio · h_bảng(y + h).
    `image_shape` là numpy shape (cao, rộng).
    """
    x, y, w, h = box
    height, width = image_shape[:2]
    if touches_border(box, (width, height), border_px):
        return True
    expected = table.expected(y + h)
    return expected is None or h >= table.min_ratio * expected
