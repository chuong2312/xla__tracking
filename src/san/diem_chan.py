"""Chọn điểm chân đáng tin của một track để chiếu xuống sàn.

Điểm chân là giữa cạnh dưới của hộp. Nó chỉ đúng là chỗ chân chạm sàn khi hộp bao trọn người. Bỏ
điểm chân khi:
- track đang dính người khác (merged) hoặc chưa xác nhận: cạnh dưới có thể là chân người khác;
- hộp chạm mép dưới, trái hoặc phải ảnh: người bị cắt nên cạnh dưới không phải chân (mép trên
  không ảnh hưởng vì chân nằm dưới);
- chiều cao hộp lệch nhiều so với chiều cao người mong đợi tại hàng chân đó (mô hình chiều cao):
      min_height_ratio ≤ h / expected(y + h) ≤ max_height_ratio
  quá thấp là mảnh vụn hoặc người bị che, quá cao là hộp dính nhiều người hoặc bóng.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from src.chung.hop import foot_point
from src.chung.trang_thai import RELIABLE_FOOT_STATES


def _cut_at_edge(box: Sequence[float], image_size: Sequence[int], border_px: float) -> bool:
    """Hộp chạm (hoặc cách mép trong `border_px` pixel) mép dưới, trái hay phải; `image_size` = (rộng, cao)."""
    x, y, w, h = box
    width, height = image_size
    return x <= border_px or x + w >= width - border_px or y + h >= height - border_px


def _height_ok(box: Sequence[float], heights, cfg: Mapping) -> bool:
    """Chiều cao hộp hợp với chiều cao người mong đợi tại hàng chân; chân ở chỗ mô hình cho chiều cao ≤ 0
    (quá xa, ngoài vùng mô hình được ước lượng) thì không tin."""
    _, y, _, h = box
    expected = heights.expected(y + h)
    if expected <= 0:
        return False
    ratio = h / expected
    return cfg["min_height_ratio"] <= ratio <= cfg["max_height_ratio"]


def reliable_foot(box, state: str, image_size: tuple[int, int], heights, cfg: Mapping) -> tuple[float, float] | None:
    """Điểm chân (x, y) của hộp nếu đáng tin, ngược lại None. `heights` có thể là None (bỏ qua luật chiều cao)."""
    if state not in RELIABLE_FOOT_STATES:
        return None
    if _cut_at_edge(box, image_size, cfg["foot_border_px"]):
        return None
    if heights is not None and not _height_ok(box, heights, cfg):
        return None
    return foot_point(box)
