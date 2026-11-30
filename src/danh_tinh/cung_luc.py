"""Hai track ở hai camera cùng thấy một người không: so vị trí chân trên sàn ở những frame cả hai cùng có mặt.

Cùng một người, cùng một lúc, thì chân của người đó nhìn từ camera A và từ camera B phải rơi vào CÙNG một chỗ trên
bản đồ sàn (src/san/ban_do.py). Với hai quỹ đạo chân (frame → vị trí, mét):
    d_f = ‖p_A(f) − p_B(f)‖ với mọi frame f cả hai cùng có,   d = trung vị các d_f.
Dùng trung vị thay vì trung bình để vài frame chân đo sai (bị che, dính bóng) không kéo lệch kết quả.
Đây là phần của thuật toán (ngưỡng trong config `identity`), tách riêng với phép kiểm tra QĐ-35 ở
src/cham_diem/khop_camera.py (ngưỡng cố định của thước đo), để thước đo không phụ thuộc vào code được chấm.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def covisibility(trajectory_a: Mapping[int, Sequence[float]],
                 trajectory_b: Mapping[int, Sequence[float]]) -> tuple[float | None, int]:
    """(trung vị khoảng cách chân, số frame chung); (None, 0) nếu không có frame chung."""
    common = sorted(set(trajectory_a) & set(trajectory_b))
    if not common:
        return None, 0
    distances = [float(np.hypot(trajectory_a[f][0] - trajectory_b[f][0], trajectory_a[f][1] - trajectory_b[f][1]))
                 for f in common]
    return float(np.median(distances)), len(common)


def same_person_now(median_distance_m: float | None, common_frames: int, cfg: Mapping) -> bool:
    """Đủ chắc là cùng một người: cùng thấy ít nhất `covis_min_frames` frame và d ≤ `covis_match_m`."""
    if median_distance_m is None or common_frames < int(cfg["covis_min_frames"]):
        return False
    return median_distance_m <= float(cfg["covis_match_m"])
