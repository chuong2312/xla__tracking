"""Ràng buộc cứng: những cặp KHÔNG THỂ là cùng một người, dù chi phí ghép thấp đến đâu (QĐ-39, QĐ-40).

1. Cùng camera, cùng lúc: một camera không thể thấy một người ở hai chỗ trong cùng một frame. Hai track của
   cùng một camera có mặt chung quá `max_overlap_frames` frame thì là hai người khác nhau. Cho chồng vài frame vì
   khi một track vừa mất, nó còn trôi theo Kalman vài frame trong lúc track mới của chính người đó đã bắt đầu.
2. Hai camera cùng thấy, nhưng chân ở hai chỗ khác xa nhau: nếu hai track ở hai camera có ít nhất
   `covis_min_frames` frame chung mà trung vị khoảng cách chân trên sàn lớn hơn `covis_conflict_m` mét, thì
   không thể là một người (chỉ dùng cho biến thể có sàn).
3. Hai camera không chung khung nhìn (bố trí camera, QĐ-47) mà hai track có mặt chung thời gian: cấm.
4. Giới hạn số người (`max_people`, −1 = tắt): khi đã đủ số người thì không được tạo người mới.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping

from src.danh_tinh.bo_tri_camera import separated


def frames_overlap(frames_a: Collection[int], frames_b: Collection[int]) -> int:
    """Số frame mà cả hai cùng có mặt."""
    return len(set(frames_a) & set(frames_b))


def same_camera_conflict(camera_a: str, frames_a: Collection[int], camera_b: str, frames_b: Collection[int],
                         cfg: Mapping) -> bool:
    """Hai track cùng camera có mặt chung quá `max_overlap_frames` frame (ràng buộc 1)."""
    if camera_a != camera_b:
        return False
    return frames_overlap(frames_a, frames_b) > int(cfg["max_overlap_frames"])


def separated_cameras_conflict(camera_a: str, frames_a: Collection[int], camera_b: str, frames_b: Collection[int],
                               layout, cfg: Mapping) -> bool:
    """Hai track ở hai camera KHÔNG chung khung nhìn (bo_tri_camera.json) mà có mặt chung quá `max_overlap_frames`
    frame: một người không thể ở hai vùng rời nhau cùng lúc (ràng buộc 4, QĐ-47)."""
    if not separated(layout, camera_a, camera_b):
        return False
    return frames_overlap(frames_a, frames_b) > int(cfg["max_overlap_frames"])


def floor_conflict(median_distance_m: float | None, common_frames: int, cfg: Mapping) -> bool:
    """Hai camera cùng thấy đủ lâu mà chân ở hai chỗ khác xa nhau (ràng buộc 2)."""
    if median_distance_m is None or common_frames < int(cfg["covis_min_frames"]):
        return False
    return median_distance_m > float(cfg["covis_conflict_m"])


def cap_reached(people: int, max_people: int) -> bool:
    """Đã đủ số người tối đa chưa (ràng buộc 3); max_people ≤ 0 nghĩa là không giới hạn."""
    return int(max_people) > 0 and people >= int(max_people)
