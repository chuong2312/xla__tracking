"""Hai chỉ số THÊM cho ID chung, không cần đáp án (QĐ-47); không đổi cách tính của các chỉ số cũ.

1. `cung_luc_khong_chung_khung`: số cặp (frame, global_id) mà một ID chung có mặt CÙNG LÚC ở hai camera không chung
   khung nhìn (bo_tri_camera.json). Người thật không thể ở hai vùng rời nhau cùng lúc, nên phải bằng 0.
2. `dong_co_id_track_dai`: với mỗi camera, tỉ lệ dòng (track, frame) thuộc track dài ≥ `min_frames` frame mà có
   global_id ≥ 0 (cam_c của MEVA: các track dài phải có ID chung). Số dòng chia số dòng, không có ngưỡng nào chỉnh.
Nhận các dòng danh_tinh (dict chuỗi như csv.DictReader).
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping

from src.danh_tinh.bo_tri_camera import separated

MIN_LONG_TRACK_FRAMES = 25  # track dài: từ 25 frame (1 giây ở 25 fps), cùng ngưỡng min_person_frames của thước đo QĐ-47


def simultaneous_in_separated(rows: Iterable[Mapping[str, str]], layout: frozenset) -> int:
    """Số cặp (frame, global_id) có mặt cùng lúc ở hai camera nằm trong `layout` (không chung khung)."""
    cameras: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in rows:
        if int(row["global_id"]) >= 0:
            cameras[(row["frame"], row["global_id"])].add(row["cam"])
    count = 0
    for present in cameras.values():
        ordered = sorted(present)
        count += any(separated(layout, x, y) for i, x in enumerate(ordered) for y in ordered[i + 1:])
    return count


def long_track_coverage(rows: Iterable[Mapping[str, str]], min_frames: int = MIN_LONG_TRACK_FRAMES) -> dict[str, float]:
    """{camera: tỉ lệ dòng của track dài ≥ min_frames có global_id ≥ 0}; camera không có track dài thì bỏ qua."""
    total: dict[tuple[str, str], int] = defaultdict(int)
    assigned: dict[tuple[str, str], int] = defaultdict(int)
    for row in rows:
        key = (row["cam"], row["track_id"])
        total[key] += 1
        assigned[key] += int(row["global_id"]) >= 0
    rows_all: dict[str, int] = defaultdict(int)
    rows_ok: dict[str, int] = defaultdict(int)
    for (camera, _), count in total.items():
        if count >= min_frames:
            rows_all[camera] += count
            rows_ok[camera] += assigned[(camera, _)]
    return {camera: round(rows_ok[camera] / rows_all[camera], 3) for camera in sorted(rows_all)}
