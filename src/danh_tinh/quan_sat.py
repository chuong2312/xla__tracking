"""Lần thấy (sighting): một track của một camera ở một frame, kèm vị trí chân trên sàn nếu tin được.

Đây là đầu vào chung của hai chế độ gán ID chung (QĐ-38). Bộ bám người cho mỗi frame một danh sách
(track_id, trạng thái, box) cho từng camera. Bước này thêm vị trí chân trên sàn (mét) bằng bản đồ sàn
(src/san/ban_do.py), nhưng chỉ khi điểm chân đáng tin (src/san/diem_chan.py): track đã xác nhận, không dính
người khác, không bị cắt ở mép ảnh, cao đúng cỡ người. Không có bản đồ sàn thì `floor` luôn là None và chỉ
biến thể "chỉ ngoại hình" dùng được.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from src.chung.trang_thai import ACTIVE_STATES
from src.san.ban_do import FloorMap
from src.san.diem_chan import reliable_foot


@dataclass(frozen=True)
class Sighting:
    """Một track ở một frame: box ở tọa độ video gốc, vị trí chân trên sàn (mét) hoặc None."""

    camera: str
    track_id: int
    frame: int
    state: str
    box: tuple[int, int, int, int]
    floor: tuple[float, float] | None


def floor_position(camera: str, box: Sequence[int], state: str, floor_map: FloorMap | None,
                   image_size: tuple[int, int], heights, floor_cfg: Mapping) -> tuple[float, float] | None:
    """Vị trí chân trên sàn (mét) của một box, hoặc None nếu không có bản đồ sàn hay chân không đáng tin."""
    if floor_map is None:
        return None
    foot = reliable_foot(box, state, image_size, heights, floor_cfg)
    if foot is None:
        return None
    x, y = floor_map.to_metres(camera, [foot])[0]
    return (float(x), float(y))


def identity_row(sighting: Sighting, global_id: int | None) -> tuple:
    """Một dòng của danh_tinh_<biến thể>.csv (cột src/chung/tep_csv.IDENTITY_HEADER).

    global_id None hoặc âm được ghi là −1 (chưa có ID chung); vị trí sàn làm tròn 3 chữ số (mm), để trống khi None.
    """
    gid = -1 if global_id is None or global_id < 0 else int(global_id)
    if sighting.floor is None:
        floor_x, floor_y = "", ""
    else:
        floor_x, floor_y = f"{sighting.floor[0]:.3f}", f"{sighting.floor[1]:.3f}"
    return (sighting.frame, sighting.camera, sighting.track_id, gid, sighting.state, floor_x, floor_y)


def sightings(camera: str, frame: int, tracks: Iterable[tuple[int, str, Sequence[int]]],
              floor_map: FloorMap | None, image_size: tuple[int, int], heights,
              floor_cfg: Mapping) -> list[Sighting]:
    """Lần thấy của mọi track đang sống (confirmed, merged, static) của một camera ở một frame.

    `tracks`: các bộ (track_id, state, box). Track tentative (chưa chắc là người) và lost bị bỏ qua.
    """
    result = []
    for track_id, state, box in tracks:
        if state not in ACTIVE_STATES:
            continue
        box = tuple(int(v) for v in box)
        point = floor_position(camera, box, state, floor_map, image_size, heights, floor_cfg)
        result.append(Sighting(camera, int(track_id), int(frame), state, box, point))
    return result
