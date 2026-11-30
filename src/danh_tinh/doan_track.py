"""Đoạn track (tracklet): mọi thứ biết được về MỘT track của MỘT camera sau khi đã chạy hết video.

Bộ bám người cho mỗi frame một dòng (frame, track_id, state, x, y, w, h, n_points). Hai bước sau cần nhìn cả
đoạn track một lúc, nên file này gom các dòng của cùng một track lại:
- `Segment`: các box theo frame. Dùng cho bước nối tracklet bằng pixel kiểu cũ (src/danh_tinh/noi_tracklet.py,
  QĐ-23), giữ nguyên để tracks_linked.csv không đổi.
- `Tracklet`: thêm những gì bước gán ID chung ngoại tuyến cần (src/danh_tinh/gop_kruskal.py):
  - các frame track đang sống (confirmed, merged, static);
  - quỹ đạo chân trên sàn (mét), CHỈ ở những frame chân đáng tin (src/san/diem_chan.py);
  - màu áo/quần gộp từ gallery và keypoint của gallery (src/dac_trung/mo_ta_track.py);
  - các lần thấy (Sighting) theo frame, để ghi lại bảng danh tính.
Chỉ gom và sắp lại dữ liệu, không có ngưỡng nào phải chỉnh ở đây.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from src.chung.trang_thai import ACTIVE_STATES
from src.dac_trung.bo_anh_mau import Observation
from src.danh_tinh.quan_sat import Sighting, floor_position
from src.san.ban_do import FloorMap


@dataclass
class Segment:
    """Một đoạn track: các box theo frame (chỉ lúc track đang hoạt động)."""

    track_id: int
    boxes: dict[int, tuple[int, int, int, int]]

    @property
    def first(self) -> int:
        return min(self.boxes)

    @property
    def last(self) -> int:
        return max(self.boxes)


def segments_from_rows(rows: Sequence[tuple]) -> dict[int, Segment]:
    """Gom các dòng (frame, track_id, state, x, y, w, h, n_points) thành các đoạn."""
    boxes: dict[int, dict[int, tuple]] = defaultdict(dict)
    for frame, track_id, state, x, y, w, h, *_ in rows:
        if state in ACTIVE_STATES:
            boxes[track_id][frame] = (x, y, w, h)
    return {tid: Segment(tid, b) for tid, b in boxes.items()}


def relabel(rows: Sequence[tuple], mapping: Mapping[int, int]) -> list[tuple]:
    """Đổi track_id trong các dòng theo `mapping` (ID không có trong mapping giữ nguyên)."""
    return [(row[0], mapping.get(row[1], row[1]), *row[2:]) for row in rows]


def observations_from_rows(rows: Sequence[tuple], min_frames: int) -> dict[int, list[Observation]]:
    """Lần xuất hiện của từng track đang sống (để chọn gallery); lúc merged thì không sạch. Bỏ track quá ngắn."""
    observations: dict[int, list[Observation]] = defaultdict(list)
    for frame, track_id, state, x, y, w, h, *_ in rows:
        if state in ACTIVE_STATES:
            observations[track_id].append(Observation(frame, (x, y, w, h), state != "merged"))
    return {tid: obs for tid, obs in observations.items() if len(obs) >= min_frames}


@dataclass
class Tracklet:
    """Một track của một camera, nhìn cả đoạn.

    `floor`: frame → (x, y) mét, chỉ ở frame có chân đáng tin. `colors`: histogram màu gộp của gallery (None nếu
    track không có crop sạch nào). `keypoints`: keypoint các crop gallery, hoặc None nếu không dùng (track quá ngắn).
    `floor_loose`: như `floor` nhưng chân lấy lỏng hơn (không áp mô hình chiều cao), chỉ để phát hiện cặp CHẮC CHẮN khác
    người (cạnh cấm); None = dùng `floor`.
    `first`, `last`: frame đầu, cuối track sống; `floor_first`, `floor_last`: frame đầu, cuối có chân đáng tin
    (None nếu không có). Tính sẵn một lần vì bước gộp hỏi chúng cho mọi cặp tracklet.
    """

    camera: str
    track_id: int
    frames: frozenset[int]
    floor: dict[int, tuple[float, float]]
    colors: dict | None = None
    keypoints: list | None = None
    sightings: tuple[Sighting, ...] = ()
    floor_loose: dict | None = None
    first: int = field(init=False)
    last: int = field(init=False)
    floor_first: int | None = field(init=False)
    floor_last: int | None = field(init=False)

    def __post_init__(self) -> None:
        self.first = min(self.frames)
        self.last = max(self.frames)
        self.floor_first = min(self.floor) if self.floor else None
        self.floor_last = max(self.floor) if self.floor else None

    @property
    def key(self) -> tuple[str, int]:
        """Khóa duy nhất trong cả cảnh: (camera, track_id)."""
        return (self.camera, self.track_id)


def _sightings_by_track(camera: str, rows: Sequence[tuple], floor_map: FloorMap | None, image_size: tuple[int, int],
                        heights, floor_cfg: Mapping) -> dict[int, list[Sighting]]:
    """Lần thấy (kèm chân trên sàn nếu đáng tin) của mọi dòng track đang sống, gom theo track_id."""
    result: dict[int, list[Sighting]] = defaultdict(list)
    for frame, track_id, state, x, y, w, h, *_ in rows:
        if state not in ACTIVE_STATES:
            continue
        box = (int(x), int(y), int(w), int(h))
        point = floor_position(camera, box, state, floor_map, image_size, heights, floor_cfg)
        result[int(track_id)].append(Sighting(camera, int(track_id), int(frame), state, box, point))
    return result


def _loose_floor(camera: str, rows: Sequence[tuple], floor_map: FloorMap | None, image_size: tuple[int, int],
                 floor_cfg: Mapping) -> dict[int, dict[int, tuple[float, float]]]:
    """Chân lấy lỏng (không áp mô hình chiều cao) của mọi track: {track_id: {frame: (x, y) mét}}.

    Chỉ dùng để phát hiện cặp track CHẮC CHẮN khác người (chân xa nhau): mô hình chiều cao loại nhiều frame bị che một
    phần, mà vẫn đủ để biết hai track cùng frame đứng cách nhau hàng mét. Không dùng để tạo cạnh ghép (QĐ-47)."""
    result: dict[int, dict[int, tuple[float, float]]] = defaultdict(dict)
    for frame, track_id, state, x, y, w, h, *_ in rows:
        if state not in ACTIVE_STATES:
            continue
        point = floor_position(camera, (int(x), int(y), int(w), int(h)), state, floor_map, image_size, None, floor_cfg)
        if point is not None:
            result[int(track_id)][int(frame)] = point
    return result


def tracklets_from_rows(camera: str, rows: Sequence[tuple], floor_map: FloorMap | None, image_size: tuple[int, int],
                        heights, floor_cfg: Mapping, described: Mapping, keypoint_min_frames: int = 1) -> list[Tracklet]:
    """Các tracklet của một camera từ các dòng tracks.csv GỐC (chưa nối), xếp theo track_id.

    `described`: track_id → TrackAppearance (src/dac_trung/mo_ta_track.py) để lấy màu và keypoint. Chỉ track có ít
    nhất `keypoint_min_frames` frame sống mới giữ keypoint: track ngắn có ít crop đẹp, keypoint của nó không đáng tin
    mà so khớp lại tốn thời gian.
    """
    loose = _loose_floor(camera, rows, floor_map, image_size, floor_cfg) if heights is not None else {}
    result = []
    for track_id, seen in sorted(_sightings_by_track(camera, rows, floor_map, image_size, heights, floor_cfg).items()):
        appearance = described.get(track_id)
        frames = frozenset(s.frame for s in seen)
        floor = {s.frame: s.floor for s in seen if s.floor is not None}
        colors = appearance.colors if appearance is not None else None
        keypoints = None
        if appearance is not None and appearance.keypoints and len(frames) >= keypoint_min_frames:
            keypoints = appearance.keypoints
        result.append(Tracklet(camera, track_id, frames, floor, colors, keypoints, tuple(seen), loose.get(track_id)))
    return result
