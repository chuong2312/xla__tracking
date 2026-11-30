"""Người (Person) và trí nhớ về một track (TrackMemory) của chế độ gán ID chung TRỰC TUYẾN (QĐ-38, QĐ-40).

Bộ quản lý (src/danh_tinh/quan_ly.py) nhận các frame lần lượt và chỉ nhớ hai loại thứ:

1. Person: một người thật, mang một ID chung (gid).
   - Vị trí chân trên sàn (mét), lọc bằng Kalman vận tốc hằng (src/chung/loc_kalman.py, hàm from_noise).
     Trạng thái [x, y, vx, vy] tính bằng m và m/frame. Mỗi frame:
         dự đoán:    x ← x + vx,   y ← y + vy
         hiệu chỉnh: z = trung bình các điểm chân tin được của mọi track đang gắn với người đó trong frame này
     Nhiễu do nhóm đặt: kalman_acceleration_std_m, kalman_measurement_noise_m, kalman_initial_velocity_std_m.
   - Màu áo/quần cộng dồn (src/dac_trung/mau_sac_tich_luy.ColorAccumulator).
   - `bound`: camera → track đang gắn. Mỗi camera tối đa một track, vì một camera không thể thấy một người ở
     hai chỗ trong cùng một ảnh.
   Khi không còn camera nào theo dõi người đó, bộ lọc Kalman bị bỏ, không đoán tiếp theo vận tốc cũ nữa. Người đi bộ
   hay dừng lại hoặc quay đầu, nên đoán thẳng vài giây là sai. Lúc đó chỉ biết người ấy ở trong vòng tròn với tới
   R(gap) quanh chỗ đo được cuối cùng (src/danh_tinh/chi_phi.py). Có track gắn lại thì Kalman bắt đầu lại từ điểm
   đo mới.
2. TrackMemory: những gì đã thấy về một track của một camera: frame đầu tiên, số frame đã thấy, các điểm chân tin
   được gần nhất, màu cộng dồn, gid đang gắn (None nghĩa là đang chờ) và những người nó tạm bị cấm gắn vào (luật tách).

So một track đang chờ với một người:
    d   = ‖trung_vị(các điểm chân gần nhất của track) − vị trí người‖          (mét)
    gap = |frame đo chân cuối của track − frame đo chân cuối của người|       (frame)
    chi phí = pair_cost(biến thể, d, gap, màu track, màu người)              (src/danh_tinh/chi_phi.py; None = cấm)
Trong đó R(gap) = min(base_radius_m + max_speed_mps · gap / fps, max_radius_m) là bán kính với tới (mét): sau gap frame,
người đi bộ không thể ra xa hơn R. Với s là độ giống màu (0–1):
    biến thể sàn (ngoai_hinh_san):   chi phí = (w_f · d / R(gap) + w_c · (1 − s)) / (w_f + w_c),   cấm nếu d > R(gap)
    biến thể ngoại hình (ngoai_hinh): chi phí = 1 − s
Cả hai biến thể cấm ghép khi hai bên đều có màu mà s < min_color_similarity. Bên nào chưa có màu thì bỏ manh mối màu.
Lấy trung vị của nhiều điểm để một frame đo chân sai (dính bóng, lẫn chân người khác) không kéo lệch kết quả.
Khi đã đủ max_people người mà vẫn phải ghép, dùng chi phí "nới lỏng": cùng công thức nhưng bỏ hai cổng cấm (d > R và
màu quá khác), để vẫn chọn được người hợp nhất.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence

import numpy as np

from src.chung.loc_kalman import ConstantVelocityKalman
from src.dac_trung.mau_sac_tich_luy import ColorAccumulator
from src.danh_tinh.chi_phi import FLOOR_VARIANT, pair_cost, relaxed_pair_cost

Point = tuple[float, float]


class Person:
    """Một người mang ID chung `gid`: vị trí trên sàn, màu cộng dồn và các track đang gắn."""

    def __init__(self, gid: int, frame: int, online_cfg: Mapping):
        self.gid = gid
        self.kalman: ConstantVelocityKalman | None = None
        self.last_floor: Point | None = None
        self.last_floor_frame: int | None = None
        self.last_seen_frame = frame
        self.colors = ColorAccumulator()
        self.bound: dict[str, int] = {}
        self._noise = (float(online_cfg["kalman_acceleration_std_m"]), float(online_cfg["kalman_measurement_noise_m"]),
                       float(online_cfg["kalman_initial_velocity_std_m"]))

    def position(self) -> Point | None:
        """Vị trí trên sàn đang ước lượng: theo Kalman khi còn camera theo dõi, không thì chỗ đo được cuối cùng."""
        if self.kalman is not None:
            return self.kalman.position
        return self.last_floor

    def predict(self) -> None:
        """Bước dự đoán Kalman cho frame mới (không làm gì khi chưa có hoặc đã bỏ Kalman)."""
        if self.kalman is not None:
            self.kalman.predict()

    def update(self, points: Sequence[Point], frame: int) -> None:
        """Hiệu chỉnh bằng trung bình các điểm chân (mét) đo ở `frame`; chưa có Kalman thì tạo mới tại điểm đó."""
        x, y = np.mean(np.asarray(points, dtype=np.float64), axis=0)
        if self.kalman is None:
            self.kalman = ConstantVelocityKalman.from_noise(float(x), float(y), *self._noise)
        else:
            self.kalman.correct(float(x), float(y))
        self.last_floor = self.kalman.position
        self.last_floor_frame = frame

    def bind(self, camera: str, track_id: int) -> None:
        """Gắn track `track_id` của `camera` vào người này."""
        self.bound[camera] = track_id

    def release(self, camera: str) -> None:
        """Nhả track của `camera`; không còn camera nào theo dõi thì bỏ Kalman, giữ chỗ đo được cuối cùng."""
        self.bound.pop(camera, None)
        if not self.bound:
            self.kalman = None


class TrackMemory:
    """Những gì đã thấy về track (camera, track_id) từ lúc nó xuất hiện; `window` = số điểm chân gần nhất được giữ."""

    def __init__(self, camera: str, track_id: int, frame: int, window: int):
        self.camera = camera
        self.track_id = track_id
        self.first_seen = frame
        self.age = 0
        self.floor_count = 0
        self.recent: deque[Point] = deque(maxlen=max(1, int(window)))
        self.last_floor_frame: int | None = None
        self.floor_now: Point | None = None
        self.colors_now: Mapping | None = None
        self.colors = ColorAccumulator()
        self.gid: int | None = None
        self.bound_since: int | None = None
        self._blocked_until: dict[int, int] = {}

    def see(self, floor: Point | None, colors: Mapping | None, frame: int) -> None:
        """Ghi một frame thấy track: điểm chân tin được (hoặc None) và màu vừa lấy mẫu (hoặc None)."""
        self.age += 1
        self.floor_now = floor
        self.colors_now = colors
        self.colors.add(colors)
        if floor is not None:
            self.recent.append(floor)
            self.floor_count += 1
            self.last_floor_frame = frame

    def recent_floor(self) -> Point | None:
        """Trung vị (từng trục) của các điểm chân gần nhất; None nếu chưa có điểm nào."""
        if not self.recent:
            return None
        x, y = np.median(np.asarray(self.recent, dtype=np.float64), axis=0)
        return (float(x), float(y))

    def block(self, gid: int, until_frame: int) -> None:
        """Cấm gắn track này vào người `gid` cho tới (không kể) frame `until_frame`."""
        self._blocked_until[gid] = until_frame

    def blocked(self, gid: int, frame: int) -> bool:
        """Track có đang bị cấm gắn vào người `gid` ở `frame` không."""
        return frame < self._blocked_until.get(gid, frame)


def track_person_cost(variant: str, memory: TrackMemory, person: Person, fps: float, identity_cfg: Mapping,
                      relaxed: bool = False, observed: bool = False) -> float | None:
    """Chi phí ghép track đang chờ với một người (xem đầu file); None = cấm hoặc không có manh mối nào để so.

    `observed`: người đang được camera khác theo dõi ngay lúc này. Hai camera đo chân cùng một người lệch nhau tới
    covis_match_m (≈ sai số hiệu chỉnh hai camera), lớn hơn base_radius_m (sai số đo của MỘT camera), nên với người
    đang được theo dõi bán kính tối thiểu là covis_match_m (QĐ-47).
    """
    if observed:
        identity_cfg = {**identity_cfg, "base_radius_m": max(float(identity_cfg["base_radius_m"]),
                                                              float(identity_cfg["covis_match_m"]))}
    distance, gap = _floor_distance(variant, memory, person)
    colors_track, colors_person = memory.colors.mean(), person.colors.mean()
    if relaxed:
        return relaxed_pair_cost(variant, distance, gap, fps, colors_track, colors_person, identity_cfg)
    return pair_cost(variant, distance, gap, fps, colors_track, colors_person, identity_cfg)


def _floor_distance(variant: str, memory: TrackMemory, person: Person) -> tuple[float | None, int]:
    """(d mét, gap frame) giữa track và người; (None, 0) khi biến thể không dùng sàn hoặc một bên chưa có vị trí."""
    point, position = memory.recent_floor(), person.position()
    if variant != FLOOR_VARIANT or point is None or position is None:
        return None, 0
    distance = float(np.hypot(point[0] - position[0], point[1] - position[1]))
    return distance, abs(memory.last_floor_frame - person.last_floor_frame)
