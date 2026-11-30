"""Bộ quản lý ID chung TRỰC TUYẾN (QĐ-38, QĐ-40): gán ID chung cho mọi track của mọi camera, từng frame một.

Bài toán: mỗi người thật giữ MỘT ID chung (gid) ở mọi camera và suốt video: khi bị che, khi đi ra rồi vào lại, khi đi
từ camera này sang camera kia. Các frame đến lần lượt (các camera chạy song song), và ở frame t chỉ được dùng dữ liệu
của các frame ≤ t. Manh mối chính là vị trí chân trên sàn, manh mối phụ là màu áo/quần (src/danh_tinh/chi_phi.py).
Biến thể "ngoai_hinh" (chỉ màu, để báo cáo riêng) bỏ hẳn vị trí sàn, kể cả luật tách.

Mỗi frame t, đúng 7 bước:
1. Nhả: track không còn trong danh sách track đang sống của camera (đã lost) thì nhả người nó đang gắn.
2. Dự đoán: Kalman của mỗi người còn được camera nào đó theo dõi dự đoán vị trí sàn ở frame t (src/danh_tinh/nguoi.py).
3. Gắn chặt: track đã gắn ID thì giữ ID đó, không xét lại. Trung bình các điểm chân tin được của những track đang gắn
   với cùng một người hiệu chỉnh Kalman của người đó; màu vừa lấy mẫu được cộng vào màu của người.
4. Luật tách (chỉ biến thể sàn, đếm ở src/danh_tinh/luat_tach.py): hai camera cùng gắn với một người mà chân lệch
   nhau hơn split_distance_m liên tục split_frames frame thì là gắn nhầm. Frame mà một bên không có chân tin được thì
   không tính, cũng không xóa đếm. Track được gắn SAU CÙNG bị nhả và bị cấm gắn lại vào người này trong split_frames
   frame.
5. Ghép: track đang chờ đã đủ bằng chứng được ghép với những người CHƯA có track ở camera đó, bằng Hungarian
   (biến thể sàn: trước hết với người đang được camera khác theo dõi ngay lúc này, rồi mới tới người không ai theo dõi: identity_online.covis_first)
   (src/chung/ghep_cap.assign) trên chi phí ở src/danh_tinh/nguoi.py. Chỉ nhận cặp có chi phí ≤ identity.max_cost.
   Đủ bằng chứng nghĩa là: biến thể sàn cần ≥ bind_after_frames điểm chân tin được; biến thể ngoại hình cần đã thấy
   ≥ bind_after_frames frame và đã có màu.
6. Người mới: track đủ bằng chứng đã chờ max_wait_frames frame kể từ lúc xuất hiện mà vẫn chưa ghép được thì thành
   người mới. Nếu đã có max_people người thì ép vào người có chi phí nới lỏng nhỏ nhất, chỉ cần người đó chưa có
   track ở camera này và không bị cấm. Không có ai như vậy thì track giữ −1 và chờ tiếp.
7. Ghi: mỗi track đang sống một dòng (frame, cam, track_id, global_id, state, floor_x_m, floor_y_m); −1 = đang chờ.
Bước 5 và 6 chạy xong cho camera này rồi mới tới camera sau (theo tên). Nhờ vậy, người vừa được tạo từ camera trước ở
frame t thì camera sau ghép vào được ngay trong frame t, không sinh hai người cho một người đang ở vùng hai camera
cùng thấy.

Tham số: section identity (max_speed_mps, base_radius_m, max_radius_m, weight_floor, weight_color,
min_color_similarity, max_cost), identity_online (bind_after_frames, max_wait_frames, split_distance_m, split_frames,
kalman_*), system.max_people (−1 = không giới hạn). Màu được lấy mẫu ở src/he_thong/truc_tuyen.py (color_every_frames).

Vì sao các điều sau luôn đúng:
- Trong một frame, hai track của một camera không bao giờ cùng gid, vì chỉ ghép với người chưa có track ở camera đó.
- Số người ≤ số track: người mới chỉ sinh từ một track chưa gắn, và track đó gắn ngay vào người mới.
- Số người ≤ max_people khi bật, vì tới giới hạn thì không tạo người mới.
- Không nhìn trước: step() chỉ nhận dữ liệu của frame t, và mọi thứ được nhớ đều thuộc các frame ≤ t.
- Chạy lại ra đúng kết quả cũ: camera, track, người đều được duyệt theo thứ tự đã sắp xếp; Hungarian và Kalman không
  có phần ngẫu nhiên.

Trường hợp hỏng: docs/18_truc_tuyen.md, mục "Khi nào hỏng".

Không phải học máy: mọi ngưỡng và trọng số do nhóm tự đặt trong config. Chỉ dùng Kalman (ước lượng), Hungarian (tối ưu
tổ hợp) và các luật cố định; không có bước nào học tham số từ dữ liệu, không gom cụm.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from src.chung.ghep_cap import assign
from src.danh_tinh.chi_phi import FLOOR_VARIANT, VARIANTS, max_cost_for
from src.danh_tinh.bo_tri_camera import separated_from_any
from src.danh_tinh.luat_tach import SplitRule
from src.danh_tinh.nguoi import Person, TrackMemory, track_person_cost
from src.danh_tinh.quan_sat import Sighting, identity_row
from src.danh_tinh.rang_buoc import cap_reached

TrackKey = tuple[str, int]


class IdentityManager:
    """Gán ID chung trực tuyến cho một biến thể (ngoai_hinh hoặc ngoai_hinh_san); gọi `step` mỗi frame."""

    def __init__(self, variant: str, fps: float, identity_cfg: Mapping, online_cfg: Mapping, max_people: int,
                 layout: frozenset = frozenset()):
        if variant not in VARIANTS:
            raise ValueError(f"Biến thể phải là một trong {VARIANTS}")
        self.variant = variant
        self.fps = float(fps)
        self.identity_cfg = identity_cfg
        self.online_cfg = online_cfg
        self.max_people = int(max_people)
        self.layout = layout
        self.people: dict[int, Person] = {}
        self.tracks: dict[TrackKey, TrackMemory] = {}
        self._split_rule = SplitRule(online_cfg)
        self.stats = {"so_nguoi": 0, "so_lan_tach": 0, "ep_vi_gioi_han": 0}

    def step(self, frame: int, sightings: Mapping[str, Sequence[Sighting]],
             colors: Mapping[TrackKey, Mapping | None]) -> list[tuple]:
        """Xử lý frame `frame`; trả các dòng danh tính theo thứ tự lần thấy, camera xếp theo tên."""
        cameras = sorted(sightings)
        self._release_ended(sightings)              # 1. nhả track đã kết thúc,
        self._remember(frame, sightings, colors)    #    ghi nhớ lần thấy mới
        self._predict_people()                      # 2. dự đoán vị trí mỗi người
        self._update_bound(frame)                   # 3. track đã gắn cập nhật người của nó
        if self.variant == FLOOR_VARIANT:
            self._split_disagreements(frame)        # 4. luật tách
        for camera in cameras:
            self._bind_ready(camera, frame)         # 5. ghép track đủ bằng chứng (Hungarian)
            self._start_waited(camera, frame)       # 6. chờ quá lâu thì thành người mới (hoặc bị ép)
        return self._rows(cameras, sightings)       # 7. ghi dòng

    def _release_ended(self, sightings: Mapping[str, Sequence[Sighting]]) -> None:
        """Bước 1: quên track không còn sống và nhả người nó đang gắn."""
        alive = {(camera, s.track_id) for camera in sightings for s in sightings[camera]}
        for key in sorted(self.tracks):
            if key in alive:
                continue
            memory = self.tracks.pop(key)
            if memory.gid is not None:
                self.people[memory.gid].release(memory.camera)

    def _remember(self, frame: int, sightings: Mapping[str, Sequence[Sighting]],
                  colors: Mapping[TrackKey, Mapping | None]) -> None:
        """Ghi lần thấy của frame này vào trí nhớ của từng track (biến thể ngoại hình bỏ qua vị trí sàn)."""
        window = int(self.online_cfg["bind_after_frames"])
        for camera in sorted(sightings):
            for sighting in sightings[camera]:
                key = (camera, sighting.track_id)
                if key not in self.tracks:
                    self.tracks[key] = TrackMemory(camera, sighting.track_id, frame, window)
                floor = sighting.floor if self.variant == FLOOR_VARIANT else None
                self.tracks[key].see(floor, colors.get(key), frame)

    def _predict_people(self) -> None:
        """Bước 2."""
        for gid in sorted(self.people):
            self.people[gid].predict()

    def _update_bound(self, frame: int) -> None:
        """Bước 3: điểm chân và màu của các track đang gắn cập nhật người của chúng."""
        for gid in sorted(self.people):
            person = self.people[gid]
            memories = [self.tracks[key] for key in sorted(person.bound.items())]
            if not memories:
                continue
            person.last_seen_frame = frame
            points = [memory.floor_now for memory in memories if memory.floor_now is not None]
            if points:
                person.update(points, frame)
            for memory in memories:
                person.colors.add(memory.colors_now)

    def _split_disagreements(self, frame: int) -> None:
        """Bước 4: luật tách (src/danh_tinh/luat_tach.py); cặp đã lệch đủ lâu thì tách."""
        bound = {gid: person.bound for gid, person in self.people.items()}
        self._split_rule.check(bound, lambda key: self.tracks[key].gid, lambda key: self.tracks[key].floor_now,
                               lambda gid, pair: self._split(gid, pair, frame))

    def _split(self, gid: int, pair: Sequence[TrackKey], frame: int) -> None:
        """Nhả track được gắn sau cùng của cặp và cấm nó gắn lại vào người này trong split_frames frame."""
        latest = max((self.tracks[key] for key in pair), key=lambda m: (m.bound_since, m.camera, m.track_id))
        self.people[gid].release(latest.camera)
        latest.gid = None
        latest.bound_since = None
        latest.block(gid, frame + int(self.online_cfg["split_frames"]))
        self.stats["so_lan_tach"] += 1

    def _bind_ready(self, camera: str, frame: int) -> None:
        """Bước 5: Hungarian giữa track đủ bằng chứng của `camera` và người chưa có track ở camera đó."""
        people = self._free_people(camera)
        if bool(self.online_cfg["covis_first"]) and self.variant == FLOOR_VARIANT:
            observed = [person for person in people if person.bound]
            groups = [observed, [person for person in people if not person.bound]]
        else:
            groups = [people]
        for group in groups:
            waiting = self._waiting(camera)
            if waiting and group:
                self._assign_group(waiting, group, frame)

    def _assign_group(self, waiting: Sequence[TrackMemory], people: Sequence[Person], frame: int) -> None:
        """Hungarian giữa các track đang chờ và một nhóm người; nhận cặp có chi phí ≤ max_cost của biến thể."""
        cost = np.array([[self._cost(memory, person, frame) for person in people] for memory in waiting])
        for row, column in assign(cost, max_cost_for(self.variant, self.identity_cfg)):
            self._bind(waiting[row], people[column], frame)

    def _start_waited(self, camera: str, frame: int) -> None:
        """Bước 6: track đủ bằng chứng chờ quá max_wait_frames thành người mới, hoặc bị ép khi đã đủ người."""
        for memory in self._waiting(camera):
            if frame - memory.first_seen < int(self.online_cfg["max_wait_frames"]):
                continue
            if not cap_reached(len(self.people), self.max_people):
                self._bind(memory, self._new_person(memory, frame), frame)
            else:
                self._force(memory, frame)

    def _rows(self, cameras: Sequence[str], sightings: Mapping[str, Sequence[Sighting]]) -> list[tuple]:
        """Bước 7."""
        return [identity_row(s, self.tracks[(camera, s.track_id)].gid) for camera in cameras for s in sightings[camera]]

    def _waiting(self, camera: str) -> list[TrackMemory]:
        """Track chưa gắn, đủ bằng chứng của `camera`, xếp theo track_id."""
        return [memory for key, memory in sorted(self.tracks.items())
                if key[0] == camera and memory.gid is None and self._ready(memory)]

    def _ready(self, memory: TrackMemory) -> bool:
        """Đủ bằng chứng để ghép: sàn cần đủ điểm chân tin được; ngoại hình cần đủ tuổi và đã có màu."""
        need = int(self.online_cfg["bind_after_frames"])
        if self.variant == FLOOR_VARIANT:
            return memory.floor_count >= need
        return memory.age >= need and memory.colors.count > 0

    def _free_people(self, camera: str) -> list[Person]:
        """Người chưa có track ở `camera`, xếp theo gid."""
        return [person for gid, person in sorted(self.people.items()) if camera not in person.bound]

    def _cost(self, memory: TrackMemory, person: Person, frame: int, relaxed: bool = False) -> float:
        """Chi phí ghép (np.inf = cấm: track đang bị cấm gắn vào người này, hoặc người này đang được một camera không chung
        khung nhìn với camera của track theo dõi, QĐ-47)."""
        if memory.blocked(person.gid, frame):
            return np.inf
        if separated_from_any(self.layout, memory.camera, person.bound):
            return np.inf
        value = track_person_cost(self.variant, memory, person, self.fps, self.identity_cfg, relaxed, bool(person.bound))
        return np.inf if value is None else value

    def _new_person(self, memory: TrackMemory, frame: int) -> Person:
        """Tạo người mới, đặt ở trung vị các điểm chân gần nhất của track (nếu có)."""
        person = Person(len(self.people) + 1, frame, self.online_cfg)
        point = memory.recent_floor()
        if point is not None:
            person.update([point], memory.last_floor_frame)
        self.people[person.gid] = person
        self.stats["so_nguoi"] = len(self.people)
        return person

    def _force(self, memory: TrackMemory, frame: int) -> None:
        """Đã đủ max_people: ép vào người có chi phí nới lỏng nhỏ nhất (hòa thì gid nhỏ hơn); không có ai thì thôi."""
        options = [(self._cost(memory, person, frame, relaxed=True), person.gid)
                   for person in self._free_people(memory.camera)]
        options = [option for option in options if np.isfinite(option[0])]
        if not options:
            return
        _, gid = min(options)
        self._bind(memory, self.people[gid], frame)
        self.stats["ep_vi_gioi_han"] += 1

    def _bind(self, memory: TrackMemory, person: Person, frame: int) -> None:
        """Gắn track vào người: người nhận màu đã cộng dồn của track."""
        person.bind(memory.camera, memory.track_id)
        person.colors.merge(memory.colors)
        person.last_seen_frame = frame
        memory.gid = person.gid
        memory.bound_since = frame
