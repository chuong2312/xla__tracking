"""Chế độ gán ID chung TRỰC TUYẾN, nối vào vòng chạy song song từng frame của các camera (QĐ-38).

Các camera cùng chạy frame t (src/he_thong/dong_bo.py). Khi mọi camera xong frame t, OnlineIdentitySink nhận kết quả
của frame t (với mỗi camera: ảnh gốc và các track (track_id, state, box)) và làm 3 việc:
1. Đổi track của từng camera thành lần thấy (src/danh_tinh/quan_sat.py), kèm vị trí chân trên sàn (mét) khi chân đáng
   tin (src/san/diem_chan.py).
2. Cứ color_every_frames frame thì lấy mẫu màu áo/quần trên các box sạch. Box sạch là box có chân đáng tin: người
   nguyên vẹn, không dính ai, không bị mép ảnh cắt. Ảnh được cân màu gray-world bằng hệ số tính từ ảnh đầu tiên của
   camera, giống chế độ ngoại tuyến.
3. Mỗi biến thể có một IdentityManager (src/danh_tinh/quan_ly.py). Nó xử lý frame t và trả các dòng danh tính của
   frame t; sink giữ các dòng đó trong bộ nhớ (không sửa được nữa: quyết định ở frame t chỉ dùng frame ≤ t).
Hết video, close() ghi truc_tuyen/danh_tinh_<biến thể>.csv, global_ids_<biến thể>.csv và cam_x/tracks_<biến thể>.csv
bằng đúng hàm ghi của chế độ ngoại tuyến (src/he_thong/ghi_danh_tinh.py), rồi giữ số liệu trong `stats`. Ghi một lần ở
cuối thay cho ghi dần từng frame chỉ để hai chế độ dùng chung một hàm ghi; nội dung file như nhau từng byte, vì các
dòng sinh theo frame và trong một frame được sắp theo (cam, track_id). Không có bản đồ sàn (thiếu camera.json) thì bỏ
biến thể ngoai_hinh_san (chay.py báo cho người dùng).

Chỉ dùng frame ≤ t: sink không đọc trước frame nào. Riêng mô hình chiều cao người (dùng để chọn chân đáng tin) được
ước lượng một lần trên các frame đầu, lúc khởi động mỗi camera (src/he_thong/mot_camera.py).

Cột global_ids và mã riêng −(track_id + 1) của dòng chưa có gid: xem src/he_thong/ghi_danh_tinh.py.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from src.dac_trung.mau_sac import gray_world_gains
from src.dac_trung.mau_sac_tich_luy import sample_colors
from src.danh_tinh.chi_phi import usable_variants
from src.danh_tinh.quan_ly import IdentityManager
from src.danh_tinh.quan_sat import Sighting, sightings
from src.he_thong.ghi_danh_tinh import write_identity_outputs
from src.san.ban_do import FloorMap
from src.san.diem_chan import reliable_foot

MODE = "truc_tuyen"


class OnlineIdentitySink:
    """Nhận kết quả từng frame của mọi camera, gán ID chung trực tuyến cho từng biến thể và ghi kết quả."""

    def __init__(self, out_dir: str | Path, variants: Sequence[str], fps: float, image_sizes: Mapping[str, tuple],
                 heights: Mapping, floor_map: FloorMap | None, config: Mapping,
                 layout: frozenset = frozenset()):
        """`image_sizes`, `heights`: cỡ ảnh và mô hình chiều cao (hoặc None) của từng camera, ở tọa độ video GỐC."""
        self.out_dir = Path(out_dir) / MODE
        self.variants = usable_variants(variants, floor_map is not None)
        self.image_sizes = image_sizes
        self.heights = heights
        self.floor_map = floor_map
        self.config = config
        max_people = int(config["system"]["max_people"])
        self.managers = {variant: IdentityManager(variant, fps, config["identity"], config["identity_online"],
                                                  max_people, layout) for variant in self.variants}
        self._gains: dict[str, object] = {}
        self._track_rows: dict[str, list[tuple]] = defaultdict(list)
        self._rows: dict[str, list[tuple]] = {variant: [] for variant in self.variants}
        self.stats: dict[str, dict] = {}

    def on_frame(self, frame: int, results: Mapping) -> None:
        """Một frame của mọi camera (results[camera] có .image và .tracks gồm track_id, state, box, n_points)."""
        seen: dict[str, list[Sighting]] = {}
        colors: dict[tuple[str, int], object] = {}
        for camera in sorted(results):
            result = results[camera]
            self._keep_track_rows(camera, frame, result.tracks)
            seen[camera] = self._sightings(camera, frame, result.tracks)
            colors.update(self._sample(camera, frame, result.image, seen[camera]))
        for variant in self.variants:
            rows = sorted(self.managers[variant].step(frame, seen, colors), key=lambda row: (row[1], row[2]))
            self._rows[variant].extend(rows)

    def close(self) -> dict[str, dict]:
        """Ghi danh_tinh, global_ids và tracks theo ID chung; trả số liệu mỗi biến thể (giữ cả ở `stats`).

        Số liệu = số liệu chung của ghi_danh_tinh.write_identity_outputs + số lần tách và số lần ép vì giới hạn số người.
        """
        for variant in self.variants:
            written = write_identity_outputs(self.out_dir, variant, self._rows[variant], dict(self._track_rows))
            manager = self.managers[variant].stats
            self.stats[variant] = {**written, "so_lan_tach": manager["so_lan_tach"],
                                   "ep_vi_gioi_han": manager["ep_vi_gioi_han"]}
        return self.stats

    def _keep_track_rows(self, camera: str, frame: int, tracks: Iterable) -> None:
        """Giữ các dòng tracks.csv (cùng thứ tự) để cuối cùng dựng tracks_<biến thể>.csv."""
        for track in tracks:
            self._track_rows[camera].append((frame, track.track_id, track.state, *track.box, track.n_points))

    def _sightings(self, camera: str, frame: int, tracks: Iterable) -> list[Sighting]:
        """Lần thấy của các track đang sống của một camera."""
        items = [(track.track_id, track.state, track.box) for track in tracks]
        return sightings(camera, frame, items, self.floor_map, self.image_sizes[camera], self.heights.get(camera),
                         self.config["floor_map"])

    def _sample(self, camera: str, frame: int, image, seen: Sequence[Sighting]) -> dict[tuple[str, int], object]:
        """Màu của các box sạch, mỗi color_every_frames frame một lần; hệ số gray-world lấy từ ảnh đầu tiên, hoặc từ chính ảnh đang xét khi identity.gray_world_per_frame."""
        if camera not in self._gains:
            self._gains[camera] = gray_world_gains(image)
        if frame % int(self.config["identity_online"]["color_every_frames"]) != 0:
            return {}
        gains = gray_world_gains(image) if self.config["identity"]["gray_world_per_frame"] else self._gains[camera]
        sampled = {}
        for sighting in seen:
            if reliable_foot(sighting.box, sighting.state, self.image_sizes[camera], self.heights.get(camera),
                             self.config["floor_map"]) is None:
                continue
            sampled[(camera, sighting.track_id)] = sample_colors(image, sighting.box, gains,
                                                                 self.config["features"])
        return sampled
