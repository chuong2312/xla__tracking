"""Tracker mới của hệ thống (bước D): Kalman + Lucas-Kanade + Hungarian + máy trạng thái (QĐ-05).

Mỗi frame, theo thứ tự (PeopleTracker.update):
1. Dự đoán: Kalman predict. Nếu Lucas-Kanade đo được độ dịch (đủ điểm tin cậy), vị trí theo
   LK được dùng làm một phép đo cho Kalman. Khi hai người dính nhau, chỉ người đứng trước
   giữ điểm LK; người đứng sau bỏ điểm để không bị "hút" sang người kia (XLA 2.5).
2. Phân loại detection (src/bam_nguoi/phan_tich_blob.py): gộp các mảnh tách, tìm blob gộp.
3. Ghép lại các track vừa ra khỏi blob gộp (trong `recover_window_frames` frame sau khi tách)
   bằng nhiều tín hiệu (src/bam_nguoi/phuc_hoi.py), dùng Hungarian (src/bam_nguoi/lien_ket.py).
4. Ghép các track còn lại với detection sạch: Hungarian trên 1 − IoU + w·(1 − độ giống màu)
   (src/bam_nguoi/lien_ket.py). Màu giúp không tráo tên khi hai người ở sát nhau.
5. Cập nhật trạng thái (máy trạng thái, src/bam_nguoi/vong_doi.py). Track ghép được với detection
   đáng tin thì cập nhật ảnh mẫu, màu (src/bam_nguoi/khuon_mau.py) và chọn lại điểm LK.
6. Tạo track mới từ detection sạch còn thừa (src/bam_nguoi/sinh_track.py). Nếu có mô hình chiều
   cao (src/tim_nguoi/chieu_cao.py) hoặc bảng chiều cao dự phòng (src/tim_nguoi/bang_chieu_cao.py),
   detection quá thấp so với một người (chỉ là mảnh đầu hoặc chân) không được tạo track mới (QĐ-27,
   QĐ-43). Frame có quá nhiều foreground ("khung bão", camera tự chỉnh sáng) không sinh track mới (QĐ-43).

Mọi trạng thái giữ qua các frame nằm ở PeopleTracker: danh sách track, bộ đếm ID và ảnh xám frame
trước. Các module kia chỉ có hàm: nhận track, box và cấu hình, sửa track được đưa vào hoặc trả
về kết quả, không tự giữ gì.
Tracker cũ (legacy/tracker.py) được giữ lại để so sánh.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import cv2
import numpy as np

from src.bam_nguoi.ho_so import Track
from src.bam_nguoi.khuon_mau import locate_by_template, update_appearance
from src.bam_nguoi.lien_ket import associate
from src.bam_nguoi.luong_quang import find_points, median_shift, track_points
from src.bam_nguoi.phan_tich_blob import find_fragments, find_merged, join_split_detections
from src.bam_nguoi.sinh_track import create_tracks, foreground_share
from src.bam_nguoi.vong_doi import count_frame, on_match, on_merged, on_miss, outside, static_out_of_view
from src.tim_nguoi.bang_chieu_cao import HeightTable
from src.tim_nguoi.chieu_cao import HeightModel


class PeopleTracker:
    """Giữ danh sách track của một camera và cập nhật chúng theo từng frame."""

    def __init__(self, cfg: Mapping, kalman_cfg: Mapping, features_cfg: Mapping, heights: HeightModel | None = None,
                 fallback: HeightTable | None = None):
        """`heights`: mô hình chiều cao đường thẳng; `fallback`: bảng dự phòng, chỉ dùng khi `heights` là None.
        Cả hai ở tọa độ XỬ LÝ (cùng tọa độ với frame và detection đưa vào update)."""
        self._cfg = cfg
        self._heights = heights
        self._fallback = fallback
        self._kalman_cfg = kalman_cfg
        self._features_cfg = features_cfg
        self.tracks: list[Track] = []
        self._next_id = 1
        self._previous_gray: np.ndarray | None = None

    def update(self, frame_bgr: np.ndarray, detections: Sequence[Sequence[int]], foreground: np.ndarray | None) -> list[Track]:
        """Xử lý một frame; trả về các track còn hoạt động cùng các track vừa kết thúc (state = lost)."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        for track in self.tracks:  # 1. dự đoán
            self._predict(track, gray)
        predicted = {track.id: track.box for track in self.tracks}
        merged_blobs, merged_ids, clean = self._classify(detections, predicted)  # 2. phân loại
        matches = associate(self.tracks, clean, merged_ids, gray, frame_bgr, self._cfg, self._features_cfg)  # 3, 4. ghép
        for track in self.tracks:  # 5. máy trạng thái
            count_frame(track)
            if track.id in matches:
                self._handle_match(track, clean[matches[track.id]], gray, frame_bgr, foreground)
            elif track.id in merged_ids and track.state != "tentative":
                self._handle_merged(track, merged_blobs, predicted, gray)
            else:
                on_miss(track, self._cfg)
            if outside(track, gray.shape) or static_out_of_view(track, gray.shape, float(self._cfg["static_min_visible_fraction"])):
                track.state = "lost"
        self._add_tracks(clean, matches, gray, frame_bgr, foreground)  # 6. track mới (trừ khi khung bão)
        self._previous_gray = gray
        finished = [t for t in self.tracks if t.state == "lost"]
        self.tracks = [t for t in self.tracks if t.state != "lost"]
        return self.tracks + finished

    def _predict(self, track: Track, gray: np.ndarray) -> None:
        """Kalman dự đoán; nếu LK đo được độ dịch thì dùng làm phép đo nguồn "lk"."""
        before = track.center
        track.kalman.predict()
        track.last_shift = None
        if self._previous_gray is None or len(track.points) == 0:
            return
        old, new = track_points(self._previous_gray, gray, track.points, self._cfg)
        track.points = new.reshape(-1, 1, 2).astype(np.float32)
        shift = median_shift(old, new, int(self._cfg["min_points"]))
        if shift is not None:
            track.last_shift = shift
            track.kalman.correct(before[0] + shift[0], before[1] + shift[1], "lk")

    def _classify(self, detections: Sequence[Sequence[int]], predicted: dict[int, tuple]) -> tuple[dict[int, set[int]], set[int], list]:
        """Gộp mảnh tách, bỏ track mảnh, tìm blob gộp; trả về (blob gộp, id track trong blob, detection sạch)."""
        detections = join_split_detections([tuple(d) for d in detections], predicted, float(self._cfg["split_coverage"]),
                                            float(self._cfg["split_min_horizontal_overlap"]))
        self._drop_fragments(detections, predicted)
        sticky = {t.id for t in self.tracks if t.state == "merged"}
        merged_blobs = find_merged(detections, predicted, float(self._cfg["merge_coverage"]),
                                   sticky, float(self._cfg["merge_keep_coverage"]))
        merged_ids = set().union(*merged_blobs.values()) if merged_blobs else set()
        clean = [d for i, d in enumerate(detections) if i not in merged_blobs]
        return merged_blobs, merged_ids, clean

    def _drop_fragments(self, detections: list, predicted: dict[int, tuple]) -> None:
        """Bỏ track chỉ là mảnh (đầu hoặc chân) của một người đã có track, xem find_fragments."""
        fragments = find_fragments(detections, predicted, float(self._cfg["merge_coverage"]),
                                   float(self._cfg["fragment_max_vertical_overlap"]))
        self.tracks = [t for t in self.tracks if t.id not in fragments]
        for track_id in fragments:
            del predicted[track_id]

    def _handle_match(self, track: Track, box: Sequence[int], gray: np.ndarray, frame_bgr: np.ndarray, foreground) -> None:
        """Có detection sạch: máy trạng thái trước; detection đáng tin thì cập nhật ảnh mẫu, màu, điểm LK."""
        if not on_match(track, box, self.tracks, self._cfg):
            return
        update_appearance(track, gray, frame_bgr, box, self._cfg, self._features_cfg)
        if track.age % int(self._cfg["refresh_every"]) == 0 or len(track.points) < int(self._cfg["min_points"]):
            others = [t.box for t in self.tracks if t.id != track.id]
            track.points = find_points(gray, box, foreground, others, self._cfg)

    def _handle_merged(self, track: Track, merged_blobs: dict[int, set[int]], predicted: dict[int, tuple], gray: np.ndarray) -> None:
        """Nằm trong blob gộp: máy trạng thái; nếu bật `template_search` thì dò lại vị trí bằng ảnh mẫu."""
        on_merged(track, merged_blobs, predicted, self._cfg)
        if track.state == "merged" and self._cfg["template_search"]:
            locate_by_template(track, gray, self._cfg)

    def _add_tracks(self, clean: list, matches: dict[int, int], gray: np.ndarray, frame_bgr: np.ndarray, foreground) -> None:
        """Thêm track mới (sinh_track.create_tracks) vào danh sách và tăng bộ đếm ID."""
        created = create_tracks(clean, matches, self.tracks, self._next_id, gray, frame_bgr, foreground,
                                self._heights, self._cfg, self._kalman_cfg, self._features_cfg,
                                self._fallback, foreground_share(foreground))
        self.tracks.extend(created)
        self._next_id += len(created)
