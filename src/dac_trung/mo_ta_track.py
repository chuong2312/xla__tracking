"""Mô tả từng track (bước F): chọn gallery, cắt crop chuẩn, chuẩn hóa màu theo camera (gray-world),
trích keypoint và histogram màu.

Với mỗi track: chọn gallery (src/dac_trung/bo_anh_mau.py), cắt crop chuẩn, chuẩn hóa màu theo
camera (gray-world), trích keypoint và histogram màu. Phần so sánh các cặp track nằm ở
src/danh_tinh/bang_do_giong.py, phần ghép một-một ở src/danh_tinh/ghep_mot_mot.py.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from src.chung.hop import foot_point
from src.chung.video import read_frames
from src.dac_trung.bo_anh_mau import Observation, select_gallery
from src.dac_trung.diem_dac_trung import CropFeatures, extract, normalize_crop
from src.dac_trung.mau_sac import apply_gains, body_histograms, gray_world_gains, mean_histograms


@dataclass
class TrackAppearance:
    """Mô tả một track: keypoint của từng crop trong gallery, màu gộp, và điểm chân theo frame."""

    track_id: int
    keypoints: list[CropFeatures]
    colors: dict | None
    feet: dict[int, tuple[float, float]]
    gallery: list[Observation] = field(default_factory=list)


def describe_tracks(video: str, observations: Mapping[int, Sequence[Observation]], image_size: Sequence[int],
                    gains: Sequence[float] | None, method: str, features_cfg: Mapping) -> dict[int, TrackAppearance]:
    """Mô tả mọi track của một camera.

    `gains`: hệ số cân màu gray-world dùng chung cho mọi frame; None = tính lại từ CHÍNH frame đang xét (camera thật tự
    đổi phơi sáng/cân bằng trắng theo thời gian, nên màu đo ở hai thời điểm mới so được với nhau, QĐ-47).
    """
    galleries = {
        track_id: select_gallery(obs, image_size, int(features_cfg["gallery_size"]),
                                 int(features_cfg["gallery_min_gap_frames"]), int(features_cfg["gallery_border_px"]))
        for track_id, obs in observations.items()
    }
    frames = read_frames(video, {o.frame for gallery in galleries.values() for o in gallery})
    result = {}
    for track_id, gallery in galleries.items():
        keypoints, histograms = [], []
        for observation in gallery:
            raw = frames[observation.frame]
            frame = apply_gains(raw, gray_world_gains(raw) if gains is None else gains)
            crop, mask = normalize_crop(frame, observation.box, features_cfg["crop_size"])
            keypoints.append(extract(crop, mask, method, features_cfg))
            histograms.append(body_histograms(crop, mask, features_cfg))
        feet = {o.frame: foot_point(o.box) for o in observations[track_id] if o.clean}
        result[track_id] = TrackAppearance(track_id, keypoints, mean_histograms(histograms), feet, gallery)
    return result
