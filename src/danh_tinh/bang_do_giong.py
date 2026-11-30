"""Bảng điểm giống nhau giữa mọi cặp (track ở A, track ở B) (bước G).

Với mọi cặp tính điểm keypoint, màu, vị trí sàn (src/danh_tinh/do_giong.py), rồi gộp thành hai bảng:
- "ngoai_hinh": chỉ dùng keypoint + màu;
- "ngoai_hinh_san": thêm vị trí sàn.
Hai bảng được báo cáo RIÊNG, để thấy phần nhận dạng bằng đặc trưng ảnh làm được đến đâu (QĐ-02).
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from src.dac_trung.mau_sac import color_similarity
from src.dac_trung.mo_ta_track import TrackAppearance
from src.danh_tinh.do_giong import combine, geometry_similarity, keypoint_similarity

VARIANTS = ("ngoai_hinh", "ngoai_hinh_san")


def similarity_tables(tracks_a: Mapping[int, TrackAppearance], tracks_b: Mapping[int, TrackAppearance],
                      H_ab: np.ndarray | None, method: str, reid_cfg: Mapping) -> dict[str, np.ndarray]:
    """Các bảng điểm (hàng = track A sắp tăng dần, cột = track B): keypoint, mau, san và hai bảng gộp."""
    ids_a, ids_b = sorted(tracks_a), sorted(tracks_b)
    names = ("keypoint", "mau", "san", *VARIANTS)
    tables = {name: np.full((len(ids_a), len(ids_b)), np.nan) for name in names}
    weights = {"keypoint": reid_cfg["weight_feature"], "mau": reid_cfg["weight_color"], "san": reid_cfg["weight_geometry"]}
    for i, id_a in enumerate(ids_a):
        for j, id_b in enumerate(ids_b):
            a, b = tracks_a[id_a], tracks_b[id_b]
            scores = {
                "keypoint": keypoint_similarity(a.keypoints, b.keypoints, method, reid_cfg),
                "mau": color_similarity(a.colors, b.colors),
                "san": None if H_ab is None else geometry_similarity(a.feet, b.feet, H_ab, float(reid_cfg["geo_sigma_px"])),
            }
            for name, value in scores.items():
                tables[name][i, j] = np.nan if value is None else value
            tables["ngoai_hinh"][i, j] = combine({**scores, "san": None}, weights)
            tables["ngoai_hinh_san"][i, j] = combine(scores, weights)
    return tables
