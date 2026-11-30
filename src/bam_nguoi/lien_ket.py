"""Ghép track với detection sạch (bước D, bước 3 và 4 của mỗi frame).

Mỗi lượt ghép dựng một bảng chi phí: hàng là track, cột là detection sạch, ô (i, j) càng nhỏ thì
track i càng có khả năng là người nằm trong detection j. Thuật toán Hungarian (src/chung/ghep_cap.py)
chọn cách ghép một-một có TỔNG chi phí nhỏ nhất; cặp có chi phí vượt ngưỡng thì bỏ, không ghép.

Ghép hai lượt, theo đúng thứ tự này:
1. Track vừa ra khỏi blob gộp (trong `recover_window_frames` frame sau khi tách) được ghép trước,
   bằng chi phí nhiều tín hiệu của src/bam_nguoi/phuc_hoi.py (vị trí theo Kalman, ảnh mẫu, màu),
   ngưỡng `recover_max_cost`. Lúc vừa tách, vị trí dự đoán kém tin cậy nên không thể chỉ dựa vào IoU.
2. Các track còn lại ghép với các detection còn lại bằng
       chi phí = (1 − IoU) + w · (1 − độ giống màu),      w = `appearance_weight`
   IoU (độ chồng khớp) = diện tích phần chung / diện tích phần hợp của hai box. Cặp có
   IoU < `iou_gate` bị cấm; ngưỡng chi phí là 1 − iou_gate + w (cặp tệ nhất còn được nhận).
   Mặc định w = 0 (chỉ dùng IoU) vì thêm màu làm kết quả trên video thật kém đi; công tắc giữ lại
   để so sánh.
Track đang nằm trong blob gộp không được ghép ở đây: vị trí của nó chỉ theo dự đoán.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from src.chung.ghep_cap import assign, iou_cost
from src.dac_trung.mau_sac import color_similarity
from src.bam_nguoi.ho_so import Track
from src.bam_nguoi.khuon_mau import colors_of
from src.bam_nguoi.phuc_hoi import recovery_cost


def associate(tracks: list[Track], clean: list, merged_ids: set[int], gray: np.ndarray, frame_bgr: np.ndarray,
              cfg: Mapping, features_cfg: Mapping) -> dict[int, int]:
    """Ghép track với detection sạch; trả về {track id: chỉ số detection trong `clean`}."""
    matches = match_returning(tracks, clean, merged_ids, gray, frame_bgr, cfg, features_cfg)
    available = [j for j in range(len(clean)) if j not in matches.values()]
    normal = [t for t in tracks if t.id not in merged_ids and t.id not in matches]
    matches.update(match_normal(normal, clean, available, frame_bgr, cfg, features_cfg))
    return matches


def match_returning(tracks: list[Track], clean: list, merged_ids: set[int], gray: np.ndarray, frame_bgr: np.ndarray,
                    cfg: Mapping, features_cfg: Mapping) -> dict[int, int]:
    """Lượt 1: ghép track vừa ra khỏi blob gộp bằng chi phí nhiều tín hiệu (phuc_hoi.recovery_cost)."""
    matches: dict[int, int] = {}
    window = int(cfg["recover_window_frames"])
    returning = [t for t in tracks if t.id not in merged_ids and t.state != "tentative"
                 and t.frames_since_merge <= window]
    available = list(range(len(clean)))
    if returning and available:
        cost = np.array([[recovery_cost(t, clean[j], gray, frame_bgr, cfg, features_cfg) for j in available] for t in returning])
        for i, j in assign(cost, max_cost=float(cfg["recover_max_cost"])):
            matches[returning[i].id] = available[j]
    return matches


def match_normal(tracks: list[Track], clean: list, available: list[int], frame_bgr: np.ndarray,
                 cfg: Mapping, features_cfg: Mapping) -> dict[int, int]:
    """Lượt 2: ghép `tracks` với các detection `available` bằng (1 − IoU) + w·(1 − độ giống màu)."""
    matches: dict[int, int] = {}
    if not tracks or not available:
        return matches
    gate = float(cfg["iou_gate"])
    weight = float(cfg["appearance_weight"])
    cost = iou_cost([t.box for t in tracks], [clean[j] for j in available], gate)
    if weight > 0:
        cost += weight * color_distance(tracks, [clean[j] for j in available], frame_bgr, features_cfg)
    for i, j in assign(cost, max_cost=1.0 - gate + weight):
        matches[tracks[i].id] = available[j]
    return matches


def color_distance(tracks: list[Track], boxes: list, frame_bgr: np.ndarray, features_cfg: Mapping) -> np.ndarray:
    """Bảng 1 − độ giống màu giữa track và detection; track chưa có màu thì cho 0 (không phạt)."""
    detection_colors = [colors_of(frame_bgr, box, features_cfg) for box in boxes]
    table = np.zeros((len(tracks), len(boxes)))
    for i, track in enumerate(tracks):
        if track.colors is None or track.state == "tentative":
            continue
        for j, colors in enumerate(detection_colors):
            table[i, j] = 1.0 - color_similarity(track.colors, colors)
    return table
