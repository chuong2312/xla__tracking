"""Ghép lại người vừa tách ra khỏi blob gộp, dùng NHIỀU tín hiệu (XLA 2.4).

Khi hai người đi qua nhau rồi tách ra, chỉ dùng màu áo là không đủ (hai người có thể
mặc cùng màu). Chi phí ghép track t với detection d gồm ba phần:
    chi phí = w_m · min(1, khoảng cách / đường chéo)       (liên tục chuyển động, theo Kalman)
            + w_t · (1 − NCC)                             (giống ảnh mẫu chụp trước khi gộp)
            + w_c · (1 − độ giống màu)                    (màu thân trên, thân dưới)
Cặp bị cấm khi khoảng cách lớn hơn `recover_max_dist_ratio` × đường chéo, hoặc khi màu
khác hẳn (độ giống < `recover_min_color_similarity`): áo vàng không được nhận khung áo đỏ.
NCC (tương quan chéo chuẩn hóa) so hai ảnh xám cùng cỡ: 1 là giống hệt, 0 hoặc âm là không giống.
Ảnh mẫu, NCC và màu của box được tính ở src/bam_nguoi/khuon_mau.py.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from src.chung.hop import center
from src.dac_trung.mau_sac import color_similarity
from src.bam_nguoi.ho_so import Track
from src.bam_nguoi.khuon_mau import colors_of, make_template, ncc


def recovery_cost(track: Track, box: Sequence[float], gray: np.ndarray, frame_bgr: np.ndarray, cfg: Mapping, features_cfg: Mapping) -> float:
    """Chi phí ghép track vừa ra khỏi blob gộp với một detection; np.inf nếu bị cấm."""
    cx, cy = center(box)
    distance = np.hypot(cx - track.center[0], cy - track.center[1]) / max(track.diagonal, 1.0)
    if distance > float(cfg["recover_max_dist_ratio"]):
        return np.inf
    template_score = ncc(track.template, make_template(gray, box, cfg["template_size_px"]))
    color_score = color_similarity(track.colors, colors_of(frame_bgr, box, features_cfg))
    if track.colors is not None and color_score < float(cfg["recover_min_color_similarity"]):
        return np.inf
    return (float(cfg["recover_weight_motion"]) * min(1.0, distance)
            + float(cfg["recover_weight_template"]) * (1.0 - template_score)
            + float(cfg["recover_weight_color"]) * (1.0 - color_score))
