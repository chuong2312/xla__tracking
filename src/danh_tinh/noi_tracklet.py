"""Nối các đoạn track bị đứt của cùng một người trong MỘT camera (XLA 2.10), và chi phí nối theo sàn.

Khi tracker mất dấu một người (bị che lâu, hoặc tách khỏi nhóm mà không ghép lại được),
người đó xuất hiện lại với một ID mới. Bước này chạy SAU khi đã bám người xong cả video.

A. Nối bằng pixel (QĐ-23, `link_tracklets`; ra tracks_linked.csv, giữ nguyên như cũ):
1. Ứng viên: đoạn i kết thúc ở frame e_i, đoạn j bắt đầu ở frame s_j, với 0 < s_j − e_i ≤ max_gap_frames
   (hai đoạn chồng thời gian thì không thể là một người).
2. Vị trí: đoán chỗ của i ở frame s_j bằng vận tốc cuối của i (đo trên vài frame cuối);
   khoảng cách tới chỗ bắt đầu của j, chia cho đường chéo box, phải ≤ max_dist_ratio.
3. Ngoại hình: độ giống màu (src/dac_trung/mau_sac.py) phải ≥ min_color_similarity.
4. Chi phí = w_m · khoảng cách chuẩn hóa + w_c · (1 − độ giống màu). Ghép một-một bằng Hungarian:
   mỗi đoạn nối với tối đa một đoạn sau. Các cặp nối thành chuỗi i → j → k, cả chuỗi lấy ID của đoạn đầu.

B. Nối theo vị trí chân trên sàn (`floor_link_cost`, dùng cho bước gộp Kruskal, src/danh_tinh/gop_kruskal.py):
đo bằng mét thay cho pixel, nên dùng được cả khi đoạn trước ở camera này và đoạn sau ở camera khác.
1. Đoạn sau phải bắt đầu sau khi đoạn trước kết thúc, được chồng tối đa max_overlap_frames frame:
       gap = s_sau − e_trước ≥ −max_overlap_frames
   (track cũ còn trôi theo Kalman vài frame trong lúc track mới của chính người đó đã bắt đầu).
2. d = khoảng cách (mét) từ chân đáng tin CUỐI của đoạn trước (frame f₁) tới chân đáng tin ĐẦU của đoạn sau
   (frame f₂); khoảng thời gian dùng cho bán kính với tới là f₂ − f₁ (không phải gap ở bước 1), vì vị trí
   cuối cùng biết chắc là ở f₁.
3. Chi phí = chi_phi.pair_cost("ngoai_hinh_san", d, f₂ − f₁, …): w_f · d / R(f₂ − f₁) + w_c · (1 − màu), cấm
   nếu d > R hoặc màu khác hẳn. Một bên không có chân đáng tin nào thì chỉ còn màu.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from src.chung.ghep_cap import assign
from src.chung.hop import center
from src.dac_trung.mau_sac import color_similarity
from src.danh_tinh.chi_phi import FLOOR_VARIANT, pair_cost
from src.danh_tinh.doan_track import Segment, Tracklet, relabel, segments_from_rows  # noqa: F401  (đường import cũ)


def _center(box) -> np.ndarray:
    return np.array(center(box))


def _end_velocity(segment: Segment, frames: int) -> np.ndarray:
    """Vận tốc (pixel/frame) đo trên `frames` frame cuối của đoạn."""
    times = sorted(segment.boxes)[-(frames + 1):]
    if len(times) < 2:
        return np.zeros(2)
    return (_center(segment.boxes[times[-1]]) - _center(segment.boxes[times[0]])) / (times[-1] - times[0])


def link_cost(before: Segment, after: Segment, colors: Mapping[int, dict | None], cfg: Mapping) -> float:
    """Chi phí nối đoạn `before` với đoạn `after`; np.inf nếu không được phép."""
    gap = after.first - before.last
    if gap <= 0 or gap > int(cfg["max_gap_frames"]):
        return np.inf
    last_box = before.boxes[before.last]
    predicted = _center(last_box) + gap * _end_velocity(before, int(cfg["velocity_frames"]))
    diagonal = max(float(np.hypot(last_box[2], last_box[3])), 1.0)
    distance = float(np.linalg.norm(predicted - _center(after.boxes[after.first]))) / diagonal
    if distance > float(cfg["max_dist_ratio"]):
        return np.inf
    similarity = color_similarity(colors.get(before.track_id), colors.get(after.track_id))
    if similarity < float(cfg["min_color_similarity"]):
        return np.inf
    return float(cfg["weight_motion"]) * distance + float(cfg["weight_color"]) * (1.0 - similarity)


def link_tracklets(segments: Mapping[int, Segment], colors: Mapping[int, dict | None], cfg: Mapping) -> dict[int, int]:
    """Trả về {ID cũ: ID mới}; ID mới là ID của đoạn đầu tiên trong chuỗi."""
    ids = sorted(segments)
    cost = np.array([[link_cost(segments[a], segments[b], colors, cfg) for b in ids] for a in ids]).reshape(len(ids), len(ids))
    nxt = {ids[i]: ids[j] for i, j in assign(cost, max_cost=float(cfg["max_cost"]))}
    previous = {after: before for before, after in nxt.items()}
    mapping = {}
    for track_id in ids:
        root = track_id
        while root in previous:
            root = previous[root]
        mapping[track_id] = root
    return mapping


def floor_step(earlier: Tracklet, later: Tracklet) -> tuple[float | None, int]:
    """(d, Δt): khoảng cách mét từ chân đáng tin cuối của `earlier` tới chân đáng tin đầu của `later`, và số frame
    giữa hai lần thấy đó. Một bên không có chân đáng tin thì d = None và Δt = later.first − earlier.last."""
    if earlier.floor_last is None or later.floor_first is None:
        return None, later.first - earlier.last
    x0, y0 = earlier.floor[earlier.floor_last]
    x1, y1 = later.floor[later.floor_first]
    return float(np.hypot(x1 - x0, y1 - y0)), later.floor_first - earlier.floor_last


def floor_link_cost(earlier: Tracklet, later: Tracklet, fps: float, identity_cfg: Mapping) -> float | None:
    """Chi phí nối `earlier` → `later` theo vị trí chân trên sàn và màu (mục B ở đầu file); None nếu cấm."""
    if later.first - earlier.last < -int(identity_cfg["max_overlap_frames"]):
        return None
    distance, gap = floor_step(earlier, later)
    return pair_cost(FLOOR_VARIANT, distance, gap, fps, earlier.colors, later.colors, identity_cfg)
