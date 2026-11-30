"""Tạo track mới từ detection sạch chưa được ghép (bước D, bước 6 của mỗi frame).

Detection còn thừa sau bước ghép có thể là người mới bước vào, nhưng cũng có thể chỉ là một
mảnh của người đã có track. Vì vậy một detection chỉ sinh track mới khi qua cả ba cửa:
1. Không chồng nhiều lên track CHƯA được ghép ở frame này:  IoU < `new_track_max_iou`.
   Track chưa được ghép mà chồng lên detection thì rất có thể detection đó chính là người ấy.
   Nếu track kia đã được ghép với detection khác thì detection còn thừa là một người khác, ví dụ
   người vừa tách khỏi nhóm đi cùng. Track vừa tạo ở frame này cũng được tính vào phép thử, để
   hai detection gần trùng nhau không sinh hai track.
2. Đủ cao để là cả một người (QĐ-27, src/tim_nguoi/chieu_cao.py):
       h ≥ `new_track_min_height_ratio` · h_mong_đợi(y_chân),
   hoặc box chạm mép ảnh trong `new_track_border_px` pixel (người đang bước vào bị cắt bớt).
   Mảnh đầu hay mảnh chân (áo trùng màu nền) chỉ cao 20–50% chiều cao mong đợi nên bị chặn.
   Mô hình đường thẳng bị loại (cảnh cầu thang, dữ liệu nhiễu) thì dùng bảng chiều cao dự phòng
   (src/tim_nguoi/bang_chieu_cao.py, QĐ-43) với ngưỡng yếu hơn; không có cả hai thì cửa này mở.
3. (Tùy chọn, `new_track_max_inside_ratio` ≤ 1) Detection không nằm gần trọn trong box của một track đã xác nhận:
       coverage = diện tích (detection ∩ box track) / diện tích detection  <  `new_track_max_inside_ratio`
   Lúc đông người, mảnh vụn (tay, chân, bóng) của người đã có track hay bị tách ra và nằm gọn trong box người đó.
   Ngưỡng phải CAO (mặc định 1,01 = tắt) vì người vừa tách khỏi nhóm sau che khuất cũng có detection chồng một phần
   lên track khác.
4. Frame không phải "khung bão" (QĐ-43): tỉ lệ foreground của frame ≤ `birth_max_foreground_share`.
       tỉ lệ foreground = số pixel foreground / số pixel của ảnh
   Khi camera tự chỉnh sáng/màu (hoặc đèn đổi), mô hình nền coi cả mảng lớn của ảnh là chuyển động và
   sinh hàng chục box giả mỗi frame. Trong khung bão, track đang có vẫn được cập nhật bình thường,
   chỉ không sinh track mới; người thật mới vào sẽ được tạo track ngay khi khung hết bão.

Track mới ở trạng thái tentative: Kalman đặt tại tâm detection với vận tốc 0, kích thước bằng
detection, kèm ảnh mẫu, màu và điểm Lucas-Kanade đầu tiên. ID tăng dần, không bao giờ dùng lại.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import cv2
import numpy as np

from src.chung.hop import center, coverage, iou
from src.chung.loc_kalman import ConstantVelocityKalman
from src.tim_nguoi.bang_chieu_cao import HeightTable, fallback_tall_enough
from src.tim_nguoi.chieu_cao import HeightModel, tall_enough
from src.bam_nguoi.ho_so import Track
from src.bam_nguoi.khuon_mau import colors_of, make_template
from src.bam_nguoi.luong_quang import find_points
from src.chung.trang_thai import ACTIVE_STATES


def foreground_share(foreground: np.ndarray | None) -> float:
    """Tỉ lệ pixel foreground (khác 0) trong mask của frame, 0–1; không có mask thì 0."""
    if foreground is None or foreground.size == 0:
        return 0.0
    return cv2.countNonZero(foreground) / foreground.size


def may_start_track(box: Sequence[int], shape: tuple[int, int], heights: HeightModel | None, cfg: Mapping,
                    fallback: HeightTable | None = None, foreground_share: float = 0.0) -> bool:
    """Detection có được tạo track mới không (cửa 2 và 3 ở đầu file).

    Khung bão (foreground_share > birth_max_foreground_share) thì không. Có mô hình đường thẳng thì xét
    tall_enough; không có thì xét bảng dự phòng `fallback`; không có cả hai thì được.
    """
    if foreground_share > float(cfg["birth_max_foreground_share"]):
        return False
    border = float(cfg["new_track_border_px"])
    if heights is not None:
        return tall_enough(box, heights, float(cfg["new_track_min_height_ratio"]), shape, border)
    if fallback is not None:
        return fallback_tall_enough(box, fallback, shape, border)
    return True


def inside_confirmed_track(box: Sequence[int], tracks: list[Track], limit: float) -> bool:
    """Detection có nằm gần trọn (coverage ≥ limit) trong box của một track đã xác nhận không (cửa 3)."""
    return any(t.state in ACTIVE_STATES and coverage(box, t.box) >= limit for t in tracks)


def create_tracks(clean: list, matches: dict[int, int], tracks: list[Track], next_id: int, gray: np.ndarray,
                  frame_bgr: np.ndarray, foreground: np.ndarray | None, heights: HeightModel | None,
                  cfg: Mapping, kalman_cfg: Mapping, features_cfg: Mapping,
                  fallback: HeightTable | None = None, share: float = 0.0) -> list[Track]:
    """Trả về các track tentative mới (ID next_id, next_id + 1, …) từ detection sạch chưa được ghép.

    `share`: tỉ lệ foreground của frame (foreground_share), tính một lần ở PeopleTracker.update.
    """
    limit = float(cfg["new_track_max_iou"])
    inside_limit = float(cfg["new_track_max_inside_ratio"])
    used = set(matches.values())
    unmatched_boxes = [t.box for t in tracks if t.id not in matches]
    created: list[Track] = []
    for index, box in enumerate(clean):
        if index in used or any(iou(box, other) >= limit for other in unmatched_boxes):
            continue
        if not may_start_track(box, gray.shape, heights, cfg, fallback, share):
            continue
        if inside_limit <= 1.0 and inside_confirmed_track(box, tracks, inside_limit):
            continue
        _, _, w, h = box
        box_center = center(box)
        track = Track(next_id + len(created), ConstantVelocityKalman(*box_center, kalman_cfg), (float(w), float(h)), box_center)
        track.template = make_template(gray, box, cfg["template_size_px"])
        track.colors = colors_of(frame_bgr, box, features_cfg)
        others = [t.box for t in tracks] + [t.box for t in created]
        track.points = find_points(gray, box, foreground, others, cfg)
        created.append(track)
        unmatched_boxes.append(track.box)
    return created
