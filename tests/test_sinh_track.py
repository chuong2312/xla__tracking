"""Test sinh track bền vững (QĐ-43): chặn sinh track trong khung bão, bảng chiều cao dự phòng,
track tentative sống qua vài frame mất, track static không trôi theo vận tốc cũ.

Các test luật chỉ dùng con số (box, chiều cao, bộ đếm). Test cần ảnh đọc video thật EPFL camera 2
(cảnh epfl_lab4p_c2_c3): frame 803–855 camera tự chỉnh sáng khi một người áo đen đi sát camera
(tường sáng từ mức xám 216 lên 234), mô hình nền coi khoảng 65% ảnh là foreground.
"""
from __future__ import annotations

import numpy as np
import pytest

from du_lieu_that import CONFIG, ROOT, need
from src.bam_nguoi.ho_so import Track
from src.bam_nguoi.sinh_track import foreground_share, may_start_track
from src.bam_nguoi.vong_doi import on_match, on_miss, static_out_of_view
from src.chung.loc_kalman import ConstantVelocityKalman
from src.tim_nguoi.bang_chieu_cao import HeightTable
from src.tim_nguoi.chieu_cao import HeightModel

LAB4P_C2_C3 = ROOT / "data/canh/epfl_lab4p_c2_c3"
SHAPE = (288, 360)                                  # numpy shape (cao, rộng) của ảnh EPFL
LINE = HeightModel(a=0.5, b=0.0, points=[])         # chân ở y = 200 → người cao 100
TABLE = HeightTable(points=[(150.0, 80.0), (175.0, 90.0), (200.0, 100.0)], bin_px=25.0, min_ratio=0.5)


def tracker_cfg(**changes) -> dict:
    """Section people_tracker của config.yaml, đổi vài khóa cho từng test."""
    return dict(CONFIG["people_tracker"], **changes)


def test_storm_frame_blocks_birth_even_for_whole_person():
    cfg = tracker_cfg(birth_max_foreground_share=0.3)
    whole = (100, 100, 25, 100)
    assert may_start_track(whole, SHAPE, LINE, cfg, foreground_share=0.1)
    assert may_start_track(whole, SHAPE, LINE, cfg, foreground_share=0.3)      # bằng ngưỡng: chưa phải bão
    assert not may_start_track(whole, SHAPE, LINE, cfg, foreground_share=0.31)
    assert not may_start_track((0, 100, 25, 100), SHAPE, None, cfg, foreground_share=0.6)   # sát mép cũng bị chặn


def test_without_line_or_table_any_box_may_start():
    assert may_start_track((100, 160, 25, 40), SHAPE, None, tracker_cfg())


def test_fallback_table_blocks_fragment_but_not_person():
    cfg = tracker_cfg()
    assert not may_start_track((100, 160, 25, 40), SHAPE, None, cfg, fallback=TABLE)   # 40 < 0,5 × 100
    assert may_start_track((100, 140, 25, 60), SHAPE, None, cfg, fallback=TABLE)       # 60 ≥ 50
    assert may_start_track((100, 250, 25, 20), SHAPE, None, cfg, fallback=TABLE)       # chân y = 270: ngoài bảng → mở
    assert may_start_track((100, 250, 25, 38), SHAPE, None, cfg, fallback=TABLE)       # chạm mép dưới


def test_line_model_takes_priority_over_table():
    table = HeightTable(points=[(200.0, 300.0)], bin_px=25.0, min_ratio=0.5)
    box = (100, 120, 25, 80)                                                            # chân y = 200
    assert not may_start_track(box, SHAPE, None, tracker_cfg(), fallback=table)         # 80 < 0,5 × 300
    assert may_start_track(box, SHAPE, LINE, tracker_cfg(), fallback=table)             # 80 ≥ 0,7 × 100


def test_table_interpolates_between_adjacent_bins_only():
    assert TABLE.expected(187.5) == pytest.approx(95.0)
    assert TABLE.expected(140.0) == pytest.approx(80.0)          # trong nửa khoảng quanh điểm đầu
    assert TABLE.expected(130.0) is None                          # ngoài vùng đo
    gap = HeightTable(points=[(100.0, 50.0), (200.0, 100.0)], bin_px=25.0, min_ratio=0.5)
    assert gap.expected(150.0) is None                            # giữa hai điểm có khoảng trống: không đoán


def _track(state: str = "confirmed") -> Track:
    track = Track(1, ConstantVelocityKalman(100.0, 100.0, CONFIG["kalman"]), (30.0, 90.0), (100.0, 100.0), state=state)
    return track


def test_tentative_dies_at_first_miss_by_default():
    track = _track("tentative")
    on_miss(track, tracker_cfg(tentative_max_misses=0))
    assert track.state == "lost"
    assert track.misses == 0


def test_tentative_survives_short_gaps_and_keeps_its_hits():
    cfg = tracker_cfg(tentative_max_misses=2)
    track = _track("tentative")
    on_miss(track, cfg)
    on_miss(track, cfg)
    assert track.state == "tentative"
    on_match(track, (85, 55, 30, 90), [track], cfg)      # thấy lại: bộ đếm mất về 0, số lần thấy cộng tiếp
    assert track.misses == 0
    assert track.consecutive_hits == 2
    for _ in range(3):
        on_miss(track, cfg)
    assert track.state == "lost"


def _moving_static_candidate(cfg) -> Track:
    """Track đang đi xuống 8 px/frame theo Kalman, nhưng LK báo đứng yên (đủ điểm, dịch 0,1 px)."""
    track = _track()
    for step in range(1, 11):
        track.kalman.predict()
        track.kalman.correct(100.0, 100.0 + 8.0 * step)
    track.points = np.zeros((cfg["min_points"], 1, 2), dtype=np.float32)   # tọa độ điểm LK, không phải ảnh
    track.last_shift = (0.0, 0.1)
    return track


def test_static_track_stops_drifting_after_enough_static_frames():
    cfg = tracker_cfg(static_stop_after_frames=3)
    track = _moving_static_candidate(cfg)
    assert track.kalman.velocity[1] > 4.0
    on_miss(track, cfg)
    on_miss(track, cfg)
    assert track.state == "static"
    assert track.kalman.velocity[1] > 4.0                 # mới 2 frame static: chưa dừng (có thể là người đi chậm)
    on_miss(track, cfg)
    assert track.kalman.velocity == (0.0, 0.0)
    before = track.center
    track.kalman.predict()
    assert track.kalman.position == pytest.approx(before)


def test_static_stop_disabled_keeps_old_behaviour():
    cfg = tracker_cfg(static_stop_after_frames=0)
    track = _moving_static_candidate(cfg)
    for _ in range(5):
        on_miss(track, cfg)
    assert track.state == "static"
    assert track.kalman.velocity[1] > 4.0


def test_static_track_mostly_outside_image_is_dropped():
    track = Track(1, ConstantVelocityKalman(180.0, 300.0, CONFIG["kalman"]), (30.0, 90.0), (180.0, 300.0), state="static")
    assert static_out_of_view(track, SHAPE, 0.5)              # box y 255–345, ảnh cao 288: chỉ 33/90 nằm trong
    assert not static_out_of_view(track, SHAPE, 0.0)          # 0 = tắt
    track.state = "confirmed"
    assert not static_out_of_view(track, SHAPE, 0.5)          # chỉ xét track static
    inside = Track(2, ConstantVelocityKalman(180.0, 200.0, CONFIG["kalman"]), (30.0, 90.0), (180.0, 200.0), state="static")
    assert not static_out_of_view(inside, SHAPE, 0.5)


@pytest.fixture(scope="module")
def storm_masks():
    """Mask foreground thật (sau morphology) của EPFL camera 2: frame 700 (yên) và frame 830 (bão).

    Tắt bù phơi sáng (QĐ-41) khi dựng mask: có bù thì frame 830 không còn là khung bão (fg 0,64 → 0,24),
    mà test này kiểm cửa chặn sinh track trên một khung bão thật, không kiểm bộ bù.
    """
    import copy
    from src.chung.video import camera_video, iter_video
    from src.tim_nguoi.phat_hien import PersonDetector
    scene = need(LAB4P_C2_C3)
    detection_cfg = copy.deepcopy(CONFIG["detection"])
    detection_cfg["exposure"]["enabled"] = False
    detection_cfg["local_light"]["enabled"] = False  # QĐ-46 bật mặc định và lọc bớt bão (0,64 → 0,40): test này đo riêng khung bão
    detector = PersonDetector(detection_cfg)
    masks, frames = {}, {}
    for index, frame in iter_video(camera_video(scene / "cam_a")):
        detector.detect(frame)
        detector.update_background(frame, [])
        if index in (700, 830):
            masks[index], frames[index] = detector.last_mask.copy(), frame
        if index >= 830:
            break
    return masks, frames


def test_foreground_share_on_real_quiet_and_storm_frames(storm_masks):
    masks, _ = storm_masks
    assert foreground_share(None) == 0.0
    assert foreground_share(masks[700]) < 0.15        # đo được 0,06
    assert foreground_share(masks[830]) > 0.5         # đo được 0,64


def test_tracker_does_not_start_tracks_in_storm_frame(storm_masks):
    """Cùng một detection: frame yên được tạo track, frame bão thì không."""
    from src.bam_nguoi.bo_bam import PeopleTracker
    masks, frames = storm_masks
    box = (283, 0, 55, 175)
    for index, expected in ((700, 1), (830, 0)):
        tracker = PeopleTracker(tracker_cfg(birth_max_foreground_share=0.3), CONFIG["kalman"], CONFIG["features"])
        assert len(tracker.update(frames[index], [box], masks[index])) == expected


def test_inside_confirmed_track_blocks_only_box_mostly_inside():
    """Cửa 3 (QĐ-43 bổ sung): mảnh nằm gọn trong box track đã xác nhận bị chặn; box chỉ chồng một phần thì không."""
    from src.bam_nguoi.sinh_track import inside_confirmed_track

    def make(box, state):
        track = Track(1, ConstantVelocityKalman(*(box[0] + box[2] / 2, box[1] + box[3] / 2), tracker_kalman_cfg()), (float(box[2]), float(box[3])), (0.0, 0.0))
        track.state = state
        return track

    host = make((100, 100, 40, 100), "confirmed")
    assert inside_confirmed_track((105, 110, 20, 30), [host], 0.85)            # nằm gọn trong box
    assert not inside_confirmed_track((130, 110, 40, 60), [host], 0.85)        # chồng một phần (người vừa tách nhóm)
    assert not inside_confirmed_track((105, 110, 20, 30), [make((100, 100, 40, 100), "tentative")], 0.85)   # track chưa xác nhận không tính


def tracker_kalman_cfg() -> dict:
    return CONFIG["kalman"]
