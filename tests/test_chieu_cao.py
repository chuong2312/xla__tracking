"""Test mô hình chiều cao người theo vị trí chân và việc gộp mảnh dựa trên nó (QĐ-26)."""
import numpy as np

from src.tim_nguoi.phat_hien import group_vertical_pieces
from src.tim_nguoi.chieu_cao import HeightModel, fit_height_model, theil_sen

CFG = {"bin_px": 20, "quantile": 90, "min_count": 5, "max_residual": 0.15}


def test_fit_recovers_line_from_whole_people_and_fragments():
    rng = np.random.default_rng(0)
    boxes = []
    for foot in rng.uniform(100, 300, 400):
        height = 0.5 * foot + 10
        if rng.random() < 0.5:
            height *= rng.uniform(0.3, 0.6)  # mảnh người: thấp hơn người nguyên vẹn
        boxes.append((0, int(foot - height), 10, int(height)))
    model = fit_height_model(boxes, CFG)
    assert model is not None
    assert abs(model.expected(200) - 110) < 12


def test_fit_returns_none_without_enough_data():
    assert fit_height_model([(0, 0, 10, 50)] * 3, CFG) is None


def test_groups_head_and_legs_of_one_person():
    heights = HeightModel(a=0.5, b=0.0, points=[])  # chân ở y=200 → người cao 100
    head, legs = (50, 100, 20, 25), (48, 150, 24, 50)
    assert group_vertical_pieces([head, legs], 1.0, heights, 1.15) == [(48, 100, 24, 100)]


def test_does_not_group_two_people_one_behind_the_other():
    heights = HeightModel(a=0.5, b=0.0, points=[])
    far_person, near_person = (55, 60, 15, 40), (50, 102, 25, 98)  # gộp lại cao 140 > 1.15 × 100
    assert sorted(group_vertical_pieces([far_person, near_person], 1.0, heights, 1.15)) == sorted([far_person, near_person])


def test_theil_sen_ignores_one_outlier():
    points = [(y, 2.0 * y + 5) for y in range(10, 110, 10)] + [(120, 20.0)]
    a, b = theil_sen(points)
    assert abs(a - 2.0) < 1e-6 and abs(b - 5.0) < 1e-6


def test_tall_enough_rejects_head_fragment_but_accepts_whole_person():
    from src.tim_nguoi.chieu_cao import tall_enough
    heights = HeightModel(a=0.5, b=0.0, points=[])  # chân ở y=200 → người cao 100
    shape = (288, 360)
    assert tall_enough((100, 100, 25, 100), heights, 0.6, shape, 5)
    assert not tall_enough((100, 160, 25, 40), heights, 0.6, shape, 5)


def test_tall_enough_accepts_short_box_at_image_border():
    from src.tim_nguoi.chieu_cao import tall_enough
    heights = HeightModel(a=0.5, b=0.0, points=[])
    assert tall_enough((100, 250, 25, 38), heights, 0.6, (288, 360), 5)  # đáy box chạm mép dưới


def test_tracker_does_not_start_track_from_fragment(lab4p):
    """Trên một frame thật: khung đủ cao một người được tạo track, khung chỉ cao như cái đầu thì không."""
    from du_lieu_that import CONFIG, read_frame
    from src.bam_nguoi.bo_bam import PeopleTracker
    heights = HeightModel(a=0.5, b=0.0, points=[])
    tracker = PeopleTracker(CONFIG["people_tracker"], CONFIG["kalman"], CONFIG["features"], heights=heights)
    whole, fragment = (50, 100, 25, 100), (200, 160, 25, 40)
    tracks = tracker.update(read_frame(lab4p, "cam_a", 700), [whole, fragment], None)
    assert [t.box for t in tracks] == [whole]


def test_fit_rejects_scene_where_height_does_not_follow_foot_position():
    rng = np.random.default_rng(1)
    boxes = []
    for foot in rng.uniform(100, 300, 400):
        height = 60.0 if (foot // 40) % 2 == 0 else 120.0  # nhiều tầng: chiều cao nhảy lên xuống
        boxes.append((0, int(foot - height), 10, int(height)))
    assert fit_height_model(boxes, CFG) is None


CLEAN_CFG = dict(CFG, max_frame_foreground_share=0.3, clean_border_px=2, clean_max_area_fraction=0.95)


def test_cleaning_drops_storm_frame_border_boxes_and_area_ceiling():
    from src.tim_nguoi.chieu_cao import usable_height_boxes
    person, at_border, huge = (100, 50, 30, 90), (0, 50, 30, 90), (100, 20, 100, 200)   # huge: 20000 ≥ 0,95 × 20000
    boxes = [person, at_border, huge]
    assert usable_height_boxes(boxes, 0.05, (360, 288), CLEAN_CFG, 20000) == [person]
    assert usable_height_boxes(boxes, 0.5, (360, 288), CLEAN_CFG, 20000) == []           # khung bão: bỏ cả frame


def test_envelope_points_reuse_height_bins():
    from src.tim_nguoi.chieu_cao import envelope_points, height_bins
    boxes = [(0, 200 - h, 10, h) for h in range(60, 100)] + [(0, 260 - h, 10, h) for h in range(80, 120)]
    bins = height_bins(boxes, CFG)
    assert [y for y, _ in bins] == [y for y, _ in envelope_points(boxes, CFG)]
    assert all(len(heights) >= CFG["min_count"] for _, heights in bins)


TABLE_CFG = dict(CFG, fallback_max_spread=0.2, fallback_min_height_ratio=0.5)


def test_height_table_drops_ambiguous_bins():
    """Hai dải y_chân, đều có một nửa là mảnh vụn. Dải dưới: người nguyên vẹn cao đều theo vị trí chân
    (bảng giữ). Dải trên: người nguyên vẹn cao từ 1 đến 2 lần nhau, như người đứng nhiều bậc cầu thang
    (phần trên của khoảng tản rộng: bảng bỏ)."""
    from src.tim_nguoi.bang_chieu_cao import fit_height_table
    rng = np.random.default_rng(2)
    boxes = []
    for foot in rng.uniform(100, 300, 1600):
        whole = 0.5 * foot + 10
        if foot < 200:
            whole *= rng.uniform(1.0, 2.0)                    # nhiều độ cao lẫn lộn
        else:
            whole *= rng.uniform(0.95, 1.0)                   # sàn phẳng
        height = whole * rng.uniform(0.2, 0.5) if rng.random() < 0.5 else whole   # một nửa là mảnh vụn
        boxes.append((0, int(foot - height), 10, int(height)))
    table = fit_height_table(boxes, TABLE_CFG)
    assert table is not None
    assert table.expected(150) is None
    assert abs(table.expected(250) - 135) < 10
    assert table.min_ratio == 0.5


def test_height_table_is_none_without_enough_boxes():
    from src.tim_nguoi.bang_chieu_cao import fit_height_table
    assert fit_height_table([(0, 0, 10, 50)] * 3, TABLE_CFG) is None


# ---- Bậc thang ước lượng chiều cao (QĐ-43 bổ sung) ----
from src.he_thong.mot_camera import TIER_CLEAN, TIER_NONE, TIER_RAW, TIER_TABLE, choose_height_estimate
from src.tim_nguoi.bang_chieu_cao import HeightTable
from src.tim_nguoi.co_xu_ly import ProcessingSize, height_table_to_native

TIER_CFG = dict(CFG, min_count=5, fallback_max_spread=0.2, fallback_min_height_ratio=0.5)


def line_boxes(slope: float, n: int = 200, foot_range=(100, 300)) -> list:
    """Người nguyên vẹn cao slope·y_chân + 10 (chỉ con số)."""
    feet = np.linspace(*foot_range, n)
    return [(0, int(f - (slope * f + 10)), 10, int(slope * f + 10)) for f in feet]


def test_tier_raw_when_raw_boxes_fit():
    estimate = choose_height_estimate(line_boxes(0.5), [], TIER_CFG)
    assert estimate.tier == TIER_RAW and estimate.model is not None and estimate.table is None


def test_tier_clean_when_only_clean_boxes_fit():
    rng = np.random.default_rng(1)
    dirty = line_boxes(0.5) + [(0, int(f - 270), 10, 270) for f in rng.uniform(100, 300, 400)]   # box "kẹt trần": làm đường lệch hẳn
    estimate = choose_height_estimate(dirty, line_boxes(0.5), TIER_CFG)
    assert estimate.tier == TIER_CLEAN and estimate.model is not None


def test_tier_table_when_no_line_fits_but_bins_are_clear():
    # chiều cao theo y gãy khúc (cầu thang): không thẳng, nhưng từng khoảng rõ ràng
    boxes = []
    for foot, height in [(100, 40), (125, 80), (150, 40), (175, 80), (200, 40), (225, 80)]:
        boxes += [(0, foot - height, 10, height)] * 10
    estimate = choose_height_estimate(boxes, boxes, TIER_CFG)
    assert estimate.tier == TIER_TABLE and estimate.model is None and estimate.table is not None


def test_tier_none_without_data():
    estimate = choose_height_estimate([], [], TIER_CFG)
    assert estimate.tier == TIER_NONE and estimate.model is None and estimate.table is None


def test_height_table_to_native_divides_by_scale():
    processing = ProcessingSize((1280, 720), (640, 360))   # s_y = 0,5
    table = HeightTable([(100.0, 40.0), (125.0, 50.0)], 25.0, 0.5)
    native = height_table_to_native(table, processing)
    assert native.points == [(200.0, 80.0), (250.0, 100.0)] and native.bin_px == 50.0 and native.min_ratio == 0.5
    assert height_table_to_native(table, ProcessingSize((640, 360), (640, 360))) is table
    assert height_table_to_native(None, processing) is None
