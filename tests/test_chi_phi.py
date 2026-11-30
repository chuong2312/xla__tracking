"""Chi phí ghép và ràng buộc cứng của bước gán ID chung (src/danh_tinh/chi_phi.py, rang_buoc.py, cung_luc.py).

Chỉ dùng con số (khoảng cách, số frame, histogram dựng bằng số), không dùng ảnh.
"""
import numpy as np
import pytest

from src.danh_tinh.chi_phi import (APPEARANCE_VARIANT, FLOOR_VARIANT, floor_cost, pair_cost,
                                   reach_radius_m, relaxed_pair_cost)
from src.danh_tinh.cung_luc import covisibility, same_person_now
from src.danh_tinh.rang_buoc import cap_reached, floor_conflict, same_camera_conflict

CFG = {
    "max_speed_mps": 2.0, "base_radius_m": 0.5, "max_radius_m": 5.0, "weight_floor": 0.7, "weight_color": 0.3,
    "min_color_similarity": 0.3, "max_cost": 1.0, "appearance_max_cost": 1.0, "covis_min_frames": 10, "covis_match_m": 0.75, "covis_cost_scale": 1.0, "gray_world_per_frame": False,
    "covis_conflict_m": 1.5, "max_overlap_frames": 3,
}


def _hist(values):
    """Histogram một chiều (cột) từ danh sách số, chuẩn hóa tổng bằng 1."""
    array = np.asarray(values, dtype=np.float32).reshape(-1, 1)
    return array / array.sum()


SAME = {"upper": _hist([1, 0, 0, 0]), "lower": _hist([0, 1, 0, 0])}
OTHER = {"upper": _hist([0, 0, 1, 0]), "lower": _hist([0, 0, 0, 1])}


def test_reach_radius_grows_with_gap_and_is_capped():
    assert reach_radius_m(0, 25, CFG) == pytest.approx(0.5)
    assert reach_radius_m(25, 25, CFG) == pytest.approx(2.5)
    assert reach_radius_m(10_000, 25, CFG) == pytest.approx(5.0)
    assert reach_radius_m(-5, 25, CFG) == pytest.approx(0.5)


def test_floor_cost_forbids_impossible_walk():
    assert floor_cost(0.25, 0, 25, CFG) == pytest.approx(0.5)
    assert floor_cost(0.6, 0, 25, CFG) is None
    assert floor_cost(0.6, 25, 25, CFG) == pytest.approx(0.6 / 2.5)


def test_floor_variant_mixes_floor_and_colour():
    cost = pair_cost(FLOOR_VARIANT, 0.25, 0, 25, SAME, SAME, CFG)
    assert cost == pytest.approx(0.7 * 0.5 + 0.3 * 0.0)


def test_floor_variant_without_colours_uses_floor_only():
    assert pair_cost(FLOOR_VARIANT, 0.25, 0, 25, None, SAME, CFG) == pytest.approx(0.5)


def test_different_colours_are_forbidden():
    assert pair_cost(FLOOR_VARIANT, 0.1, 0, 25, SAME, OTHER, CFG) is None
    assert pair_cost(APPEARANCE_VARIANT, None, 0, 25, SAME, OTHER, CFG) is None


def test_appearance_variant_ignores_floor():
    assert pair_cost(APPEARANCE_VARIANT, 99.0, 0, 25, SAME, SAME, CFG) == pytest.approx(0.0)
    assert pair_cost(APPEARANCE_VARIANT, 0.1, 0, 25, None, None, CFG) is None


def test_unknown_variant_raises():
    with pytest.raises(ValueError):
        pair_cost("sai", 0.1, 0, 25, SAME, SAME, CFG)
    with pytest.raises(ValueError):
        relaxed_pair_cost("sai", 0.1, 0, 25, SAME, SAME, CFG)


def test_relaxed_cost_has_no_forbidden_pairs():
    """Chi phí nới lỏng (dùng chung cho hai chế độ khi đã đủ max_people): không cấm d > R hay màu khác hẳn."""
    far = relaxed_pair_cost(FLOOR_VARIANT, 1.0, 0, 25, None, None, CFG)
    assert far == pytest.approx(1.0 / 0.5)
    assert relaxed_pair_cost(FLOOR_VARIANT, 0.25, 0, 25, SAME, SAME, CFG) == pytest.approx(pair_cost(FLOOR_VARIANT, 0.25, 0, 25, SAME, SAME, CFG))
    assert relaxed_pair_cost(APPEARANCE_VARIANT, 0.1, 0, 25, SAME, OTHER, CFG) == pytest.approx(1.0)
    assert relaxed_pair_cost(APPEARANCE_VARIANT, 0.1, 0, 25, None, None, CFG) is None


def test_same_camera_overlap_allows_a_few_coasting_frames():
    old, new = set(range(0, 100)), set(range(97, 150))
    assert not same_camera_conflict("cam_a", old, "cam_a", new, CFG)
    assert same_camera_conflict("cam_a", old, "cam_a", set(range(90, 150)), CFG)
    assert not same_camera_conflict("cam_a", old, "cam_b", set(range(0, 100)), CFG)


def test_floor_conflict_needs_enough_common_frames():
    assert floor_conflict(2.0, 10, CFG)
    assert not floor_conflict(2.0, 9, CFG)
    assert not floor_conflict(1.0, 50, CFG)
    assert not floor_conflict(None, 0, CFG)


def test_cap_on_people():
    assert not cap_reached(10, -1)
    assert not cap_reached(3, 4)
    assert cap_reached(4, 4)


def test_covisibility_median_distance():
    a = {f: (0.0, 0.0) for f in range(20)}
    b = {f: (0.3, 0.4) for f in range(10, 40)}
    distance, common = covisibility(a, b)
    assert common == 10
    assert distance == pytest.approx(0.5)
    assert same_person_now(distance, common, CFG)
    assert covisibility(a, {}) == (None, 0)
    assert not same_person_now(0.1, 9, CFG)
