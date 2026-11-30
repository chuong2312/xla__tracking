"""Test hình học hộp trên số thuần (không dùng ảnh)."""
import numpy as np

from src.chung.hop import (center, clipped_slices, coverage, foot_point, iou, iou_matrix, scale_rect,
                           stacked_vertically, touches_border, union_box)
from src.chung.trang_thai import ACTIVE_STATES, RELIABLE_FOOT_STATES, SCORED_TRACK_STATES, STATES


def test_iou_edges():
    assert iou((0, 0, 2, 2), (3, 0, 2, 2)) == 0
    assert iou((0, 0, 2, 2), (0, 0, 2, 2)) == 1
    assert iou((0, 0, 0, 2), (0, 0, 2, 2)) == 0
    assert iou_matrix([], []).shape == (0, 0)


def test_scale_rect():
    assert scale_rect((1, 2, 3, 4), 2, 0.5) == (2, 1, 6, 2)


def test_center_and_foot_point():
    assert center((10, 20, 4, 6)) == (12.0, 23.0)
    assert foot_point((10, 20, 4, 6)) == (12.0, 26)


def test_union_box_truncates_to_int():
    assert union_box([(0, 0, 10, 10), (5, 20, 10, 10)]) == (0, 0, 15, 30)
    assert union_box([(0.7, 1.2, 2, 2), (3, 3, 2, 2)]) == (0, 1, 4, 3)


def test_stacked_vertically_needs_horizontal_overlap():
    head = (10, 0, 20, 30)
    legs = (12, 40, 16, 50)
    beside = (40, 0, 20, 30)
    assert stacked_vertically(head, legs)
    assert not stacked_vertically(head, beside)
    assert not stacked_vertically(head, (28, 40, 16, 50), 0.5)
    assert stacked_vertically(head, (28, 40, 16, 50), 0.1)


def test_touches_border_uses_width_then_height():
    box = (90, 40, 10, 10)
    assert touches_border(box, (100, 200), 0)
    assert not touches_border(box, (200, 100), 0)
    assert touches_border((50, 50, 10, 10), (200, 200), 50)
    assert not touches_border((50, 50, 10, 10), (200, 200), 49)


def test_coverage_is_share_of_inner_box():
    assert coverage((0, 0, 10, 10), (0, 0, 20, 20)) == 1.0
    assert coverage((0, 0, 10, 10), (5, 0, 20, 20)) == 0.5
    assert coverage((0, 0, 0, 10), (0, 0, 20, 20)) == 0.0
    assert coverage((0, 0, 10, 10), (50, 50, 5, 5)) == 0.0


def test_clipped_slices_clamp_negative_edges():
    image = np.arange(100).reshape(10, 10)
    assert image[clipped_slices(-3, -2, 4, 3)].shape == (3, 4)
    assert image[clipped_slices(8, 8, 20, 20)].shape == (2, 2)
    assert image[clipped_slices(-9, -9, -1, -1)].size == 0


def test_state_groups_are_consistent():
    assert set(ACTIVE_STATES) <= set(STATES)
    assert SCORED_TRACK_STATES == frozenset(ACTIVE_STATES)
    assert set(RELIABLE_FOOT_STATES) < set(ACTIVE_STATES)
    assert "merged" not in RELIABLE_FOOT_STATES
