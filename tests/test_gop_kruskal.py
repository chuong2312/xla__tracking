"""Gộp tracklet thành người bằng Kruskal có cặp cấm (src/danh_tinh/gop_kruskal.py, do_thi_tracklet.py, union_find.py),
và chi phí nối theo sàn (src/danh_tinh/noi_tracklet.floor_link_cost).

Chỉ dùng con số: tracklet dựng tay với vị trí sàn (mét) và histogram màu dựng bằng số, không dùng ảnh.
"""
import random

import numpy as np
import pytest

from src.danh_tinh.chi_phi import APPEARANCE_VARIANT, FLOOR_VARIANT
from src.danh_tinh.doan_track import Tracklet
from src.danh_tinh.gop_kruskal import group_tracklets
from src.danh_tinh.noi_tracklet import floor_link_cost
from src.danh_tinh.union_find import ConstrainedForest

FPS = 25.0
CFG = {
    "max_speed_mps": 2.0, "base_radius_m": 0.5, "max_radius_m": 5.0, "weight_floor": 0.7, "weight_color": 0.3,
    "min_color_similarity": 0.3, "max_cost": 1.0, "appearance_max_cost": 1.0, "covis_min_frames": 10, "covis_match_m": 0.75, "covis_cost_scale": 1.0, "gray_world_per_frame": False,
    "covis_conflict_m": 1.5, "max_overlap_frames": 3,
}
OFFLINE = {"min_person_frames": 5}


def _hist(values):
    array = np.asarray(values, dtype=np.float32).reshape(-1, 1)
    return array / array.sum()


RED = {"upper": _hist([1, 0, 0, 0]), "lower": _hist([0, 1, 0, 0])}
BLUE = {"upper": _hist([0, 0, 1, 0]), "lower": _hist([0, 0, 0, 1])}


def _tracklet(camera, track_id, frames, at=None, colors=None, floor=None):
    """Tracklet đứng yên ở `at` (mét) suốt các frame, hoặc theo `floor` cho sẵn; at = floor = None: không có chân."""
    frames = list(frames)
    if floor is None:
        floor = {} if at is None else {f: at for f in frames}
    return Tracklet(camera, track_id, frozenset(frames), floor, colors)


def _group(tracklets, variant=FLOOR_VARIANT, max_people=-1, offline=OFFLINE, appearance=None):
    return group_tracklets(tracklets, variant, FPS, CFG, offline, max_people, appearance)


def test_two_cameras_seeing_the_same_spot_are_one_person():
    a = _tracklet("cam_a", 7, range(0, 30), at=(1.0, 1.0))
    b = _tracklet("cam_b", 3, range(0, 30), at=(1.1, 1.0))
    assert _group([a, b]) == {("cam_a", 7): 1, ("cam_b", 3): 1}


def test_two_cameras_far_apart_at_the_same_time_are_two_people():
    a = _tracklet("cam_a", 1, range(0, 30), at=(1.0, 1.0))
    b = _tracklet("cam_b", 1, range(0, 30), at=(3.0, 1.0))
    c = _tracklet("cam_a", 2, range(40, 70), at=(3.0, 1.0))
    groups = _group([a, b, c])
    assert groups[("cam_a", 1)] != groups[("cam_b", 1)]
    assert groups[("cam_b", 1)] == groups[("cam_a", 2)]


def test_same_camera_overlap_never_merges_even_at_zero_cost():
    first = _tracklet("cam_a", 1, range(0, 30), at=(1.0, 1.0), colors=RED)
    second = _tracklet("cam_a", 2, range(10, 40), at=(1.0, 1.0), colors=RED)
    other = _tracklet("cam_b", 1, range(0, 40), at=(1.0, 1.0), colors=RED)
    groups = _group([first, second, other])
    assert groups[("cam_a", 1)] == groups[("cam_b", 1)] == 1
    assert groups[("cam_a", 2)] == 2


def test_broken_track_is_rejoined_on_the_floor():
    before = _tracklet("cam_a", 1, range(0, 20), at=(1.0, 1.0), colors=RED)
    after = _tracklet("cam_a", 2, range(26, 46), at=(1.3, 1.0), colors=RED)
    elsewhere = _tracklet("cam_a", 3, range(26, 46), at=(4.0, 1.0), colors=RED)
    groups = _group([before, after, elsewhere])
    assert groups[("cam_a", 1)] == groups[("cam_a", 2)]
    assert groups[("cam_a", 3)] != groups[("cam_a", 1)]


def test_different_clothes_block_the_link():
    before = _tracklet("cam_a", 1, range(0, 20), at=(1.0, 1.0), colors=RED)
    after = _tracklet("cam_a", 2, range(26, 46), at=(1.0, 1.0), colors=BLUE)
    groups = _group([before, after])
    assert groups[("cam_a", 1)] != groups[("cam_a", 2)]


def test_short_group_gets_no_global_id():
    ghost = _tracklet("cam_a", 1, range(0, 3), at=(1.0, 1.0))
    person = _tracklet("cam_a", 2, range(50, 80), at=(9.0, 9.0))
    assert _group([ghost, person]) == {("cam_a", 1): -1, ("cam_a", 2): 1}


def test_group_length_counts_distinct_frames():
    """Hai camera cùng thấy 12 frame: nhóm dài 12 frame (không phải 24), nên dưới ngưỡng 20 frame."""
    a = _tracklet("cam_a", 1, range(0, 12), at=(1.0, 1.0))
    b = _tracklet("cam_b", 1, range(0, 12), at=(1.0, 1.0))
    assert set(_group([a, b], offline={"min_person_frames": 20}).values()) == {-1}
    assert set(_group([a, b], offline={"min_person_frames": 12}).values()) == {1}


def test_cap_forces_the_cheapest_merge():
    """4 m sau 31 frame vượt bán kính với tới (2,98 m): bình thường là hai người, bật giới hạn 1 người thì bị ép gộp."""
    before = _tracklet("cam_a", 1, range(0, 30), at=(0.0, 0.0))
    after = _tracklet("cam_a", 2, range(60, 90), at=(4.0, 0.0))
    assert _group([before, after]) == {("cam_a", 1): 1, ("cam_a", 2): 2}
    assert _group([before, after], max_people=1) == {("cam_a", 1): 1, ("cam_a", 2): 1}


def test_cap_keeps_longest_groups_when_merging_is_impossible():
    longer = _tracklet("cam_a", 1, range(0, 40), at=(0.0, 0.0))
    shorter = _tracklet("cam_a", 2, range(5, 30), at=(0.0, 0.0))
    assert _group([longer, shorter], max_people=1) == {("cam_a", 1): 1, ("cam_a", 2): -1}


def test_ids_are_numbered_by_first_appearance():
    late = _tracklet("cam_a", 1, range(100, 130), at=(0.0, 0.0))
    early = _tracklet("cam_b", 9, range(0, 30), at=(4.0, 4.0))
    assert _group([late, early]) == {("cam_a", 1): 2, ("cam_b", 9): 1}


def test_result_does_not_depend_on_input_order():
    tracklets = [_tracklet(cam, tid, range(start, start + 30), at=(x, 0.0), colors=RED)
                 for cam, tid, start, x in [("cam_a", 1, 0, 0.0), ("cam_b", 1, 0, 0.1), ("cam_a", 2, 31, 0.2),
                                            ("cam_b", 2, 31, 2.5), ("cam_a", 3, 31, 2.6), ("cam_b", 3, 70, 0.3)]]
    expected = _group(tracklets)
    shuffled = list(tracklets)
    random.Random(1).shuffle(shuffled)
    assert _group(shuffled) == expected
    assert _group(list(reversed(tracklets))) == expected


def test_appearance_variant_links_cameras_seen_at_the_same_time():
    a = _tracklet("cam_a", 1, range(0, 30), colors=RED)
    b = _tracklet("cam_b", 1, range(0, 30), colors=RED)
    assert _group([a, b], variant=APPEARANCE_VARIANT) == {("cam_a", 1): 1, ("cam_b", 1): 1}
    assert _group([a, b], variant=FLOOR_VARIANT) == {("cam_a", 1): 1, ("cam_b", 1): 2}


def test_appearance_score_is_asked_only_after_the_colour_gate():
    asked = []

    def score(x, y):
        asked.append((x.key, y.key))
        return 0.9

    red = _tracklet("cam_a", 1, range(0, 30), colors=RED)
    blue = _tracklet("cam_b", 1, range(0, 30), colors=BLUE)
    red_again = _tracklet("cam_b", 2, range(40, 70), colors=RED)
    groups = _group([red, blue, red_again], variant=APPEARANCE_VARIANT, appearance=score)
    assert asked == [(("cam_a", 1), ("cam_b", 2))]
    assert groups[("cam_a", 1)] == groups[("cam_b", 2)] != groups[("cam_b", 1)]


def test_unknown_variant_raises():
    with pytest.raises(ValueError):
        _group([], variant="sai")


def test_forest_blocks_any_forbidden_member_pair():
    forest = ConstrainedForest([{0}, {1}, {2}], [{2}, set(), {0}])
    assert forest.try_merge(0, 1)
    assert not forest.try_merge(1, 2)
    assert not forest.try_merge(0, 1)
    assert forest.roots() == [0, 2]
    assert forest.members(0) == [0, 1]
    assert forest.size_in_frames(0) == 2


def test_floor_link_measures_time_between_the_two_reliable_feet():
    """Chân đáng tin cuối ở frame 10 (track còn 9 frame không có chân), chân đầu ở frame 25: Δt = 15 → R = 1,7 m."""
    earlier = _tracklet("cam_a", 1, range(0, 20), floor={f: (0.0, 0.0) for f in range(0, 11)})
    later = _tracklet("cam_b", 2, range(25, 40), at=(1.5, 0.0))
    assert floor_link_cost(earlier, later, FPS, CFG) == pytest.approx(1.5 / 1.7)


def test_floor_link_allows_a_few_overlapping_frames():
    earlier = _tracklet("cam_a", 1, range(0, 20), at=(0.0, 0.0))
    assert floor_link_cost(earlier, _tracklet("cam_a", 2, range(16, 30), at=(0.2, 0.0)), FPS, CFG) == pytest.approx(0.4)
    assert floor_link_cost(earlier, _tracklet("cam_a", 2, range(15, 30), at=(0.2, 0.0)), FPS, CFG) is None


def test_floor_link_without_feet_falls_back_to_colour():
    earlier = _tracklet("cam_a", 1, range(0, 20), colors=RED)
    later = _tracklet("cam_a", 2, range(30, 50), at=(9.0, 9.0), colors=RED)
    assert floor_link_cost(earlier, later, FPS, CFG) == pytest.approx(0.0)
    assert floor_link_cost(_tracklet("cam_a", 1, range(0, 20)), _tracklet("cam_a", 2, range(30, 50)), FPS, CFG) is None
