"""Các thay đổi ID chung của QĐ-47: chân lấy lỏng cho cặp cấm, cạnh cùng lúc gộp trước, trực tuyến ghép với người đang
được theo dõi trước. Chỉ dùng con số (box, tracklet dựng tay), không dùng ảnh."""
import numpy as np

from src.danh_tinh.chi_phi import FLOOR_VARIANT, max_cost_for, APPEARANCE_VARIANT
from src.danh_tinh.doan_track import Tracklet, tracklets_from_rows
from src.danh_tinh.gop_kruskal import group_tracklets
from src.san.ban_do import FloorMap
from src.tim_nguoi.chieu_cao import HeightModel
from tests.test_gop_kruskal import CFG, FPS, OFFLINE, _tracklet
from tests.test_quan_ly import IDENTITY, ONLINE, manager, run

FLOOR_CFG = {"foot_border_px": 2, "min_height_ratio": 0.7, "max_height_ratio": 1.4}
MAP = FloorMap({"cam_a": np.eye(3), "cam_b": np.eye(3)}, 0.01)   # 1 pixel = 1 cm trên sàn
HEIGHTS = HeightModel(0.0, 100.0, [])                              # người cao 100 px ở mọi hàng chân


def _rows(track_id, box, frames):
    return [(f, track_id, "confirmed", *box, 5) for f in frames]


def test_loose_floor_keeps_frames_that_the_height_model_rejects():
    short_box = (100, 100, 20, 40)   # cao 40 px so với 100 mong đợi: tỉ lệ 0,4 < 0,7
    rows = _rows(1, short_box, range(10))
    with_model = tracklets_from_rows("cam_a", rows, MAP, (400, 400), HEIGHTS, FLOOR_CFG, {})[0]
    assert with_model.floor == {}
    assert set(with_model.floor_loose) == set(range(10))
    without_model = tracklets_from_rows("cam_a", rows, MAP, (400, 400), None, FLOOR_CFG, {})[0]
    assert set(without_model.floor) == set(range(10))
    assert without_model.floor_loose is None


def test_loose_floor_conflict_keeps_two_far_people_apart():
    near = Tracklet("cam_a", 1, frozenset(range(20)), {}, None, floor_loose={f: (0.0, 0.0) for f in range(20)})
    far = Tracklet("cam_b", 1, frozenset(range(20)), {}, None, floor_loose={f: (3.0, 0.0) for f in range(20)})
    groups = group_tracklets([near, far], FLOOR_VARIANT, FPS, CFG, OFFLINE, -1)
    assert groups[("cam_a", 1)] != groups[("cam_b", 1)]


def test_covis_edge_merges_at_any_cost_scale():
    cfg = {**CFG, "covis_cost_scale": 0.01, "covis_min_frames": 5}
    # Hai tracklet ở hai camera cùng đứng một chỗ trong cùng 20 frame: cùng một người ở cả hai thang chi phí.
    a = _tracklet("cam_a", 1, range(0, 20), at=(1.0, 1.0))
    b = _tracklet("cam_b", 1, range(0, 20), at=(1.1, 1.0))
    for scale in (1.0, 0.01):
        groups = group_tracklets([a, b], FLOOR_VARIANT, FPS, {**cfg, "covis_cost_scale": scale}, OFFLINE, -1)
        assert groups[("cam_a", 1)] == groups[("cam_b", 1)] >= 1


def test_max_cost_for_uses_appearance_limit_only_for_appearance_variant():
    cfg = {**IDENTITY, "max_cost": 1.0, "appearance_max_cost": 0.3}
    assert max_cost_for(APPEARANCE_VARIANT, cfg) == 0.3
    assert max_cost_for(FLOOR_VARIANT, cfg) == 1.0


def test_online_observed_person_gets_wider_radius():
    """Hai camera đo chân cùng một người lệch 0,6 m: vẫn phải ghép được vào người đang được camera kia theo dõi."""
    online = {**ONLINE, "covis_first": True}
    mgr = type(manager())(FLOOR_VARIANT, FPS, IDENTITY, online, -1)
    gids, _ = run(mgr, range(12), lambda f: {"cam_a": [(1, (1.0, 1.0), None)], "cam_b": [(7, (1.6, 1.0), None)]})
    assert gids[(11, "cam_a", 1)] == gids[(11, "cam_b", 7)] >= 1
