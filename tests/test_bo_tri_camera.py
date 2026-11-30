"""Bố trí camera (src/danh_tinh/bo_tri_camera.py, QĐ-47): cặp camera không chung khung nhìn bị cấm chung ID khi chồng
thời gian, ở cả hai chế độ. Chỉ dùng con số, không dùng ảnh."""
import json

from src.cham_diem.id_chung_them import long_track_coverage, simultaneous_in_separated
from src.danh_tinh.bo_tri_camera import load_layout, separated, separated_from_any
from src.danh_tinh.chi_phi import APPEARANCE_VARIANT, FLOOR_VARIANT
from src.danh_tinh.doan_track import Tracklet
from src.danh_tinh.gop_kruskal import group_tracklets
from src.danh_tinh.quan_ly import IdentityManager
from src.danh_tinh.quan_sat import Sighting
from tests.test_gop_kruskal import BLUE, CFG, FPS, OFFLINE, RED
from tests.test_quan_ly import IDENTITY, ONLINE

LAYOUT = frozenset({frozenset(("cam_a", "cam_c")), frozenset(("cam_b", "cam_c"))})


def test_load_layout(tmp_path):
    assert load_layout(tmp_path) == frozenset()
    (tmp_path / "bo_tri_camera.json").write_text(
        json.dumps({"khong_chung_khung": [["cam_a", "cam_c"], ["cam_c", "cam_b"]]}), encoding="utf-8")
    layout = load_layout(tmp_path)
    assert separated(layout, "cam_c", "cam_a") and separated(layout, "cam_b", "cam_c")
    assert not separated(layout, "cam_a", "cam_b")
    assert not separated(layout, "cam_a", "cam_a")
    assert separated_from_any(layout, "cam_c", ["cam_b"])
    assert not separated_from_any(layout, "cam_a", ["cam_b"])


def _tracklet(camera, track_id, frames, colors):
    return Tracklet(camera, track_id, frozenset(frames), {}, colors)


def test_offline_forbids_overlapping_tracklets_in_separated_cameras():
    a = _tracklet("cam_a", 1, range(0, 30), RED)
    c = _tracklet("cam_c", 1, range(0, 30), RED)
    args = (APPEARANCE_VARIANT, FPS, CFG, OFFLINE, -1)
    without = group_tracklets([a, c], *args)
    assert without[("cam_a", 1)] == without[("cam_c", 1)] >= 1
    with_layout = group_tracklets([a, c], *args, None, LAYOUT)
    assert with_layout[("cam_a", 1)] != with_layout[("cam_c", 1)]


def test_offline_allows_sequential_tracklets_in_separated_cameras():
    a = _tracklet("cam_a", 1, range(0, 30), RED)
    c = _tracklet("cam_c", 1, range(60, 90), RED)
    groups = group_tracklets([a, c], APPEARANCE_VARIANT, FPS, CFG, OFFLINE, -1, None, LAYOUT)
    assert groups[("cam_a", 1)] == groups[("cam_c", 1)] >= 1


def _seen(camera, track_id, frame):
    return Sighting(camera, track_id, frame, "confirmed", (0, 0, 10, 20), (1.0, 1.0))


def test_online_does_not_bind_person_held_by_a_separated_camera():
    for layout, same in ((frozenset(), True), (LAYOUT, False)):
        manager = IdentityManager(FLOOR_VARIANT, FPS, IDENTITY, ONLINE, -1, layout)
        gids = {}
        for frame in range(12):
            seen = {"cam_a": [_seen("cam_a", 1, frame)], "cam_c": [_seen("cam_c", 5, frame)]}
            colors = {("cam_a", 1): RED, ("cam_c", 5): RED}
            for row in manager.step(frame, seen, colors):
                gids[(row[1], row[2])] = row[3]
        assert (gids[("cam_a", 1)] == gids[("cam_c", 5)]) is same


def test_extra_metrics():
    rows = [{"frame": "0", "cam": "cam_a", "track_id": "1", "global_id": "1"},
            {"frame": "0", "cam": "cam_c", "track_id": "2", "global_id": "1"},
            {"frame": "1", "cam": "cam_a", "track_id": "1", "global_id": "1"},
            {"frame": "1", "cam": "cam_b", "track_id": "3", "global_id": "1"}]
    assert simultaneous_in_separated(rows, LAYOUT) == 1
    assert simultaneous_in_separated(rows, frozenset()) == 0
    long_rows = [{"frame": str(f), "cam": "cam_c", "track_id": "9", "global_id": "-1" if f < 5 else "2"} for f in range(25)]
    assert long_track_coverage(long_rows, 25) == {"cam_c": 0.8}
    assert long_track_coverage(long_rows[:10], 25) == {}
