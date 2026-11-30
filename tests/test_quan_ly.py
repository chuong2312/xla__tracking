"""Bộ quản lý ID chung trực tuyến (src/danh_tinh/quan_ly.py, nguoi.py).

Chỉ dùng con số: lần thấy dựng tay với vị trí sàn (mét) là số, màu là None hoặc histogram nhỏ dựng bằng số.
"""
import numpy as np
import pytest

from src.cham_diem.bat_bien import count_people, duplicate_ids_in_frame
from src.chung.tep_csv import IDENTITY_HEADER
from src.danh_tinh.chi_phi import APPEARANCE_VARIANT, FLOOR_VARIANT
from src.danh_tinh.nguoi import Person, TrackMemory
from src.danh_tinh.quan_ly import IdentityManager
from src.danh_tinh.quan_sat import Sighting

IDENTITY = {
    "max_speed_mps": 2.0, "base_radius_m": 0.5, "max_radius_m": 5.0, "weight_floor": 0.7, "weight_color": 0.3,
    "min_color_similarity": 0.3, "max_cost": 1.0, "appearance_max_cost": 1.0, "covis_min_frames": 10, "covis_match_m": 0.75, "covis_cost_scale": 1.0, "gray_world_per_frame": False,
    "covis_conflict_m": 1.5, "max_overlap_frames": 3,
}
ONLINE = {
    "covis_first": False,
    "bind_after_frames": 3, "max_wait_frames": 5, "color_every_frames": 1, "split_distance_m": 1.0,
    "split_frames": 3, "kalman_acceleration_std_m": 0.02, "kalman_measurement_noise_m": 0.15,
    "kalman_initial_velocity_std_m": 0.1,
}
FPS = 25.0


def _hist(values):
    array = np.asarray(values, dtype=np.float32).reshape(-1, 1)
    return array / array.sum()


RED = {"upper": _hist([1, 0, 0, 0]), "lower": _hist([0, 1, 0, 0])}
BLUE = {"upper": _hist([0, 0, 1, 0]), "lower": _hist([0, 0, 0, 1])}


def manager(variant=FLOOR_VARIANT, max_people=-1):
    return IdentityManager(variant, FPS, IDENTITY, ONLINE, max_people)


def run(mgr, frames, scene):
    """Chạy `mgr` qua các frame; scene(frame) → {camera: [(track_id, floor hoặc None, màu hoặc None)]}.

    Trả {(frame, camera, track_id): gid} và các dòng danh tính dạng dict chuỗi (như csv.DictReader).
    """
    gids, rows = {}, []
    for frame in frames:
        tracks = scene(frame)
        seen = {cam: [Sighting(cam, tid, frame, "confirmed", (0, 0, 10, 20), floor) for tid, floor, _ in items]
                for cam, items in tracks.items()}
        colors = {(cam, tid): color for cam, items in tracks.items() for tid, _, color in items}
        for row in mgr.step(frame, seen, colors):
            gids[(row[0], row[1], row[2])] = row[3]
            rows.append({name: str(value) for name, value in zip(IDENTITY_HEADER, row)})
    return gids, rows


def test_two_cameras_seeing_one_person_get_one_gid():
    mgr = manager()
    gids, rows = run(mgr, range(10), lambda f: {"cam_a": [(1, (1.0, 1.0), None)], "cam_b": [(7, (1.05, 1.0), None)]})
    assert gids[(4, "cam_a", 1)] == -1
    assert gids[(5, "cam_a", 1)] == 1
    assert gids[(5, "cam_b", 7)] == 1
    assert gids[(9, "cam_b", 7)] == 1
    assert count_people(rows) == 1


def test_new_track_at_the_same_spot_gets_the_old_gid():
    def scene(frame):
        if frame < 10:
            return {"cam_a": [(1, (1.0, 1.0), None)]}
        if frame < 12:
            return {"cam_a": []}
        return {"cam_a": [(2, (1.1, 1.0), None)]}

    mgr = manager()
    gids, _ = run(mgr, range(20), scene)
    assert gids[(9, "cam_a", 1)] == 1
    assert gids[(13, "cam_a", 2)] == -1
    assert gids[(14, "cam_a", 2)] == 1
    assert mgr.stats["so_nguoi"] == 1


def test_split_rule_unbinds_the_latest_binding():
    def scene(frame):
        tracks = {"cam_a": [(1, (1.0, 1.0), None)]}
        if frame >= 10:
            tracks["cam_b"] = [(7, (1.0, 1.0) if frame < 15 else (4.0, 4.0), None)]
        return tracks

    mgr = manager()
    gids, rows = run(mgr, range(20), scene)
    assert gids[(12, "cam_b", 7)] == 1
    assert gids[(16, "cam_b", 7)] == 1
    assert gids[(17, "cam_b", 7)] == 2
    assert gids[(19, "cam_a", 1)] == 1
    assert mgr.stats["so_lan_tach"] == 1
    assert duplicate_ids_in_frame(rows) == []


def test_cap_forces_a_waiting_track_onto_a_free_person():
    def scene(frame):
        tracks = [(2, (3.0, 3.0), None)]
        if frame < 8:
            tracks.insert(0, (1, (1.0, 1.0), None))
        return {"cam_a": tracks}

    mgr = manager(max_people=1)
    gids, rows = run(mgr, range(12), scene)
    assert gids[(5, "cam_a", 1)] == 1
    assert gids[(7, "cam_a", 2)] == -1
    assert gids[(8, "cam_a", 2)] == 1
    assert mgr.stats == {"so_nguoi": 1, "so_lan_tach": 0, "ep_vi_gioi_han": 1}
    assert count_people(rows) == 1


def test_same_camera_never_gives_two_tracks_one_gid():
    def scene(frame):
        return {"cam_a": [(1, (1.0, 1.0), None), (2, (1.1, 1.0), None)], "cam_b": [(5, (1.05, 1.0), None)]}

    mgr = manager()
    gids, rows = run(mgr, range(30), scene)
    assert duplicate_ids_in_frame(rows) == []
    assert gids[(29, "cam_a", 1)] != gids[(29, "cam_a", 2)]
    assert count_people(rows) == 2


def test_track_without_reliable_feet_never_becomes_a_person():
    mgr = manager()
    gids, rows = run(mgr, range(30), lambda f: {"cam_a": [(1, None, RED)]})
    assert set(gids.values()) == {-1}
    assert count_people(rows) == 0


def test_appearance_variant_matches_by_colour_and_ignores_the_floor():
    def scene(frame):
        return {"cam_a": [(1, (1.0, 1.0), RED)], "cam_b": [(7, (9.0, 9.0), RED), (8, (1.0, 1.0), BLUE)]}

    mgr = manager(APPEARANCE_VARIANT)
    gids, rows = run(mgr, range(10), scene)
    assert gids[(5, "cam_a", 1)] == 1
    assert gids[(5, "cam_b", 7)] == 1
    assert gids[(5, "cam_b", 8)] == 2
    assert mgr.stats["so_lan_tach"] == 0
    assert duplicate_ids_in_frame(rows) == []


def test_results_repeat_and_never_depend_on_future_frames():
    def scene(frame, late=(1.0, 1.0)):
        tracks = {"cam_a": [(1, (1.0, 1.0), RED)], "cam_b": [(4, (2.0, 2.0), BLUE)]}
        if frame >= 15:
            tracks["cam_b"].append((9, late, RED))
        return tracks

    first, _ = run(manager(), range(25), scene)
    again, _ = run(manager(), range(25), scene)
    other, _ = run(manager(), range(25), lambda f: scene(f, late=(3.0, 2.0)))
    assert first == again
    assert {k: v for k, v in first.items() if k[0] < 15} == {k: v for k, v in other.items() if k[0] < 15}


def test_unknown_variant_raises():
    with pytest.raises(ValueError):
        IdentityManager("sai", FPS, IDENTITY, ONLINE, -1)


def test_person_drops_kalman_when_no_camera_follows():
    person = Person(1, 0, ONLINE)
    assert person.position() is None
    person.bind("cam_a", 3)
    person.update([(1.0, 2.0), (1.2, 2.0)], 4)
    assert person.position() == pytest.approx((1.1, 2.0))
    person.release("cam_a")
    assert person.kalman is None
    assert person.position() == pytest.approx((1.1, 2.0))
    assert person.last_floor_frame == 4


def test_track_memory_median_and_blocking():
    memory = TrackMemory("cam_a", 1, 0, window=3)
    for frame, floor in enumerate([(0.0, 0.0), (9.0, 9.0), (1.0, 1.0), (1.2, 1.0), None]):
        memory.see(floor, None, frame)
    assert memory.recent_floor() == pytest.approx((1.2, 1.0))
    assert (memory.age, memory.floor_count, memory.last_floor_frame) == (5, 4, 3)
    memory.block(2, until_frame=10)
    assert memory.blocked(2, 9)
    assert not memory.blocked(2, 10)
    assert not memory.blocked(3, 9)
