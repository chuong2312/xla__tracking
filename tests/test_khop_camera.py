"""Kiểm thử kiểm tra ghép hai camera bằng vị trí sàn (src/cham_diem/khop_camera.py, QĐ-35).

Chỉ có con số: khung, frame và một ma trận sàn đơn vị (bản đồ sàn trùng tọa độ ảnh).
"""
import numpy as np

from src.cham_diem.khop_camera import (
    TAU, check_pairs, cross_camera_check, floor_tracks, geometric_pairs, judge, matched_pairs, pair_distance,
    read_global_members, read_global_pairs,
)

IDENTITY = np.eye(3)


def _row(frame, track_id, box, state="confirmed"):
    x, y, w, h = box
    return {"frame": str(frame), "track_id": str(track_id), "state": state, "x": str(x), "y": str(y), "w": str(w), "h": str(h)}


def test_floor_tracks_uses_foot_point_and_drops_cut_or_merged_boxes():
    rows = [_row(1, 7, (10, 20, 20, 60)), _row(2, 7, (10, 230, 20, 58)), _row(3, 7, (10, 20, 20, 60), "merged")]
    tracks = floor_tracks(rows, IDENTITY, 288)
    assert list(tracks[7]) == [1]
    assert np.allclose(tracks[7][1], (20.0, 80.0))


def test_pair_distance_is_median_over_common_frames():
    a = {f: np.array([0.0, 0.0]) for f in range(5)}
    b = {f: np.array([3.0, 4.0]) for f in range(2, 9)}
    assert pair_distance(a, b) == (5.0, 3)
    assert pair_distance(a, {}) == (None, 0)


def test_judge_needs_enough_common_frames():
    assert judge(5.0, 30) == "khop"
    assert judge(TAU + 1, 30) == "lech"
    assert judge(5.0, 3) == "khong_kiem_duoc"


def test_check_pairs_counts_matches_against_floor_positions():
    near = {f: np.array([100.0, 100.0]) for f in range(40)}
    far = {f: np.array([100.0 + 3 * TAU, 100.0]) for f in range(40)}
    later = {f: np.array([100.0, 100.0]) for f in range(100, 140)}
    tracks_a = {1: near, 2: near}
    tracks_b = {10: near, 20: far, 30: later}
    sure = geometric_pairs(tracks_a, tracks_b)
    assert sure == {(1, 10), (2, 10)}
    counts = check_pairs([(1, 10), (2, 20), (3, 30)], tracks_a, tracks_b, sure)
    assert counts == {"ghep": 3, "khop": 1, "lech": 1, "khong_kiem_duoc": 1, "cap_hinh_hoc": 2, "bat_duoc": 1}


def test_read_global_pairs_skips_unmatched_tracks(tmp_path):
    path = tmp_path / "global_ids_ngoai_hinh.csv"
    path.write_text("cam,track_id,global_id\ncam_a,1,1\ncam_a,2,-1\ncam_b,5,1\ncam_b,6,-1\n", encoding="utf-8")
    assert read_global_pairs(path) == [(1, 5)]


def test_read_global_members_collects_many_tracks_per_camera(tmp_path):
    path = tmp_path / "global_ids_ngoai_hinh.csv"
    path.write_text("cam,track_id,global_id\ncam_a,7,1\ncam_a,3,1\ncam_a,2,-1\ncam_b,5,1\ncam_c,9,2\n", encoding="utf-8")
    assert read_global_members(path) == {"1": {"cam_a": [3, 7], "cam_b": [5]}, "2": {"cam_c": [9]}}


def test_many_to_one_gives_one_matched_pair_per_track_combination(tmp_path):
    path = tmp_path / "global_ids_ngoai_hinh.csv"
    path.write_text("cam,track_id,global_id\ncam_a,1,1\ncam_a,2,1\ncam_b,10,1\n", encoding="utf-8")
    assert matched_pairs(read_global_members(path), "cam_a", "cam_b") == [(1, 10), (2, 10)]
    assert read_global_pairs(path) == [(1, 10), (2, 10)]


def _write_run(folder, cameras, ids_rows):
    """Một thư mục kết quả giả: mỗi camera có tracks_linked.csv với track 1 và 2 đứng yên tại cùng chỗ (khung 20x60)."""
    header = "frame,track_id,state,x,y,w,h,n_points\n"
    for camera in cameras:
        (folder / camera).mkdir()
        lines = [f"{f},{t},confirmed,100,100,20,60,0" for t in (1, 2) for f in range(40)]
        (folder / camera / "tracks_linked.csv").write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    (folder / "global_ids_ngoai_hinh.csv").write_text("cam,track_id,global_id\n" + ids_rows, encoding="utf-8")


def test_cross_camera_check_many_to_one_counts_two_matched_pairs(tmp_path):
    _write_run(tmp_path, ["cam_a", "cam_b"], "cam_a,1,1\ncam_a,2,1\ncam_b,1,1\n")
    grounds = {"cam_a": IDENTITY, "cam_b": IDENTITY}
    result = cross_camera_check(tmp_path, grounds, {"cam_a": 288, "cam_b": 288}, ["ngoai_hinh", "khong_co"])
    assert list(result) == ["ngoai_hinh"]
    assert result["ngoai_hinh"]["ghep"] == 2
    assert result["ngoai_hinh"]["khop"] == 2


def test_cross_camera_check_sums_over_three_camera_pairs(tmp_path):
    _write_run(tmp_path, ["cam_a", "cam_b", "cam_c"], "cam_a,1,1\ncam_b,1,1\ncam_c,1,1\n")
    grounds = {camera: IDENTITY for camera in ("cam_a", "cam_b", "cam_c")}
    heights = {camera: 288 for camera in grounds}
    result = cross_camera_check(tmp_path, grounds, heights, ["ngoai_hinh"])
    # ba cặp camera (a,b), (a,c), (b,c), mỗi cặp một cặp track đã ghép
    assert result["ngoai_hinh"]["ghep"] == 3
    assert result["ngoai_hinh"]["khop"] == 3
    # mỗi cặp camera có 4 cặp hình học (track 1 và 2 trùng vị trí), trong đó 1 cặp đã được ghép
    assert result["ngoai_hinh"]["cap_hinh_hoc"] == 12
    assert result["ngoai_hinh"]["bat_duoc"] == 3


def test_cross_camera_check_reads_ids_from_ids_dir_and_custom_tracks_name(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    _write_run(run, ["cam_a", "cam_b"], "cam_a,1,1\ncam_b,1,1\n")
    for camera in ("cam_a", "cam_b"):
        (run / camera / "tracks_linked.csv").rename(run / camera / "tracks.csv")
    ids = tmp_path / "ids"
    ids.mkdir()
    (run / "global_ids_ngoai_hinh.csv").rename(ids / "global_ids_ngoai_hinh.csv")
    grounds = {"cam_a": IDENTITY, "cam_b": IDENTITY}
    result = cross_camera_check(run, grounds, {"cam_a": 288, "cam_b": 288}, ["ngoai_hinh"], tracks_name="tracks.csv", ids_dir=ids)
    assert result["ngoai_hinh"]["ghep"] == 1
