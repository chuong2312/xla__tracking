"""Chế độ ngoại tuyến (src/he_thong/ngoai_tuyen.py) và ghi kết quả ID chung (src/he_thong/ghi_danh_tinh.py).

Phần đầu chỉ dùng con số (lần thấy dựng tay). Test cuối chạy trên video thật của nhóm (300 frame đầu cảnh
EPFL 4 người, tự bỏ qua nếu thiếu dữ liệu): tracks_linked.csv phải giống hệt cách nối cũ, các bất biến của
bảng danh tính phải đúng, và chạy hai lần ra cùng các file.
"""
import copy
import filecmp

from src.cham_diem.bat_bien import check_header, duplicate_ids_in_frame, tracks_with_many_ids
from src.chung.tep_csv import GLOBAL_ID_HEADER, read_dict_rows
from src.danh_tinh.doan_track import Tracklet, observations_from_rows, tracklets_from_rows
from src.danh_tinh.quan_sat import Sighting
from src.he_thong.ghi_danh_tinh import global_id_rows, relabel_tracks, write_identity_outputs
from src.he_thong.ngoai_tuyen import identity_rows, run_offline


def _tracklet(camera, track_id, frames):
    sightings = tuple(Sighting(camera, track_id, f, "confirmed", (0, 0, 10, 30), None) for f in frames)
    return Tracklet(camera, track_id, frozenset(frames), {}, None, None, sightings)


def test_overlap_frames_belong_to_the_later_tracklet():
    old, new = _tracklet("cam_a", 1, range(0, 10)), _tracklet("cam_a", 2, range(8, 20))
    rows = identity_rows([old, new], {("cam_a", 1): 5, ("cam_a", 2): 5})
    gid = {(row[0], row[2]): row[3] for row in rows}
    assert [gid[(f, 1)] for f in (7, 8, 9)] == [5, -1, -1]
    assert [gid[(f, 2)] for f in (8, 9, 10)] == [5, 5, 5]
    assert rows == sorted(rows, key=lambda row: (row[0], row[1], row[2]))


def test_global_ids_take_the_longest_carried_id():
    rows = [(0, "cam_a", 1, 3, "confirmed", "", ""), (1, "cam_a", 1, 3, "confirmed", "", ""),
            (2, "cam_a", 1, -1, "confirmed", "", ""), (0, "cam_b", 4, -1, "merged", "", ""),
            (0, "cam_a", 2, 2, "confirmed", "", ""), (1, "cam_a", 2, 1, "confirmed", "", "")]
    assert global_id_rows(rows) == [("cam_a", 1, 3), ("cam_a", 2, 1), ("cam_b", 4, -1)]


def test_tracks_without_global_id_keep_an_id_of_their_own():
    track_rows = [(0, 1, "tentative", 0, 0, 5, 9, 1), (1, 1, "confirmed", 0, 0, 5, 9, 1), (1, 2, "confirmed", 9, 0, 5, 9, 1)]
    rows = [(1, "cam_a", 1, 7, "confirmed", "", ""), (1, "cam_a", 2, -1, "confirmed", "", ""),
            (1, "cam_b", 1, 9, "confirmed", "", "")]
    assert [row[1] for row in relabel_tracks("cam_a", track_rows, rows)] == [-2, 7, -3]


def test_written_files_have_the_expected_headers(tmp_path):
    rows = [(0, "cam_a", 1, 1, "confirmed", "1.000", "2.000")]
    stats = write_identity_outputs(tmp_path, "ngoai_hinh_san", rows, {"cam_a": [(0, 1, "confirmed", 0, 0, 5, 9, 1)]})
    assert stats == {"so_nguoi": 1, "so_track_cuc_bo": 1, "so_id_moi_camera": {"cam_a": 1}, "so_gid_moi_camera": {"cam_a": 1},
                     "track_chua_gan_moi_camera": {"cam_a": 0}, "ty_le_dong_co_gid_moi_camera": {"cam_a": 1.0}}
    assert check_header(tmp_path / "danh_tinh_ngoai_hinh_san.csv") == []
    assert check_header(tmp_path / "global_ids_ngoai_hinh_san.csv", GLOBAL_ID_HEADER) == []
    assert check_header(tmp_path / "cam_a" / "tracks_ngoai_hinh_san.csv",
                        ("frame", "track_id", "state", "x", "y", "w", "h", "n_points")) == []


def test_tracklets_keep_keypoints_only_when_long_enough():
    rows = [(f, 1, "confirmed", 10, 10, 20, 60, 5) for f in range(5)] + [(f, 2, "merged", 50, 10, 20, 60, 5) for f in range(20)]

    class Described:
        colors = None
        keypoints = ["crop"]

    tracklets = tracklets_from_rows("cam_a", rows, None, (360, 288), None, {}, {1: Described(), 2: Described()},
                                    keypoint_min_frames=10)
    assert [(t.track_id, t.keypoints, t.first, t.last, t.floor) for t in tracklets] == [(1, None, 0, 4, {}), (2, ["crop"], 0, 19, {})]
    assert [o.clean for o in observations_from_rows(rows, 1)[2]][:1] == [False]


def _real_rows(lab4p, tmp_path, config):
    from src.he_thong.mot_camera import process_camera
    from src.chung.video import camera_video
    results = {cam: process_camera(camera_video(lab4p / cam), cam, tmp_path / "bam" / cam, config, max_frames=300)
               for cam in ("cam_a", "cam_b")}
    return results


def test_offline_mode_on_real_video(lab4p, tmp_path):
    from du_lieu_that import CONFIG
    from src.chung.tep_csv import TRACK_HEADER, write_csv
    from src.he_thong.nhan_dang_cu import link_camera
    from src.san.ban_do import load_floor_map
    config = copy.deepcopy(CONFIG)
    config["detection"]["height_model"]["frames"] = 300
    results = _real_rows(lab4p, tmp_path, config)
    rows = {cam: result.rows for cam, result in results.items()}
    videos = {cam: lab4p / cam / "video.avi" for cam in rows}
    sizes = {cam: result.image_size for cam, result in results.items()}
    floor_map = load_floor_map(lab4p, list(rows), config["floor_map"])
    for out in ("lan_1", "lan_2"):
        run_offline(tmp_path / out, rows, videos, sizes, {}, results["cam_a"].fps, floor_map, config)
    for cam, result in results.items():
        old_rows, _ = link_camera(str(videos[cam]), result, config)
        write_csv(tmp_path / f"cu_{cam}.csv", TRACK_HEADER, old_rows)
        assert filecmp.cmp(tmp_path / "lan_1" / cam / "tracks_linked.csv", tmp_path / f"cu_{cam}.csv", shallow=False)
    for variant in ("ngoai_hinh", "ngoai_hinh_san"):
        table = read_dict_rows(tmp_path / "lan_1" / "ngoai_tuyen" / f"danh_tinh_{variant}.csv")
        assert duplicate_ids_in_frame(table) == []
        assert tracks_with_many_ids(table) == []
        for name in (f"danh_tinh_{variant}.csv", f"global_ids_{variant}.csv", f"cam_b/tracks_{variant}.csv"):
            assert filecmp.cmp(tmp_path / "lan_1" / "ngoai_tuyen" / name, tmp_path / "lan_2" / "ngoai_tuyen" / name, shallow=False)
