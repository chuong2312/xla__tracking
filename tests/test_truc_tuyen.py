"""Chế độ trực tuyến nối vào vòng chạy từng frame (src/he_thong/truc_tuyen.py).

Các hàm dựng file kết quả dùng chung với chế độ ngoại tuyến (src/he_thong/ghi_danh_tinh.py) được kiểm bằng con số. Một test chạy trên video thật (tự bỏ qua khi thiếu dữ liệu): bám
người 300 frame đầu của hai camera, rồi phát lại từng frame (ảnh đọc lại từ video, track lấy từ kết quả bám) cho sink.
"""
import copy
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from du_lieu_that import CONFIG
from src.cham_diem.bat_bien import check_header, count_people, duplicate_ids_in_frame
from src.chung.tep_csv import GLOBAL_ID_HEADER, TRACK_HEADER, read_dict_rows
from src.chung.trang_thai import ACTIVE_STATES
from src.chung.video import camera_video, iter_video
from src.danh_tinh.chi_phi import VARIANTS, usable_variants
from src.he_thong.ghi_danh_tinh import camera_stats, global_id_rows, relabel_tracks
from src.he_thong.mot_camera import process_camera
from src.he_thong.truc_tuyen import OnlineIdentitySink
from src.san.ban_do import load_floor_map
from src.tim_nguoi import chieu_cao

CAMERAS = ("cam_a", "cam_b")


def _identity(gids):
    """Dòng danh tính (frame, cam, track_id, gid, state, x, y) từ {(cam, track_id, frame): gid}."""
    return sorted((frame, cam, track, gid, "confirmed", "", "") for (cam, track, frame), gid in gids.items())


def test_main_id_is_the_longest_gid_and_unassigned_tracks_are_counted():
    gids = {("cam_a", 1, 0): -1, ("cam_a", 1, 1): 2, ("cam_a", 1, 2): 3, ("cam_a", 1, 3): 3,
            ("cam_a", 4, 0): 5, ("cam_a", 4, 1): 6, ("cam_b", 2, 0): -1}
    rows = _identity(gids)
    main = global_id_rows(rows)
    assert main == [("cam_a", 1, 3), ("cam_a", 4, 5), ("cam_b", 2, -1)]
    stats = camera_stats(rows, main, {"cam_a": [], "cam_b": [], "cam_c": []})
    assert stats["track_chua_gan_moi_camera"] == {"cam_a": 0, "cam_b": 1, "cam_c": 0}
    assert stats["so_gid_moi_camera"] == {"cam_a": 4, "cam_b": 0, "cam_c": 0}
    assert stats["ty_le_dong_co_gid_moi_camera"] == {"cam_a": round(5 / 6, 3), "cam_b": 0.0, "cam_c": 0.0}


def test_relabel_gives_unassigned_rows_an_id_of_their_own():
    rows = [(0, 1, "tentative", 1, 2, 3, 4, 5), (1, 1, "confirmed", 1, 2, 3, 4, 5), (2, 1, "lost", 1, 2, 3, 4, 5),
            (1, 3, "confirmed", 9, 9, 9, 9, 0)]
    identity = _identity({("cam_a", 1, 1): 7, ("cam_a", 3, 1): -1})
    relabelled = relabel_tracks("cam_a", rows, identity)
    assert [row[1] for row in relabelled] == [-2, 7, -2, -4]
    assert relabelled[1][2:] == rows[1][2:]
    assert camera_stats(identity, global_id_rows(identity), {"cam_a": relabelled})["so_id_moi_camera"] == {"cam_a": 2}


def test_floor_variant_is_skipped_without_a_floor_map():
    assert usable_variants(VARIANTS, False) == ["ngoai_hinh"]
    assert usable_variants(VARIANTS, True) == list(VARIANTS)
    assert usable_variants(("ngoai_hinh_san", "ngoai_hinh"), True) == list(VARIANTS)


def _replay(scene: Path, results, config, out_dir: Path, frames: int):
    """Phát lại từng frame cho sink: ảnh đọc lại từ video, track lấy từ các dòng bám người."""
    tracks = {camera: defaultdict(list) for camera in results}
    for camera, result in results.items():
        for frame, track_id, state, x, y, w, h, points in result.rows:
            tracks[camera][frame].append(SimpleNamespace(track_id=track_id, state=state, box=(x, y, w, h),
                                                         n_points=points))
    heights = {camera: chieu_cao.load(result.tracks_csv.parent / "height_model.json")
               if (result.tracks_csv.parent / "height_model.json").exists() else None
               for camera, result in results.items()}
    sizes = {camera: result.image_size for camera, result in results.items()}
    floor_map = load_floor_map(scene, list(results), config["floor_map"])
    sink = OnlineIdentitySink(out_dir, VARIANTS, results["cam_a"].fps, sizes, heights, floor_map, config)
    streams = {camera: iter_video(camera_video(scene / camera)) for camera in results}
    for frame in range(frames):
        images = {camera: next(streams[camera])[1] for camera in results}
        sink.on_frame(frame, {camera: SimpleNamespace(camera=camera, frame=frame, image=images[camera], detections=(),
                                                      tracks=tuple(tracks[camera][frame])) for camera in results})
    return sink.close()


def test_online_identities_on_real_video_keep_the_invariants(lab4p, tmp_path):
    """300 frame đầu của hai camera thật: đúng tiêu đề, không trùng gid trong một camera ở cùng frame, số người không
    quá số track, tracks_<biến thể>.csv giữ đúng số dòng của tracks.csv, chạy lại hai lần ra file giống hệt."""
    config = copy.deepcopy(CONFIG)
    config["detection"]["height_model"]["frames"] = 300
    results = {camera: process_camera(camera_video(lab4p / camera), camera, tmp_path / "bam" / camera, config,
                                      max_frames=300) for camera in CAMERAS}
    first = _replay(lab4p, results, config, tmp_path / "lan_1", 300)
    _replay(lab4p, results, config, tmp_path / "lan_2", 300)
    local_ids = sum(len({row[1] for row in result.rows if row[2] in ACTIVE_STATES}) for result in results.values())
    for variant in VARIANTS:
        folder = tmp_path / "lan_1" / "truc_tuyen"
        rows = read_dict_rows(folder / f"danh_tinh_{variant}.csv")
        assert check_header(folder / f"danh_tinh_{variant}.csv") == []
        assert check_header(folder / f"global_ids_{variant}.csv", GLOBAL_ID_HEADER) == []
        assert duplicate_ids_in_frame(rows) == []
        assert count_people(rows) == first[variant]["so_nguoi"] <= local_ids
        for camera in CAMERAS:
            relabelled = folder / camera / f"tracks_{variant}.csv"
            assert check_header(relabelled, TRACK_HEADER) == []
            assert len(read_dict_rows(relabelled)) == len(results[camera].rows)
    for path in sorted((tmp_path / "lan_1").rglob("*.csv")):
        assert path.read_bytes() == (tmp_path / "lan_2" / path.relative_to(tmp_path / "lan_1")).read_bytes()
