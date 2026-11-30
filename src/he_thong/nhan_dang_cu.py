"""Đường CŨ (chế độ `goc` của chay.py, giữ để so sánh): nối tracklet trong từng camera và nhận dạng lại giữa
cam_a và cam_b sau khi chạy hết video, đúng như chay.py cũ.

Chuyển nguyên từ chay.py, không đổi hành vi; vẫn chỉ ghép một cặp camera cam_a ↔ cam_b (một-một).
`link_camera` còn là bản THAM CHIẾU của tracks_linked.csv: chế độ `truc_tuyen` dùng thẳng nó, còn chế độ ngoại
tuyến tự nối lại bằng cùng các bước (src/he_thong/ngoai_tuyen.link_pixels) và test so hai bản phải giống từng byte.
"""
from __future__ import annotations

from pathlib import Path

from src.san import phep_chieu as homography
from src.chung.tep_csv import GLOBAL_ID_HEADER, write_csv
from src.chung.video import camera_video, read_frames
from src.dac_trung.mau_sac import gray_world_gains
from src.dac_trung.mo_ta_track import describe_tracks
from src.danh_tinh.bang_do_giong import VARIANTS, similarity_tables
from src.danh_tinh.ghep_mot_mot import assign_global_ids
from src.danh_tinh.doan_track import observations_from_rows
from src.danh_tinh.noi_tracklet import link_tracklets, relabel, segments_from_rows

# Cặp camera được nhận dạng lại (cách cũ chỉ ghép hai camera).
CAMERA_PAIR = ("cam_a", "cam_b")


def link_camera(video: str, result, config: dict) -> tuple[list[tuple], dict[int, int]]:
    """Nối tracklet của một camera; màu của mỗi đoạn lấy từ gallery (src/dac_trung/mo_ta_track.py)."""
    gains = gray_world_gains(read_frames(video, {0})[0])
    observations = observations_from_rows(result.rows, 1)
    described = describe_tracks(video, observations, result.image_size, gains, "sift", config["features"])
    colors = {tid: d.colors for tid, d in described.items()}
    mapping = link_tracklets(segments_from_rows(result.rows), colors, config["tracklet_linking"])
    return relabel(result.rows, mapping), mapping


def reidentify(scene: Path, out_dir: Path, results, linked, config: dict) -> dict:
    """Bước F, G: mô tả ngoại hình từng track rồi gán ID toàn cục giữa cam_a và cam_b."""
    method = config["features"]["method"]
    described = {}
    for camera in CAMERA_PAIR:
        video = str(camera_video(scene / camera))
        gains = gray_world_gains(read_frames(video, {0})[0])
        observations = observations_from_rows(linked[camera], int(config["reid"]["min_track_frames"]))
        described[camera] = describe_tracks(video, observations, results[camera].image_size, gains, method, config["features"])
    tables = similarity_tables(described["cam_a"], described["cam_b"], homography.scene_homography(scene), method, config["reid"])
    ids_a, ids_b = sorted(described["cam_a"]), sorted(described["cam_b"])
    global_rows = {v: assign_global_ids(ids_a, ids_b, tables[v], float(config["reid"]["match_threshold"])) for v in VARIANTS}
    for variant, rows in global_rows.items():
        write_csv(out_dir / f"global_ids_{variant}.csv", GLOBAL_ID_HEADER, rows)
    return global_rows
