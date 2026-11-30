"""Chế độ ngoại tuyến (QĐ-38, QĐ-39): bám người xong cả video rồi mới gán ID chung cho mọi camera một lượt.

Được nhìn cả video nên mỗi quyết định dùng được cả quá khứ lẫn tương lai: hai đoạn track cách nhau lâu vẫn so được
với nhau, và chọn được những ảnh đẹp nhất của mỗi track để tả màu áo.
Các bước:
1. Mỗi camera: tả mỗi track MỘT lần (gallery → màu áo/quần và keypoint, src/dac_trung/mo_ta_track.py), với hệ số
   cân màu gray-world lấy từ frame 0 của camera đó.
2. Mỗi camera: nối tracklet bằng pixel (màu theo frame 0, để tracks_linked.csv không đổi) kiểu cũ với đúng các màu đó (QĐ-23) → cam_x/tracks_linked.csv, giữ nguyên
   như trước để còn so với mốc cũ.
3. Dựng tracklet từ track GỐC (chưa nối): quỹ đạo chân đáng tin trên sàn (mét), màu, keypoint
   (src/danh_tinh/doan_track.py). Không dùng kết quả bước 2: bước gộp Kruskal tự nối lại, bằng mét.
4. Mỗi biến thể ("ngoai_hinh", "ngoai_hinh_san"): gộp tracklet của mọi camera bằng Kruskal có cặp cấm
   (src/danh_tinh/gop_kruskal.py) → global_id của từng tracklet. Không có bản đồ sàn thì bỏ biến thể sàn.
5. Ghi <out>/ngoai_tuyen/ (file ở src/he_thong/ghi_danh_tinh.py): danh_tinh_<biến thể>.csv, global_ids_<biến thể>.csv,
   cam_x/tracks_<biến thể>.csv.
Frame chồng: hai tracklet cùng camera cùng nhóm được chồng ≤ max_overlap_frames frame (track cũ còn trôi theo Kalman
vài frame khi track mới đã bắt đầu). Ở các frame chồng đó ID chung thuộc về tracklet BẮT ĐẦU SAU (thường là track
đang thấy người thật), tracklet trước ghi −1, để một ảnh không bao giờ có hai box cùng một ID.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from src.chung.tep_csv import TRACK_HEADER, write_csv
from src.chung.video import read_frames
from src.dac_trung.mau_sac import gray_world_gains
from src.dac_trung.mo_ta_track import TrackAppearance, describe_tracks
from src.danh_tinh.chi_phi import APPEARANCE_VARIANT, VARIANTS, usable_variants
from src.danh_tinh.doan_track import Tracklet, observations_from_rows, tracklets_from_rows
from src.danh_tinh.do_thi_tracklet import keypoint_appearance
from src.danh_tinh.gop_kruskal import group_tracklets
from src.danh_tinh.noi_tracklet import link_tracklets, relabel, segments_from_rows
from src.danh_tinh.quan_sat import identity_row
from src.he_thong.ghi_danh_tinh import write_identity_outputs
from src.san.ban_do import FloorMap

MODE = "ngoai_tuyen"


def describe_camera(video: str | Path, rows: Sequence[tuple], image_size: tuple[int, int],
                    config: Mapping, per_frame: bool = False) -> dict[int, TrackAppearance]:
    """Bước 1: tả mọi track đang sống của một camera (mọi độ dài); cân màu theo frame 0, hoặc theo từng frame khi
    `per_frame` (identity.gray_world_per_frame, QĐ-47)."""
    gains = None if per_frame else gray_world_gains(read_frames(str(video), {0})[0])
    observations = observations_from_rows(rows, 1)
    features = config["features"]
    return describe_tracks(str(video), observations, image_size, gains, features["method"], features)


def link_pixels(camera_dir: Path, rows: Sequence[tuple], described: Mapping[int, TrackAppearance],
                linking_cfg: Mapping) -> int:
    """Bước 2: nối tracklet bằng pixel, ghi camera_dir/tracks_linked.csv; trả về số đoạn đã nối vào đoạn trước."""
    colors = {track_id: appearance.colors for track_id, appearance in described.items()}
    mapping = link_tracklets(segments_from_rows(rows), colors, linking_cfg)
    camera_dir.mkdir(parents=True, exist_ok=True)
    write_csv(camera_dir / "tracks_linked.csv", TRACK_HEADER, relabel(rows, mapping))
    return sum(old != new for old, new in mapping.items())


def frame_owners(tracklets: Sequence[Tracklet], groups: Mapping[tuple[str, int], int]) -> dict[tuple, int]:
    """(camera, frame, global_id) → track_id giữ ID chung ở frame đó: tracklet bắt đầu sau cùng (hòa: track_id lớn)."""
    best: dict[tuple, tuple[int, int]] = {}
    for tracklet in tracklets:
        gid = groups.get(tracklet.key, -1)
        if gid < 0:
            continue
        rank = (tracklet.first, tracklet.track_id)
        for frame in tracklet.frames:
            slot = (tracklet.camera, frame, gid)
            if slot not in best or rank > best[slot]:
                best[slot] = rank
    return {slot: rank[1] for slot, rank in best.items()}


def identity_rows(tracklets: Sequence[Tracklet], groups: Mapping[tuple[str, int], int]) -> list[tuple]:
    """Các dòng danh_tinh (một dòng mỗi track sống mỗi frame), sắp theo (frame, camera, track_id)."""
    owners = frame_owners(tracklets, groups)
    rows = []
    for tracklet in tracklets:
        gid = groups.get(tracklet.key, -1)
        for sighting in tracklet.sightings:
            keeps = gid >= 0 and owners[(tracklet.camera, sighting.frame, gid)] == tracklet.track_id
            rows.append(identity_row(sighting, gid if keeps else -1))
    rows.sort(key=lambda row: (row[0], row[1], row[2]))
    return rows


def run_offline(out_dir: str | Path, camera_rows: Mapping[str, Sequence[tuple]], videos: Mapping[str, str | Path],
                image_sizes: Mapping[str, tuple[int, int]], heights: Mapping, fps: float, floor_map: FloorMap | None,
                config: Mapping, variants: Sequence[str] = VARIANTS, layout: frozenset = frozenset()) -> dict[str, dict]:
    """Chạy cả chế độ ngoại tuyến trên các dòng tracks.csv GỐC của mọi camera; trả về thống kê của từng biến thể.

    `camera_rows`: camera → các dòng (frame, track_id, state, x, y, w, h, n_points) đúng thứ tự tracks.csv.
    `heights`: camera → mô hình chiều cao (hoặc None). `layout`: cặp camera không chung khung nhìn (bo_tri_camera.py). Ghi cam_x/tracks_linked.csv và <out_dir>/ngoai_tuyen/.
    """
    out_dir = Path(out_dir)
    tracklets: list[Tracklet] = []
    for camera in sorted(camera_rows):
        rows = camera_rows[camera]
        described = describe_camera(videos[camera], rows, image_sizes[camera], config)
        merged = link_pixels(out_dir / camera, rows, described, config["tracklet_linking"])
        if config["identity"]["gray_world_per_frame"]:
            described = describe_camera(videos[camera], rows, image_sizes[camera], config, per_frame=True)
        print(f"{camera}: xong, nối {merged} đoạn track bị đứt")
        tracklets += tracklets_from_rows(camera, rows, floor_map, image_sizes[camera], heights.get(camera),
                                         config["floor_map"], described,
                                         keypoint_min_frames=int(config["reid"]["min_track_frames"]))
    stats = {}
    for variant in usable_variants(variants, floor_map is not None):
        appearance = None
        if variant == APPEARANCE_VARIANT:
            appearance = keypoint_appearance(config["features"]["method"], config["reid"])
        groups = group_tracklets(tracklets, variant, fps, config["identity"], config["identity_offline"],
                                 int(config["system"]["max_people"]), appearance, layout)
        rows = identity_rows(tracklets, groups)
        stats[variant] = write_identity_outputs(out_dir / MODE, variant, rows, camera_rows)
        stats[variant]["so_dong_nhuong_frame"] = sum(row[3] < 0 and groups[(row[1], row[2])] >= 0 for row in rows)
    return stats
