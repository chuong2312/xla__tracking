"""Chẩn đoán ID chung ngoại tuyến trên cảnh EPFL: vì sao một "cặp hình học" (QĐ-35) không được ghép chung ID.

Cách dùng (cần thư mục kết quả đã có tracks.csv và <chế độ>/global_ids_<biến thể>.csv):
    python -m tools.minh_hoa_danh_tinh --run outputs/he_thong/<cảnh> --scene data/canh/epfl_lab4p_c0_c1 \
        [--bien-the ngoai_hinh_san] [--max-nguoi 4]

Với mỗi cặp track (cam_a, cam_b) mà thước QĐ-35 coi là "cặp hình học" (≥ 25 frame chung, trung vị khoảng cách chân
≤ 40 đơn vị ≈ 0,75 m) và mỗi cặp bị xếp "lệch", in: global_id của hai track; số frame chung theo thước và theo chân
ĐÁNG TIN của bước ID chung (src/san/diem_chan.py); khoảng cách chân (mét); độ giống màu; cạnh nào có trong đồ thị
(src/danh_tinh/do_thi_tracklet.py) và lý do không ghép được. Ghi bảng CSV vào outputs/explain/danh_tinh/.
Công cụ chỉ ĐỌC kết quả và chạy lại phép tính cạnh; không đổi thuật toán, không đổi thước đo.
"""
from __future__ import annotations

import argparse
import csv
from itertools import combinations
from pathlib import Path

from src.cham_diem.khop_camera import floor_tracks, geometric_pairs, pair_distance, read_global_members, judge, matched_pairs
from src.chung.cau_hinh import DEFAULT_CONFIG, load_config
from src.chung.tep_csv import read_dict_rows
from src.chung.video import camera_video, video_size
from src.dac_trung.mau_sac import color_similarity
from src.danh_tinh.chi_phi import FLOOR_VARIANT, APPEARANCE_VARIANT
from src.danh_tinh.cung_luc import covisibility
from src.danh_tinh.do_thi_tracklet import EdgeRules, pair_edge, keypoint_appearance
from src.danh_tinh.doan_track import tracklets_from_rows
from src.he_thong.chay_lai import read_track_rows, load_camera
from src.he_thong.ngoai_tuyen import describe_camera
from src.san.ban_do import load_floor_map
from src.san.camera_epfl import scene_calibrations

FIELDS = ("loai", "cam_a_track", "cam_b_track", "gid_a", "gid_b", "frame_chung_thuoc", "d_thuoc_don_vi",
          "frame_chung_tin_duoc", "d_tin_duoc_m", "do_giong_mau", "canh", "ly_do")


def build_tracklets(scene: Path, run: Path, config: dict, cameras: list[str]):
    """Tracklet các camera như bước ngoại tuyến dựng (mô tả màu từ video thật)."""
    floor_map = load_floor_map(scene, cameras, config["floor_map"])
    result = []
    for camera in cameras:
        video = camera_video(scene / camera)
        camera_result, heights, _ = load_camera(run, camera, video)
        described = describe_camera(video, camera_result.rows, camera_result.image_size, config)
        result += tracklets_from_rows(camera, camera_result.rows, floor_map, camera_result.image_size, heights,
                                      config["floor_map"], described,
                                      keypoint_min_frames=int(config["reid"]["min_track_frames"]))
    return {t.key: t for t in result}


def explain_pair(a, b, gid_a: int, gid_b: int, rules: EdgeRules) -> tuple[str, str]:
    """(mô tả cạnh, lý do) của một cặp tracklet."""
    if a is None or b is None:
        return "-", "khong_co_tracklet"
    forbidden, cost, _ = pair_edge(a, b, rules)
    if forbidden:
        return "CAM", "cap_cam"
    if cost is None:
        median, common = covisibility(a.floor, b.floor)
        if common < int(rules.cfg["covis_min_frames"]):
            return "khong", "thieu_frame_chung_chan_tin"
        return "khong", "chan_xa_hoac_mau_lech"
    if gid_a >= 0 and gid_a == gid_b:
        return f"{cost:.2f}", "da_ghep"
    return f"{cost:.2f}", "co_canh_nhung_khong_gop"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--che-do", default="ngoai_tuyen")
    parser.add_argument("--bien-the", default=FLOOR_VARIANT, choices=(APPEARANCE_VARIANT, FLOOR_VARIANT))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=Path("outputs/explain/danh_tinh"))
    args = parser.parse_args()
    config = load_config(args.config)
    cameras = sorted(p.name for p in args.scene.glob("cam_*") if camera_video(p))
    cam_a, cam_b = cameras[0], cameras[1]
    calibrations = scene_calibrations(args.scene, cameras)
    tracks = {c: floor_tracks(read_dict_rows(args.run / c / "tracks.csv"), calibrations[c]["ground"],
                              video_size(camera_video(args.scene / c))[1]) for c in cameras[:2]}
    sure = geometric_pairs(tracks[cam_a], tracks[cam_b])
    members = read_global_members(args.run / args.che_do / f"global_ids_{args.bien_the}.csv")
    gid_of = {(cam, tid): int(gid) for gid, cams in members.items() for cam, ids in cams.items() for tid in ids}
    matched = matched_pairs(members, cam_a, cam_b)
    bad = [p for p in matched if judge(*pair_distance(tracks[cam_a].get(p[0], {}), tracks[cam_b].get(p[1], {}))) == "lech"]
    tracklets = build_tracklets(args.scene, args.run, config, cameras[:2])
    appearance = keypoint_appearance(config["features"]["method"], config["reid"]) if args.bien_the == APPEARANCE_VARIANT else None
    fps = load_camera(args.run, cam_a, camera_video(args.scene / cam_a))[2]
    rules = EdgeRules(args.bien_the, fps, config["identity"], appearance, False)
    rows = []
    for kind, pairs in (("hinh_hoc", sorted(sure)), ("lech", sorted(bad))):
        for id_a, id_b in pairs:
            a, b = tracklets.get((cam_a, id_a)), tracklets.get((cam_b, id_b))
            d_raw, n_raw = pair_distance(tracks[cam_a].get(id_a, {}), tracks[cam_b].get(id_b, {}))
            d_ok, n_ok = covisibility(a.floor, b.floor) if a and b else (None, 0)
            color = f"{color_similarity(a.colors, b.colors):.2f}" if a and b and a.colors and b.colors else ""
            ga, gb = gid_of.get((cam_a, id_a), -1), gid_of.get((cam_b, id_b), -1)
            edge, reason = explain_pair(a, b, ga, gb, rules)
            rows.append((kind, id_a, id_b, ga, gb, n_raw, "" if d_raw is None else f"{d_raw:.0f}", n_ok,
                         "" if d_ok is None else f"{d_ok:.2f}", color, edge, reason))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.scene.name}_{args.che_do}_{args.bien_the}.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    for row in rows:
        print("  ".join(str(v) for v in row))
    for kind in ("hinh_hoc", "lech"):
        reasons: dict[str, int] = {}
        for row in rows:
            if row[0] == kind:
                reasons[row[-1]] = reasons.get(row[-1], 0) + 1
        print(kind, reasons)
    print("Đã ghi", path)


if __name__ == "__main__":
    main()
