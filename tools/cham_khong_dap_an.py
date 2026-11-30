"""Chấm kết quả chay.py khi cảnh CHƯA có đáp án (src/cham_diem/khong_dap_an.py, QĐ-34).

Cách dùng:
    python chay.py --scene data/canh/epfl_lab4p_c0_c1
    python -m tools.cham_khong_dap_an --run outputs/he_thong/epfl_lab4p_c0_c1 --scene data/canh/epfl_lab4p_c0_c1
    python -m tools.cham_khong_dap_an --run outputs/he_thong/<cảnh> --scene data/canh/<cảnh> --che-do ngoai_tuyen
    python -m tools.cham_khong_dap_an --run outputs/he_thong/<cảnh> --scene data/canh/<cảnh> --che-do truc_tuyen --max-nguoi 4

`--che-do goc` (mặc định) chấm tracks_linked.csv và global_ids ở gốc thư mục kết quả như trước. `--che-do truc_tuyen`
hoặc `ngoai_tuyen` chấm kết quả gán ID chung của chế độ đó, cho từng biến thể: bảng QĐ-34 trên
<run>/<chế độ>/cam_x/tracks_<biến thể>.csv (cùng detections.csv gốc), kiểm tra sàn QĐ-35 (global_ids của chế độ
ánh xạ id track GỐC), và các bất biến của bảng danh_tinh_<biến thể>.csv; ghi <run>/<chế độ>/khong_dap_an.json.

In và ghi `khong_dap_an.json` vào thư mục kết quả: so_id, track_moi_frame, phu_nguoi, track_ma, nhay, cao_hop_ly
cho từng camera. Nếu cảnh có `camera.json` (do tools/tao_san_epfl.py ghi: file hiệu chỉnh và số camera) thì
dùng hiệu chỉnh để biết khung nào cao đúng cỡ người, và kiểm tra luôn bước ghép người giữa hai camera bằng vị
trí trên sàn (src/cham_diem/khop_camera.py, QĐ-35): số cặp khớp, lệch, không kiểm được của từng biến thể.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.chung.tep_csv import read_dict_rows
from src.chung.video import camera_video, video_size
from src.cham_diem.bat_bien import check_header, count_people, duplicate_ids_in_frame, tracks_with_many_ids
from src.cham_diem.id_chung_them import long_track_coverage, simultaneous_in_separated
from src.cham_diem.khong_dap_an import scorecard
from src.cham_diem.khop_camera import cross_camera_check
from src.danh_tinh.bang_do_giong import VARIANTS
from src.danh_tinh.bo_tri_camera import load_layout
from src.san.camera_epfl import scene_calibrations

TRACKS_NAME = "tracks_linked.csv"
MODES = ("goc", "truc_tuyen", "ngoai_tuyen")
MAX_EXAMPLES = 5  # số ví dụ vi phạm bất biến ghi vào JSON


def find_cameras(run_dir: Path) -> list[str]:
    """Các camera có kết quả: thư mục cam_* (xếp theo tên) chứa file track."""
    return sorted(path.name for path in run_dir.glob("cam_*") if (path / TRACKS_NAME).exists())


def score_scene(run_dir: Path, scene: Path) -> dict:
    """Bảng chỉ số cho mọi camera có kết quả trong run_dir (và có video trong cảnh)."""
    cameras = find_cameras(run_dir)
    calibrations = scene_calibrations(scene, cameras)
    result = {}
    for camera in cameras:
        if camera_video(scene / camera) is not None:
            height = video_size(camera_video(scene / camera))[1]
            result[camera] = scorecard(run_dir / camera, calibrations[camera], height, TRACKS_NAME)
    return result


def score_cross_camera(run_dir: Path, scene: Path) -> dict:
    """Kiểm tra ghép các camera bằng vị trí sàn (QĐ-35); {} nếu có dưới hai camera hoặc thiếu hiệu chỉnh của một camera."""
    cameras = find_cameras(run_dir)
    calibrations = scene_calibrations(scene, cameras)
    if len(cameras) < 2 or any(calibrations[camera] is None for camera in cameras):
        return {}
    grounds = {camera: calibrations[camera]["ground"] for camera in cameras}
    heights = {camera: video_size(camera_video(scene / camera))[1] for camera in cameras}
    return cross_camera_check(run_dir, grounds, heights, VARIANTS, TRACKS_NAME)


def mode_variants(mode_dir: Path) -> list[str]:
    """Các biến thể có bảng danh_tinh_<biến thể>.csv trong thư mục chế độ (theo thứ tự VARIANTS)."""
    return [variant for variant in VARIANTS if (mode_dir / f"danh_tinh_{variant}.csv").exists()]


def mode_cameras(mode_dir: Path, variants: list[str]) -> list[str]:
    """Camera có file tracks_<biến thể>.csv của chế độ (thư mục cam_* trong mode_dir, xếp theo tên)."""
    return sorted(path.name for path in mode_dir.glob("cam_*") if any((path / f"tracks_{v}.csv").exists() for v in variants))


def check_invariants(path: Path, mode: str, max_people: int = -1, layout: frozenset = frozenset()) -> dict:
    """Bất biến của bảng danh_tinh (src/cham_diem/bat_bien.py); `vi_pham` rỗng nghĩa là đạt.

    Hai track cùng global_id trong một frame của một camera là lỗi ở mọi chế độ. Một track mang nhiều global_id chỉ là lỗi
    ở ngoai_tuyen (chế độ trực tuyến được phép tách người nếu hai camera lệch nhau, nên chỉ đếm). Số người không
    được vượt số track cục bộ, và không vượt max_people khi max_people > 0.
    """
    rows = read_dict_rows(path)
    header_errors = check_header(path)
    duplicates = duplicate_ids_in_frame(rows)
    many = tracks_with_many_ids(rows)
    people = count_people(rows)
    local_tracks = len({(row["cam"], row["track_id"]) for row in rows})
    errors = list(header_errors) + duplicates
    if mode == "ngoai_tuyen":
        errors += many
    simultaneous = simultaneous_in_separated(rows, layout)
    if simultaneous:
        errors.append(f"{simultaneous} cặp (frame, ID chung) có mặt cùng lúc ở hai camera không chung khung nhìn")
    if people > local_tracks:
        errors.append(f"số người {people} vượt số track cục bộ {local_tracks}")
    if max_people > 0 and people > max_people:
        errors.append(f"số người {people} vượt giới hạn {max_people}")
    return {"so_nguoi": people, "so_track_cuc_bo": local_tracks, "trung_gid_trong_frame": len(duplicates),
            "track_nhieu_gid": len(many), "vi_pham": errors[:MAX_EXAMPLES], "so_vi_pham": len(errors), "dat": not errors,
            "cung_luc_khong_chung_khung": simultaneous,
            "dong_co_id_track_dai": long_track_coverage(rows)}


def score_mode(run_dir: Path, scene: Path, mode: str, max_people: int = -1) -> dict:
    """Chấm một chế độ: {"diem": {biến thể: {camera: thẻ điểm}}, "hai_camera": {...}, "bat_bien": {biến thể: {...}}}."""
    mode_dir = run_dir / mode
    variants = mode_variants(mode_dir)
    cameras = mode_cameras(mode_dir, variants)
    calibrations = scene_calibrations(scene, cameras)
    score, invariants = {}, {}
    for variant in variants:
        score[variant] = {}
        for camera in cameras:
            tracks_path = mode_dir / camera / f"tracks_{variant}.csv"
            if tracks_path.exists() and camera_video(scene / camera) is not None:
                height = video_size(camera_video(scene / camera))[1]
                score[variant][camera] = scorecard(run_dir / camera, calibrations[camera], height,
                                                   detections_path=run_dir / camera / "detections.csv", tracks_path=tracks_path)
        invariants[variant] = check_invariants(mode_dir / f"danh_tinh_{variant}.csv", mode, max_people, load_layout(scene))
    result = {"che_do": mode, "diem": score, "bat_bien": invariants}
    if len(cameras) >= 2 and all(calibrations[camera] is not None for camera in cameras):
        grounds = {camera: calibrations[camera]["ground"] for camera in cameras}
        heights = {camera: video_size(camera_video(scene / camera))[1] for camera in cameras}
        result["hai_camera"] = cross_camera_check(run_dir, grounds, heights, variants, "tracks.csv", ids_dir=mode_dir)
    return result


def print_mode(result: dict) -> None:
    """In kết quả của score_mode cùng kiểu với chế độ gốc."""
    for variant, cameras in result["diem"].items():
        for camera, values in cameras.items():
            print(f"{variant}/{camera}", "  ".join(f"{k}={v}" for k, v in values.items()))
    for variant, values in result.get("hai_camera", {}).items():
        print(f"hai_camera/{variant}", "  ".join(f"{k}={v}" for k, v in values.items()))
    for variant, values in result["bat_bien"].items():
        shown = {k: values[k] for k in ("so_nguoi", "so_track_cuc_bo", "trung_gid_trong_frame", "track_nhieu_gid", "dat")}
        shown.update({k: values[k] for k in ("cung_luc_khong_chung_khung", "dong_co_id_track_dai") if k in values})
        print(f"bat_bien/{variant}", "  ".join(f"{k}={v}" for k, v in shown.items()))
        for message in values["vi_pham"]:
            print("  vi_pham:", message)


def main_mode(args: argparse.Namespace) -> None:
    """Chấm chế độ truc_tuyen / ngoai_tuyen và ghi <run>/<chế độ>/khong_dap_an.json."""
    mode_dir = args.run / args.che_do
    if not mode_dir.is_dir():
        raise SystemExit(f"Không có thư mục {mode_dir}: chạy chay.py với system.mode phù hợp trước")
    result = score_mode(args.run, args.scene, args.che_do, args.max_nguoi)
    print_mode(result)
    (mode_dir / "khong_dap_an.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    """Chấm một thư mục kết quả và ghi khong_dap_an.json."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="thư mục kết quả chay.py, ví dụ outputs/he_thong/<cảnh>")
    parser.add_argument("--scene", type=Path, required=True, help="thư mục cảnh, ví dụ data/canh/<cảnh>")
    parser.add_argument("--che-do", choices=MODES, default="goc", help="goc: kết quả gốc (tracks_linked.csv); hoặc chế độ gán ID chung")
    parser.add_argument("--max-nguoi", type=int, default=-1, help="giới hạn số người để kiểm bất biến (−1 = bỏ qua)")
    args = parser.parse_args()
    if args.che_do != "goc":
        main_mode(args)
        return
    result = score_scene(args.run, args.scene)
    for camera, values in result.items():
        print(camera, "  ".join(f"{k}={v}" for k, v in values.items()))
    cross = score_cross_camera(args.run, args.scene)
    for variant, values in cross.items():
        print(f"hai_camera/{variant}", "  ".join(f"{k}={v}" for k, v in values.items()))
    if cross:
        result["hai_camera"] = cross
    (args.run / "khong_dap_an.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
