"""Chẩn đoán độ bền: đo "bão ID" theo từng giây trên video thật (QĐ-45, docs/22_do_ben.md).

Cách dùng:
    python -m tools.chan_doan_do_ben --scene hanh_lang_tu_quay [--cameras cam_a,cam_b] [--max-frames N]
    python -m tools.chan_doan_do_ben --scene meva_truong_hoc --so-voi outputs/moc_truoc_khi_sua/do_ben/meva_truong_hoc
    python -m tools.chan_doan_do_ben --scene hanh_lang_tu_quay --tu-giay 26 --den-giay 37

Chạy ĐÚNG pipeline thật (CameraProcessor, từng frame) cho từng camera; không đổi thuật toán. Đo thêm theo frame:
tỉ lệ foreground, tỉ lệ foreground sát cạnh tường/cột, hệ số sáng từng kênh B/G/R so với ảnh nền trung vị (lấy mẫu
rải đều cả video), độ rung giữa hai frame, độ lệch của bộ ổn định hình. Ghi vào --out/<camera>/: frames.csv,
detections.csv, tracks.csv, do_ben.png (biểu đồ theo thời gian) và do_ben.json (lược đồ ở docs/22_do_ben.md).
--so-voi: thư mục do_ben của mốc (hoặc thư mục kết quả chay.py): thêm "dong_y_luc_yen" (calm_agreement).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np

from src.chung.cau_hinh import DEFAULT_CONFIG, load_config
from src.chung.tep_csv import DETECTION_HEADER, TRACK_HEADER, read_dict_rows, write_csv
from src.chung.video import iter_video
from src.cham_diem import do_ben as metric
from src.he_thong.canh import discover, select_cameras
from src.he_thong.mot_camera import CameraProcessor
from src.tim_nguoi.on_dinh_hinh import Stabilizer, corner_shift

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_EVERY = 25   # frame lấy mẫu để dựng ảnh nền trung vị
SMALL_WIDTH = 320   # đo sáng và rung trên ảnh thu nhỏ về chiều rộng này (nhanh hơn, đủ cho số trung vị)
EDGE_DILATE = 5     # "sát cạnh" = trong vòng nửa ô này quanh cạnh Canny của ảnh nền
FRAME_FIELDS = ("frame", "fg", "fg_sat_canh", "he_so_B", "he_so_G", "he_so_R", "rung_px", "lech_on_dinh_px", "n_det", "n_track")


def resolve_scene(name: str) -> Path:
    """Tên cảnh (trong data/canh) hoặc đường dẫn thư mục cảnh."""
    path = Path(name)
    return path if path.is_dir() else ROOT / "data/canh" / name


def small(image: np.ndarray) -> np.ndarray:
    """Thu ảnh về chiều rộng SMALL_WIDTH (giữ tỉ lệ)."""
    scale = SMALL_WIDTH / image.shape[1]
    return cv2.resize(image, (SMALL_WIDTH, max(1, round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)


def build_background(video: Path, limit: int | None) -> np.ndarray:
    """Ảnh nền thu nhỏ = trung vị các frame rải đều (không lấy frame đầu vì có cảnh có người đứng sẵn)."""
    samples = [small(frame) for index, frame in iter_video(video) if index % SAMPLE_EVERY == 0 and (limit is None or index < limit)]
    return np.median(np.stack(samples), axis=0).astype(np.uint8)


def brightness_gains(image: np.ndarray, background: np.ndarray) -> list[float]:
    """Hệ số sáng B, G, R: trung vị (ảnh / nền) trên các pixel nền đủ sáng (> 10)."""
    valid = background.mean(axis=2) > 10
    return [float(np.median(image[..., c][valid].astype(np.float32) / background[..., c][valid])) if valid.any() else math.nan
            for c in range(3)]


def global_shake(previous: np.ndarray | None, gray: np.ndarray) -> float:
    """Độ rung giữa hai frame liền nhau (pixel ở ảnh thu nhỏ, nhân lại về cỡ gốc): dời lớn nhất của 4 góc."""
    if previous is None:
        return math.nan
    points = cv2.goodFeaturesToTrack(previous, 300, 0.01, 8)
    if points is None:
        return math.nan
    moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None, winSize=(15, 15), maxLevel=3)
    good = status.ravel() == 1
    if good.sum() < 10:
        return math.nan
    matrix, _ = cv2.estimateAffinePartial2D(points[good], moved[good], method=cv2.RANSAC, ransacReprojThreshold=1.0)
    return math.nan if matrix is None else corner_shift(matrix, gray.shape[1], gray.shape[0])


def measure_camera(video: Path, camera: str, config: dict, max_frames: int | None) -> dict:
    """Chạy CameraProcessor và đo từng frame; trả về {fps, frames, detections, tracks}."""
    background = build_background(video, max_frames)
    edges = cv2.dilate(cv2.Canny(cv2.cvtColor(background, cv2.COLOR_BGR2GRAY), 50, 150), np.ones((EDGE_DILATE,) * 2, np.uint8)) > 0
    processor = CameraProcessor(video, camera, config)
    stabilizer = Stabilizer(config["stabilization"]) if config["stabilization"]["enabled"] else None
    frames, dets, tracks, previous = [], [], [], None
    while max_frames is None or len(frames) < max_frames:
        result = processor.step()
        if result is None:
            break
        image = small(result.image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask = cv2.resize(processor.last_foreground, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        scale = result.image.shape[1] / SMALL_WIDTH
        gains = brightness_gains(image, background)
        if stabilizer is not None:
            stabilizer.apply(result.image)
        lech = corner_shift(stabilizer.matrix, *result.image.shape[1::-1]) if stabilizer is not None else 0.0
        frames.append((result.frame, float(mask.mean()), float((mask & edges).sum()) / max(1, int(mask.sum())), *gains,
                       global_shake(previous, gray) * scale, lech, len(result.detections), len(result.tracks)))
        dets += [(result.frame, *d) for d in result.detections]
        tracks += [(result.frame, t.track_id, t.state, *t.box, t.n_points) for t in result.tracks]
        previous = gray
    return {"fps": processor.fps, "frames": frames, "detections": dets, "tracks": tracks}


def col(frames: list, name: str) -> list[float]:
    """Cột `name` của danh sách dòng frame."""
    return [row[FRAME_FIELDS.index(name)] for row in frames]


def window_mean(values: list[float], fps: float, start: int | None, end: int | None) -> float | None:
    """Trung bình giá trị theo giây trong [start, end] (giây, gồm cả hai đầu); None nếu không đặt cửa sổ."""
    if start is None and end is None:
        return None
    seconds = metric.per_second(values, fps, "mean")
    chosen = [v for s, v in enumerate(seconds) if (start is None or s >= start) and (end is None or s <= end) and not math.isnan(v)]
    return float(np.mean(chosen)) if chosen else None


def read_dets(path: Path) -> dict[int, list]:
    """detections.csv → {frame: [(x, y, w, h), ...]}."""
    by_frame: dict[int, list] = {}
    for row in read_dict_rows(path):
        by_frame.setdefault(int(row["frame"]), []).append(tuple(int(row[k]) for k in "xywh"))
    return by_frame


def compare_with(reference: Path, camera: str, run: dict, windows: list, fps: float, raw_ids: int) -> dict | None:
    """Mục "so_voi": đồng ý lúc yên so với mốc, chênh fg lúc yên và chênh số ID thô; None nếu mốc thiếu detections.csv."""
    base_path = reference / camera / "detections.csv"
    if not base_path.exists():
        return None
    base_windows = windows
    base_json = reference / camera / "do_ben.json"
    if base_json.exists():
        base_windows = [tuple(w) for w in json.loads(base_json.read_text(encoding="utf-8"))["cua_so_bao"]]
    calm = metric.calm_frames(len(run["frames"]), fps, sorted(set(windows) | set(base_windows)))
    new_dets = {}
    for row in run["detections"]:
        new_dets.setdefault(row[0], []).append(tuple(row[1:5]))
    result = {"dong_y_luc_yen": round(metric.calm_agreement(read_dets(base_path), new_dets, calm), 4), "so_frame_yen": len(calm)}
    base_tracks = reference / camera / "tracks.csv"
    if base_tracks.exists():
        result["chenh_so_id_tho"] = raw_ids - len({r["track_id"] for r in read_dict_rows(base_tracks)})
    base_frames = reference / camera / "frames.csv"
    if base_frames.exists() and calm:
        base_fg = {int(r["frame"]): float(r["fg"]) for r in read_dict_rows(base_frames)}
        diffs = [run["frames"][f][1] - base_fg[f] for f in calm if f in base_fg and f < len(run["frames"])]
        result["chenh_fg_luc_yen"] = round(float(np.mean(diffs)), 5) if diffs else None
    return result


def summarize(run: dict, scene: str, camera: str, args: argparse.Namespace, reference: Path | None) -> dict:
    """Gom số đo thành do_ben.json của một camera."""
    fps, frames = run["fps"], run["frames"]
    fg = metric.per_second(col(frames, "fg"), fps, "mean")
    windows = metric.burst_windows(fg)
    raw_ids = len({row[1] for row in run["tracks"]})
    gains = {c: [v for v in col(frames, f"he_so_{c}") if not math.isnan(v)] or [math.nan] for c in "BGR"}
    new_all = metric.new_ids_per_second(run["tracks"], fps)
    new_confirmed = metric.new_ids_per_second(run["tracks"], fps, confirmed_only=True)
    shake = [v for v in col(frames, "rung_px") if not math.isnan(v)]
    fg_valid = [v for v in fg if not math.isnan(v)]
    summary = {
        "canh": scene, "camera": camera, "fps": fps, "so_frame": len(frames),
        "cua_so_do": [args.tu_giay, args.den_giay] if (args.tu_giay is not None or args.den_giay is not None) else None,
        "fg_p99_giay": round(float(np.percentile(fg_valid, 99)), 4) if fg_valid else None,
        "fg_tb_cua_so": window_mean(col(frames, "fg"), fps, args.tu_giay, args.den_giay),
        "so_giay_bao": sum(e - s + 1 for s, e in windows), "cua_so_bao": [list(w) for w in windows],
        "id_moi_max_giay": max(new_all.values(), default=0), "id_xac_nhan_moi_max_giay": max(new_confirmed.values(), default=0),
        "so_id_tho": raw_ids, "so_id_xac_nhan": len({r[1] for r in run["tracks"] if r[2] in metric.ACTIVE_STATES}),
        "he_so_sang_min": {c: round(min(v), 4) for c, v in gains.items()},
        "he_so_sang_max": {c: round(max(v), 4) for c, v in gains.items()},
        "rung_px_max": round(max(shake), 3) if shake else None,
        "lech_on_dinh_px_max": round(max(col(frames, "lech_on_dinh_px")), 3) if frames else None,
        "so_voi": compare_with(reference, camera, run, windows, fps, raw_ids) if reference else None,
    }
    return summary


def plot(run: dict, out: Path, title: str) -> None:
    """do_ben.png: % foreground, hệ số sáng B/G/R, ID mới mỗi giây, theo giây."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fps = run["fps"]
    figure, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(metric.per_second(col(run["frames"], "fg"), fps, "mean"), color="k")
    axes[0].axhline(metric.BURST_FG, color="r", ls="--", lw=0.8)
    axes[0].set_ylabel("tỉ lệ foreground")
    for name, color in (("B", "b"), ("G", "g"), ("R", "r")):
        axes[1].plot(metric.per_second(col(run["frames"], f"he_so_{name}"), fps, "mean"), color=color, label=name)
    axes[1].set_ylabel("hệ số sáng so với nền")
    axes[1].legend()
    for confirmed, label in ((False, "mọi ID"), (True, "ID đã xác nhận")):
        counts = metric.new_ids_per_second(run["tracks"], fps, confirmed_only=confirmed)
        seconds = range(int((len(run["frames"]) - 1) // fps) + 1)
        axes[2].plot(list(seconds), [counts.get(s, 0) for s in seconds], label=label)
    axes[2].set_ylabel("ID mới mỗi giây")
    axes[2].set_xlabel("giây")
    axes[2].legend()
    axes[0].set_title(title)
    figure.tight_layout()
    figure.savefig(out, dpi=100)
    plt.close(figure)


def write_outputs(run: dict, summary: dict, out: Path, title: str) -> None:
    """Ghi frames.csv, detections.csv, tracks.csv, do_ben.png, do_ben.json."""
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "frames.csv", FRAME_FIELDS, run["frames"])
    write_csv(out / "detections.csv", DETECTION_HEADER, [(*row, row[3] * row[4]) for row in run["detections"]])
    write_csv(out / "tracks.csv", TRACK_HEADER, run["tracks"])
    plot(run, out / "do_ben.png", title)
    (out / "do_ben.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    """Đo từng camera của cảnh và ghi kết quả."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True, help="tên cảnh trong data/canh hoặc đường dẫn")
    parser.add_argument("--cameras", help="ví dụ cam_a,cam_b")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--tu-giay", type=int, help="chỉ báo cáo trung bình fg từ giây này")
    parser.add_argument("--den-giay", type=int, help="... đến giây này (gồm cả giây đó)")
    parser.add_argument("--so-voi", type=Path, help="thư mục do_ben của mốc hoặc thư mục kết quả chay.py")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    scene_dir = resolve_scene(args.scene)
    scene = select_cameras(discover(scene_dir), args.cameras.split(",") if args.cameras else None)
    out_root = args.out or ROOT / "outputs/do_ben" / scene_dir.name
    config = load_config(args.config)
    for camera in scene.cameras:
        run = measure_camera(scene.videos[camera], camera, copy.deepcopy(config), args.max_frames)
        summary = summarize(run, scene_dir.name, camera, args, args.so_voi)
        write_outputs(run, summary, out_root / camera, f"{scene_dir.name}/{camera}")
        print(camera, json.dumps({k: v for k, v in summary.items() if k not in ("cua_so_bao",)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    main()
