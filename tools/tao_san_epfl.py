"""Đổi file hiệu chỉnh camera của EPFL thành homography sàn A → B cho hệ thống (homography.json).

Cách dùng:
    python -m tools.tao_san_epfl --calib data/goc/epfl_lab4p/calibration-4p.txt \
        --cam-a 0 --cam-b 1 --scene data/canh/epfl_lab4p_c0_c1 [--explain outputs/explain/homography_epfl.png]

File của EPFL cho mỗi camera một ma trận G "ảnh → bản đồ sàn nhìn từ trên xuống":
    [X, Y, W]ᵀ = G · [x, y, 1]ᵀ
Điểm chân ở ảnh A → bản đồ sàn bằng G_A, rồi bản đồ sàn → ảnh B bằng nghịch đảo G_B:
    H_AB = G_B⁻¹ · G_A
Không cần click tay như tools/chon_diem_san.py, vì EPFL đã đo sẵn.
Ảnh --explain vẽ cùng một lưới ô vuông trên sàn lên cả hai camera (cùng màu = cùng điểm sàn):
nếu ma trận đúng thì lưới nằm phẳng trên sàn và các điểm cùng màu là cùng một chỗ.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.san.camera_epfl import floor_to_floor, read_ground_homographies, to_video_pixels
from src.san.phep_chieu import project
from src.chung.video import camera_video, first_frame, video_size


def draw_grid(frame: np.ndarray, g: np.ndarray, floor_points: np.ndarray, colors) -> np.ndarray:
    """Chiếu các điểm lưới sàn vào ảnh bằng G⁻¹ rồi vẽ chấm màu."""
    canvas = frame.copy()
    for (x, y), color in zip(project(np.linalg.inv(g), floor_points), colors):
        if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
            cv2.circle(canvas, (int(x), int(y)), 4, color, -1)
    return canvas


def explain(scene: Path, g_a: np.ndarray, g_b: np.ndarray, out: Path, top_view) -> None:
    """Vẽ cùng một lưới sàn (trong vùng top_view = x0, y0, rộng, cao) lên frame đầu của hai camera."""
    x0, y0, width, height = top_view
    xs, ys = np.meshgrid(np.linspace(x0, x0 + width, 10), np.linspace(y0, y0 + height, 10))
    floor_points = np.stack([xs.ravel(), ys.ravel()], axis=1)
    hues = np.linspace(0, 170, len(floor_points)).astype(np.uint8)
    colors = [tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]) for h in hues]
    left = draw_grid(first_frame(camera_video(scene / "cam_a")), g_a, floor_points, colors)
    right = draw_grid(first_frame(camera_video(scene / "cam_b")), g_b, floor_points, colors)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.resize(cv2.hconcat([left, right]), None, fx=2, fy=2))


def main() -> None:
    """Đọc file EPFL, ghi homography.json vào thư mục cảnh."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calib", type=Path, required=True)
    parser.add_argument("--cam-a", type=int, required=True)
    parser.add_argument("--cam-b", type=int, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--calib-size", type=int, nargs=2, metavar=("RONG", "CAO"),
                        help="cỡ ảnh lúc hiệu chỉnh nếu khác cỡ video (bộ 4 người: không cần)")
    parser.add_argument("--top-view", type=float, nargs=4, default=(0, 0, 360, 360), metavar=("X0", "Y0", "RONG", "CAO"),
                        help="vùng bản đồ sàn để vẽ lưới minh họa (mặc định 0 0 360 360)")
    parser.add_argument("--explain", type=Path)
    args = parser.parse_args()
    homographies = read_ground_homographies(args.calib)
    size = video_size(camera_video(args.scene / "cam_a"))
    g_a = to_video_pixels(homographies[args.cam_a], args.calib_size, size)
    g_b = to_video_pixels(homographies[args.cam_b], args.calib_size, size)
    data = {"H_ab": floor_to_floor(g_a, g_b).tolist(),
            "nguon": f"{args.calib.name}, camera {args.cam_a} → camera {args.cam_b} (H_AB = G_B⁻¹ · G_A)"}
    (args.scene / "homography.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    calibration = args.calib.resolve()
    root = Path(__file__).resolve().parents[1]
    info = {"hieu_chinh": calibration.relative_to(root).as_posix() if calibration.is_relative_to(root) else str(calibration),
            "cam_a": args.cam_a, "cam_b": args.cam_b}
    (args.scene / "camera.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Đã ghi {args.scene / 'homography.json'} và camera.json (file hiệu chỉnh, số camera)")
    if args.explain:
        explain(args.scene, g_a, g_b, args.explain, args.top_view)
        print(f"Đã ghi {args.explain}")


if __name__ == "__main__":
    main()
