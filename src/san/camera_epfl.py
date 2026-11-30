"""Đọc file hiệu chỉnh camera của EPFL (calibration-4p.txt) và đổi thành ma trận sàn giữa hai camera."""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

MARKERS = {"# Ground plane homography": ("ground", 3), "# Head plane homography": ("head", 3),
           "# Head plane height in camera view": ("head_line", 1)}


def _numbers_after(lines: list[str], index: int, count: int) -> list[list[float]]:
    """`count` dòng số đầu tiên sau dòng `index` (bỏ dòng trống và dòng chú thích)."""
    rows = [line for line in lines[index + 1:] if line and not line.startswith("#")]
    return [[float(v) for v in line.split()] for line in rows[:count]]


def read_calibration(path: Path) -> dict[int, dict]:
    """Đọc file hiệu chỉnh EPFL: mỗi camera có
    - "ground": ma trận 3×3 ảnh → bản đồ sàn (mặt sàn);
    - "head": ma trận 3×3 ảnh → bản đồ sàn của mặt phẳng ngang cao 1,75 m (ngang đầu người), hoặc None;
    - "head_line": khi không có "head", EPFL cho độ cao (% chiều cao ảnh, tính từ trên) của đường mà
      mặt phẳng đầu thu lại thành (camera đặt gần ngang đầu người), ngược lại None.
    """
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    result: dict[int, dict] = {}
    camera = None
    for index, line in enumerate(lines):
        if line.startswith("# Camera"):
            camera = int(line.split()[-1])
            result[camera] = {"ground": None, "head": None, "head_line": None}
        elif line in MARKERS and camera is not None:
            key, count = MARKERS[line]
            rows = _numbers_after(lines, index, count)
            result[camera][key] = rows[0][0] if key == "head_line" else np.asarray(rows, dtype=np.float64)
    return result


def read_ground_homographies(path: Path) -> dict[int, np.ndarray]:
    """Ma trận mặt sàn (ảnh → bản đồ sàn) của từng camera trong file EPFL."""
    return {camera: data["ground"] for camera, data in read_calibration(path).items()}


def to_video_pixels(g: np.ndarray, calib_size, video_size) -> np.ndarray:
    """Đổi G (ảnh → bản đồ sàn) từ tọa độ ảnh lúc hiệu chỉnh sang tọa độ ảnh của video.

    x_video = S · x_hiệu_chỉnh với S = diag(rộng_video / rộng_hc, cao_video / cao_hc, 1), nên
    G_video = G · S⁻¹. Dùng khi file hiệu chỉnh được làm trên ảnh cỡ khác video.
    """
    if calib_size is None:
        return g
    s = np.diag([video_size[0] / calib_size[0], video_size[1] / calib_size[1], 1.0])
    return g @ np.linalg.inv(s)


def floor_to_floor(g_a: np.ndarray, g_b: np.ndarray) -> np.ndarray:
    """H_AB = G_B⁻¹ · G_A, chuẩn hóa để phần tử cuối bằng 1."""
    h = np.linalg.inv(g_b) @ g_a
    return h / h[2, 2]


def scene_calibrations(scene_dir: Path, cameras: Sequence[str]) -> dict[str, dict | None]:
    """Hiệu chỉnh EPFL của từng camera theo camera.json của cảnh.

    camera.json có "hieu_chinh" (đường dẫn file hiệu chỉnh, tính từ thư mục gốc repo) và, cho mỗi camera,
    số thứ tự camera trong file đó ("cam_a": 0, ...). Camera không được liệt kê, hoặc cảnh không có
    camera.json, thì nhận None.
    """
    info_path = Path(scene_dir) / "camera.json"
    if not info_path.exists():
        return {camera: None for camera in cameras}
    info = json.loads(info_path.read_text(encoding="utf-8"))
    calibration = read_calibration(ROOT / info["hieu_chinh"])
    return {camera: calibration[info[camera]] if camera in info else None for camera in cameras}
