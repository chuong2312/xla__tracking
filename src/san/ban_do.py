"""Bản đồ sàn: đổi vị trí chân người trong ảnh thành vị trí trên mặt sàn.

Mỗi camera nhìn sàn từ một góc khác nhau nên cùng một người có toạ độ ảnh khác nhau ở hai camera.
Nhưng trên mặt sàn (nhìn từ trên xuống) thì họ đứng đúng một chỗ. "Bản đồ sàn" là ma trận G cỡ 3×3
của từng camera (do EPFL đo sẵn trong file hiệu chỉnh) để đổi điểm trong ảnh sang điểm trên sàn.

Vì sao chỉ chiếu điểm CHÂN: phép đổi chỉ đúng cho điểm nằm trên mặt sàn. Đầu hay tay ở cao hơn sàn
sẽ bị đổi sai chỗ. Với điểm chân (x + w/2, y + h) của hộp (x, y, w, h):
    [u, v, t]ᵀ = G · (x + w/2, y + h, 1)ᵀ,   p = (u / t, v / t)      (đơn vị của file hiệu chỉnh)
    mét = p × mét_mỗi_đơn_vị
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.san import phep_chieu
from src.san.camera_epfl import read_calibration

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class FloorMap:
    """Ma trận ảnh → sàn của từng camera, kèm hệ số đổi đơn vị sang mét."""

    to_floor: Mapping[str, np.ndarray]
    metres_per_unit: float

    @property
    def cameras(self) -> list[str]:
        """Tên các camera có bản đồ sàn, xếp theo thứ tự chữ cái."""
        return sorted(self.to_floor)

    def project(self, camera: str, points) -> np.ndarray:
        """Chiếu N điểm ảnh của `camera` xuống sàn; trả về mảng N×2 (đơn vị của file hiệu chỉnh)."""
        return phep_chieu.project(self.to_floor[camera], points)

    def to_metres(self, camera: str, points) -> np.ndarray:
        """Như `project` nhưng đổi sang mét: mét = project × metres_per_unit."""
        return self.project(camera, points) * self.metres_per_unit


def _read_camera_json(scene_dir: Path) -> dict | None:
    path = Path(scene_dir) / "camera.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_floor_map(scene_dir: Path, cameras: Sequence[str], cfg: Mapping) -> FloorMap | None:
    """Đọc bản đồ sàn của cảnh từ camera.json; trả về None (không báo lỗi) nếu thiếu thông tin.

    camera.json ghi đường dẫn file hiệu chỉnh (tính từ thư mục gốc của dự án, không phải thư mục
    đang đứng) và chỉ số camera EPFL của từng tên camera. Thiếu file, thiếu camera hay thiếu
    file hiệu chỉnh đều cho None để các bước sau chạy tiếp mà không dùng sàn.
    """
    info = _read_camera_json(scene_dir)
    if info is None or "hieu_chinh" not in info:
        return None
    if any(camera not in info for camera in cameras):
        return None
    calibration_path = ROOT / info["hieu_chinh"]
    if not calibration_path.exists():
        return None
    calibration = read_calibration(calibration_path)
    to_floor = {}
    for camera in cameras:
        ground = calibration.get(int(info[camera]), {}).get("ground")
        if ground is None:
            return None
        to_floor[camera] = ground
    metres = float(info.get("met_moi_don_vi", cfg["epfl_metres_per_unit"]))
    return FloorMap(to_floor=to_floor, metres_per_unit=metres)
