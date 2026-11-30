"""Test đọc file hiệu chỉnh EPFL và tính homography sàn A → B."""
import json

import numpy as np

from src.san.phep_chieu import project
from src.san.camera_epfl import floor_to_floor, read_ground_homographies, scene_calibrations

CALIB = """# Camera 0
#
# Ground plane homography
2 0 10
0 2 20
0 0 1

# Head plane homography
1 0 0
0 1 0
0 0 1

# Camera 1
# Ground plane homography
1 0 -5
0 1 5
0 0 1
"""


def test_reads_only_ground_plane_of_each_camera(tmp_path):
    path = tmp_path / "calib.txt"
    path.write_text(CALIB, encoding="utf-8")
    result = read_ground_homographies(path)
    assert sorted(result) == [0, 1]
    assert result[0][0, 2] == 10 and result[1][1, 2] == 5


def test_scene_calibrations_reads_listed_cameras_and_gives_none_otherwise(tmp_path):
    calib = tmp_path / "calib.txt"
    calib.write_text(CALIB, encoding="utf-8")
    assert scene_calibrations(tmp_path, ["cam_a", "cam_b"]) == {"cam_a": None, "cam_b": None}
    info = {"hieu_chinh": str(calib), "cam_a": 0, "cam_c": 1}  # đường dẫn tuyệt đối thì ROOT / đường dẫn giữ nguyên nó
    (tmp_path / "camera.json").write_text(json.dumps(info), encoding="utf-8")
    result = scene_calibrations(tmp_path, ["cam_a", "cam_b", "cam_c"])
    assert result["cam_a"]["ground"][0, 2] == 10
    assert result["cam_b"] is None
    assert result["cam_c"]["ground"][1, 2] == 5


def test_point_maps_to_same_floor_position_in_both_cameras():
    g_a = np.array([[2, 0, 10], [0, 2, 20], [0, 0, 1]], dtype=float)
    g_b = np.array([[1, 0, -5], [0, 1, 5], [0, 0, 1]], dtype=float)
    h_ab = floor_to_floor(g_a, g_b)
    point_a = np.array([[7.0, 3.0]])
    point_b = project(h_ab, point_a)
    assert np.allclose(project(g_a, point_a), project(g_b, point_b))
