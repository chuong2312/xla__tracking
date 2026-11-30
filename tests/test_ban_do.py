"""Test bản đồ sàn trên cảnh thật epfl_lab4p_c0_c1 (thiếu dữ liệu thì fixture lab4p tự bỏ qua)."""
import json

import numpy as np

from du_lieu_that import CONFIG, ROOT
from src.san import phep_chieu
from src.san.ban_do import FloorMap, load_floor_map
from src.san.camera_epfl import read_calibration

CFG = CONFIG["floor_map"]
POINTS = [(180.0, 280.0), (100.0, 200.0), (260.0, 150.0), (50.0, 250.0)]


def test_tai_ban_do_hai_camera(lab4p):
    floor = load_floor_map(lab4p, ["cam_a", "cam_b"], CFG)
    assert isinstance(floor, FloorMap)
    assert floor.cameras == ["cam_a", "cam_b"]
    assert floor.metres_per_unit == 0.0185


def test_project_va_to_metres(lab4p):
    floor = load_floor_map(lab4p, ["cam_a", "cam_b"], CFG)
    calibration = read_calibration(ROOT / "data/goc/epfl_lab4p/calibration-4p.txt")
    for camera, index in (("cam_a", 0), ("cam_b", 1)):
        expected = phep_chieu.project(calibration[index]["ground"], POINTS)
        assert np.allclose(floor.project(camera, POINTS), expected)
        assert np.allclose(floor.to_metres(camera, POINTS), expected * 0.0185)


def test_nhat_quan_voi_homography_json(lab4p):
    floor = load_floor_map(lab4p, ["cam_a", "cam_b"], CFG)
    h_ab = phep_chieu.load(lab4p / "homography.json")["H_ab"]
    on_a = floor.project("cam_a", POINTS)
    on_b = floor.project("cam_b", phep_chieu.project(h_ab, POINTS))
    assert np.abs(on_a - on_b).max() < 5.0


def test_thieu_camera_json_thi_none(tmp_path):
    assert load_floor_map(tmp_path, ["cam_a"], CFG) is None


def test_camera_khong_co_trong_danh_sach_thi_none(lab4p, tmp_path):
    info = json.loads((lab4p / "camera.json").read_text(encoding="utf-8"))
    (tmp_path / "camera.json").write_text(json.dumps(info), encoding="utf-8")
    assert load_floor_map(tmp_path, ["cam_a", "cam_c"], CFG) is None
    assert load_floor_map(tmp_path, ["cam_a", "cam_b"], CFG) is not None


def test_met_moi_don_vi_trong_camera_json(lab4p, tmp_path):
    info = json.loads((lab4p / "camera.json").read_text(encoding="utf-8"))
    info["met_moi_don_vi"] = 0.02
    (tmp_path / "camera.json").write_text(json.dumps(info), encoding="utf-8")
    assert load_floor_map(tmp_path, ["cam_a"], CFG).metres_per_unit == 0.02
