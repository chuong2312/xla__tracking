"""Test độ phân giải xử lý (src/tim_nguoi/co_xu_ly.py, QĐ-42).

Phần đổi tọa độ chỉ dùng con số (box, ma trận đặt tay). Phần video dùng video thật hanh_lang cam_a
(tự bỏ qua khi máy thiếu dữ liệu).
"""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from du_lieu_that import CONFIG, ROOT
from src.chung.video import camera_video
from src.he_thong.mot_camera import CameraProcessor
from src.tim_nguoi.chieu_cao import HeightModel
from src.tim_nguoi.co_xu_ly import ProcessingSize, save_height_model
from src.tim_nguoi.on_dinh_hinh import Stabilizer

PROCESSING = {"max_width": 640, "interpolation": "area"}


def size(width, height, max_width=640):
    return ProcessingSize.from_config((width, height), {**PROCESSING, "max_width": max_width})


@pytest.mark.parametrize("native", [(360, 288), (640, 358), (640, 368)])
def test_small_videos_are_not_shrunk(native):
    processing = size(*native)
    assert processing.is_identity
    assert processing.scale == (1.0, 1.0)


def test_wide_video_is_halved():
    processing = size(1280, 720)
    assert processing.processed == (640, 360)
    assert processing.scale == (0.5, 0.5)


def test_max_width_zero_disables_shrinking():
    assert size(1280, 720, max_width=0).is_identity


def test_shrink_returns_same_object_when_identity():
    frame = np.zeros((4, 6, 3), np.uint8)
    assert size(6, 4).shrink(frame) is frame


def test_shrink_changes_shape():
    assert size(1280, 720).shrink(np.zeros((720, 1280, 3), np.uint8)).shape == (360, 640, 3)


def test_box_to_native_without_stabilizer():
    assert size(1280, 720).box_to_native((10, 20, 30, 40)) == (20, 40, 60, 80)


def test_box_to_native_identity_matches_old_paths():
    processing = size(360, 288)
    stabilizer = Stabilizer(CONFIG["stabilization"])
    stabilizer.matrix = np.float64([[1, 0, -12.4], [0, 1, 7.3]])
    assert processing.box_to_native((100, 80, 30, 60), stabilizer) == stabilizer.to_original((100, 80, 30, 60))
    assert processing.box_to_native((100, 80, 30, 60)) == (100, 80, 30, 60)


def test_box_to_native_rounds_once():
    """Tịnh tiến (−12,5; +7) rồi phóng ×2: làm tròn một lần cho (2·112,5 = 225), không lệch 2 px."""
    stabilizer = Stabilizer(CONFIG["stabilization"])
    stabilizer.matrix = np.float64([[1, 0, -12.5], [0, 1, 7.0]])
    x, y, w, h = size(1280, 720).box_to_native((100, 80, 30, 60), stabilizer)
    assert (x, y, w, h) == (225, 146, 60, 120)


def test_height_model_to_native_keeps_expected_height():
    processing = size(1280, 720)
    model = HeightModel(a=0.4, b=10.0, points=[(100.0, 50.0), (200.0, 90.0)], residual=0.05)
    native = processing.height_model_to_native(model)
    for foot_y in (100.0, 500.0, 700.0):
        assert native.expected(foot_y) == pytest.approx(model.expected(foot_y * 0.5) / 0.5)
    assert native.points == [(200.0, 100.0), (400.0, 180.0)]
    assert native.residual == model.residual


def test_height_model_identity_is_same_object():
    model = HeightModel(a=0.4, b=10.0, points=[], residual=0.0)
    assert size(360, 288).height_model_to_native(model) is model
    assert size(360, 288).height_model_to_native(None) is None


def test_json_has_scale_key_only_when_shrunk(tmp_path):
    model = HeightModel(a=0.4, b=10.0, points=[(1.0, 2.0)], residual=0.1)
    save_height_model(model, tmp_path / "a.json", size(360, 288))
    save_height_model(model, tmp_path / "b.json", size(1280, 720))
    assert "he_so_thu_nho" not in json.loads((tmp_path / "a.json").read_text(encoding="utf-8"))
    assert json.loads((tmp_path / "b.json").read_text(encoding="utf-8"))["he_so_thu_nho"] == [0.5, 0.5]


def test_real_video_boxes_stay_in_native_coordinates(tmp_path):
    """hanh_lang cam_a 1280×720: 60 frame đầu, mọi box ghi ra nằm trong khung gốc."""
    scene = ROOT / "data/canh/hanh_lang_tu_quay"
    video = camera_video(scene / "cam_a")
    if video is None:
        pytest.skip("Thiếu dữ liệu thật data/canh/hanh_lang_tu_quay (xem data/README.md)")
    config = copy.deepcopy(CONFIG)
    config["detection"]["height_model"]["frames"] = 30
    processor = CameraProcessor(video, "cam_a", config)
    assert processor.image_size == (1280, 720)
    assert processor.processing_scale == (0.5, 0.5)
    for _ in range(60):
        result = processor.step()
        assert result.image.shape == (720, 1280, 3)
        for x, y, w, h, area in result.detections:
            assert area == w * h
            assert -2 <= x and x + w <= 1282 and -2 <= y and y + h <= 722
        for track in result.tracks:
            x, y, w, h = track.box
            assert -2 <= x and x + w <= 1282 and -2 <= y and y + h <= 722
