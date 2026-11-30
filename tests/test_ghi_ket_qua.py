"""Test ghi kết quả (src/he_thong/ghi_ket_qua.py, bao_cao.py) và đọc thư mục cảnh (canh.py).

Chỉ dùng con số và thư mục tạm (FrameResult không có ảnh), trừ test tìm camera dùng cảnh EPFL thật.
"""
import csv

import pytest
import yaml

from src.he_thong.bao_cao import write_run_config
from src.he_thong.canh import discover
from src.chung.tep_csv import DETECTION_HEADER, TRACK_HEADER
from src.he_thong.ghi_ket_qua import CameraCsvSink
from src.he_thong.mot_camera import FrameResult, TrackSnapshot


def read_rows(path):
    """Mọi dòng của một file CSV, kể cả dòng tiêu đề."""
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.reader(stream))


def test_csv_sink_writes_rows_in_order_and_keeps_them(tmp_path):
    """Hai frame, hai camera: mỗi camera có file riêng, đúng tiêu đề, đúng thứ tự dòng; `rows` giữ đúng các tuple đã ghi."""
    out_dirs = {"cam_a": tmp_path / "cam_a", "cam_b": tmp_path / "cam_b"}
    sink = CameraCsvSink(out_dirs)
    first = TrackSnapshot(1, "confirmed", (10, 20, 30, 90), 12)
    second = TrackSnapshot(2, "lost", (50, 5, 25, 80), 0)
    sink.on_frame(0, {"cam_a": FrameResult("cam_a", 0, None, ((10, 20, 30, 90, 2700),), (first, second)),
                      "cam_b": FrameResult("cam_b", 0, None, (), ())})
    sink.on_frame(1, {"cam_a": FrameResult("cam_a", 1, None, (), (first,))})
    sink.close()
    assert sink.rows["cam_a"] == [(0, 1, "confirmed", 10, 20, 30, 90, 12), (0, 2, "lost", 50, 5, 25, 80, 0),
                                  (1, 1, "confirmed", 10, 20, 30, 90, 12)]
    assert sink.rows["cam_b"] == []
    assert read_rows(out_dirs["cam_a"] / "tracks.csv") == [list(TRACK_HEADER)] + [[str(v) for v in row] for row in sink.rows["cam_a"]]
    assert read_rows(out_dirs["cam_a"] / "detections.csv") == [list(DETECTION_HEADER), ["0", "10", "20", "30", "90", "2700"]]
    assert read_rows(out_dirs["cam_b"] / "tracks.csv") == [list(TRACK_HEADER)]


def test_run_config_round_trips_with_vietnamese(tmp_path):
    """config.yaml ghi ra đọc lại đúng như cũ, chữ tiếng Việt giữ nguyên (không bị đổi thành mã \\u)."""
    config = {"detection": {"method": "mog2", "ghi_chu": "người đứng yên"}, "reid": {"match_threshold": 0.5}}
    path = write_run_config(tmp_path / "ket_qua", config)
    text = path.read_text(encoding="utf-8")
    assert "người đứng yên" in text
    assert yaml.safe_load(text) == config


def test_discover_finds_cameras_with_video(lab4p):
    """Cảnh EPFL camera 0 + 1: có cam_a, cam_b, theo đúng thứ tự tên."""
    scene = discover(lab4p)
    assert scene.cameras == ("cam_a", "cam_b")
    assert all(scene.videos[camera].exists() for camera in scene.cameras)


def test_discover_stops_when_no_camera_has_video(tmp_path):
    """Thư mục không có video: dừng kèm lời nhắc tiếng Việt."""
    with pytest.raises(SystemExit, match="Không thấy video"):
        discover(tmp_path)
