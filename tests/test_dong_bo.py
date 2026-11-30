"""Test chạy cùng nhịp nhiều camera (src/he_thong/dong_bo.py).

Phần đầu chỉ dùng con số: "camera giả" trả FrameResult không có ảnh (image=None), để kiểm tra thứ tự
gọi, camera hết video trước và giới hạn số frame. Test cuối chạy video thật (EPFL 4 người): chạy hai
camera cùng nhịp phải cho đúng từng byte kết quả của mỗi camera chạy riêng.
"""
import copy

import pytest

from du_lieu_that import CONFIG
from src.chung.video import camera_video
from src.he_thong.dong_bo import run_lockstep
from src.he_thong.ghi_ket_qua import CameraCsvSink
from src.he_thong.mot_camera import CameraProcessor, FrameResult, process_camera


class FakeProcessor:
    """Camera giả có `n_frames` frame; ghi tên mình vào `calls` mỗi lần step() được gọi."""

    def __init__(self, camera, n_frames, calls):
        self.camera = camera
        self.n_frames = n_frames
        self.calls = calls
        self.done = 0

    def step(self):
        self.calls.append(self.camera)
        if self.done >= self.n_frames:
            return None
        result = FrameResult(self.camera, self.done, None, ((self.done, 0, 1, 1, 1),), ())
        self.done += 1
        return result


class RecordingSink:
    """Sink ghi lại (frame, tên camera, frame của từng kết quả) và số lần close()."""

    def __init__(self):
        self.frames = []
        self.closed = 0

    def on_frame(self, frame, results):
        self.frames.append((frame, [(camera, result.frame) for camera, result in results.items()]))

    def close(self):
        self.closed += 1


def fakes(lengths, calls):
    """Các camera giả theo {tên: số frame}, giữ nguyên thứ tự khai báo (cố ý không theo tên)."""
    return {camera: FakeProcessor(camera, n, calls) for camera, n in lengths.items()}


def test_cameras_step_in_name_order_every_frame():
    """Mỗi frame gọi cam_a trước cam_b dù khai báo ngược; sink thấy đủ hai camera ở cùng frame t."""
    calls = []
    sink = RecordingSink()
    count = run_lockstep(fakes({"cam_b": 3, "cam_a": 3}, calls), [sink])
    assert count == 3
    assert calls == ["cam_a", "cam_b"] * 4   # lượt thứ 4: cả hai báo hết video
    assert sink.frames == [(t, [("cam_a", t), ("cam_b", t)]) for t in range(3)]
    assert sink.closed == 1


def test_camera_that_ends_early_is_dropped_others_continue():
    """cam_a có 2 frame, cam_b có 4: từ frame 2 chỉ còn cam_b, và cam_a không bị gọi lại sau khi hết."""
    calls = []
    sink = RecordingSink()
    count = run_lockstep(fakes({"cam_a": 2, "cam_b": 4}, calls), [sink])
    assert count == 4
    assert calls.count("cam_a") == 3
    assert sink.frames == [(0, [("cam_a", 0), ("cam_b", 0)]), (1, [("cam_a", 1), ("cam_b", 1)]),
                           (2, [("cam_b", 2)]), (3, [("cam_b", 3)])]


def test_max_frames_stops_every_camera():
    """max_frames = 3: mỗi camera chỉ bước đúng 3 lần; max_frames = 0: không bước lần nào, sink vẫn được đóng."""
    calls = []
    sink = RecordingSink()
    assert run_lockstep(fakes({"cam_a": 10, "cam_b": 10}, calls), [sink], max_frames=3) == 3
    assert calls == ["cam_a", "cam_b"] * 3
    empty_calls = []
    empty_sink = RecordingSink()
    assert run_lockstep(fakes({"cam_a": 10}, empty_calls), [empty_sink], max_frames=0) == 0
    assert empty_calls == []
    assert empty_sink.frames == []
    assert empty_sink.closed == 1


def test_sinks_are_closed_when_a_camera_fails():
    """Camera lỗi giữa chừng: lỗi được báo ra ngoài, nhưng sink vẫn được đóng (file không bị ghi dở)."""

    class Broken:
        def step(self):
            raise RuntimeError("camera hỏng")

    sink = RecordingSink()
    with pytest.raises(RuntimeError):
        run_lockstep({"cam_a": Broken()}, [sink])
    assert sink.closed == 1


def test_lockstep_equals_each_camera_alone_on_real_video(lab4p, tmp_path):
    """200 frame đầu của hai camera EPFL: chạy cùng nhịp cho tracks.csv, detections.csv giống từng byte
    với khi chạy riêng từng camera (hai camera không dùng chung trạng thái nào)."""
    config = copy.deepcopy(CONFIG)
    config["detection"]["height_model"]["enabled"] = False   # bỏ lượt ước lượng chiều cao cho test nhanh
    cameras = ("cam_a", "cam_b")
    out_dirs = {camera: tmp_path / "cung_nhip" / camera for camera in cameras}
    processors = {camera: CameraProcessor(camera_video(lab4p / camera), camera, config) for camera in cameras}
    csv_sink = CameraCsvSink(out_dirs)
    assert run_lockstep(processors, [csv_sink], max_frames=200) == 200
    for camera in cameras:
        alone = process_camera(camera_video(lab4p / camera), camera, tmp_path / "rieng" / camera, config, max_frames=200)
        assert csv_sink.rows[camera]
        assert csv_sink.rows[camera] == alone.rows
        for name in ("tracks.csv", "detections.csv"):
            assert (out_dirs[camera] / name).read_bytes() == (tmp_path / "rieng" / camera / name).read_bytes()
