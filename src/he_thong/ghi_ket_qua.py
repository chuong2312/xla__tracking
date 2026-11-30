"""Các sink ghi kết quả từng frame ra đĩa (tách khỏi thuật toán tìm người và bám người).

- CameraCsvSink: ghi cam_x/tracks.csv và cam_x/detections.csv ngay trong lúc chạy (cùng tiêu đề, cùng
  thứ tự dòng như trước), đồng thời giữ các dòng track trong bộ nhớ cho bước nối tracklet dùng tiếp.
- DebugVideoSink: vẽ khung track lên ảnh gốc (src/hien_thi/ve_track.py) và ghi cam_x/debug.mp4.
Sink không giữ lại ảnh của frame (FrameResult.image): giữ cả video trong bộ nhớ sẽ tràn RAM.
"""
from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import cv2

from src.chung.tep_csv import DETECTION_HEADER, TRACK_HEADER
from src.hien_thi.ve_track import draw_tracks

if TYPE_CHECKING:
    from src.he_thong.dong_bo import FrameSink
    from src.he_thong.mot_camera import CameraProcessor, FrameResult



class CameraCsvSink:
    """Ghi tracks.csv, detections.csv của từng camera; `rows[camera]` = các dòng track đã ghi."""

    def __init__(self, out_dirs: Mapping[str, Path]):
        """`out_dirs`: tên camera → thư mục kết quả của camera đó (tạo nếu chưa có)."""
        self.tracks_csv = {camera: Path(folder) / "tracks.csv" for camera, folder in out_dirs.items()}
        self.detections_csv = {camera: Path(folder) / "detections.csv" for camera, folder in out_dirs.items()}
        self.rows: dict[str, list[tuple]] = {camera: [] for camera in out_dirs}
        self._files = []
        self._track_writers = {}
        self._detection_writers = {}
        for camera, folder in out_dirs.items():
            Path(folder).mkdir(parents=True, exist_ok=True)
            self._track_writers[camera] = self._open(self.tracks_csv[camera], TRACK_HEADER)
            self._detection_writers[camera] = self._open(self.detections_csv[camera], DETECTION_HEADER)

    def _open(self, path: Path, header: list[str]):
        """Mở một file CSV (UTF-8, để chạy được cả trên Windows) và ghi dòng tiêu đề."""
        stream = path.open("w", newline="", encoding="utf-8")
        self._files.append(stream)
        writer = csv.writer(stream)
        writer.writerow(header)
        return writer

    def on_frame(self, frame: int, results: Mapping[str, FrameResult]) -> None:
        """Ghi detection rồi track của frame này; dòng track = (frame, id, trạng thái, x, y, w, h, số điểm LK)."""
        for camera, result in results.items():
            self._detection_writers[camera].writerows([(result.frame, *detection) for detection in result.detections])
            rows = [(result.frame, track.track_id, track.state, *track.box, track.n_points) for track in result.tracks]
            self._track_writers[camera].writerows(rows)
            self.rows[camera].extend(rows)

    def close(self) -> None:
        """Đóng mọi file CSV."""
        for stream in self._files:
            stream.close()


class DebugVideoSink:
    """Ghi cam_x/debug.mp4: frame gốc kèm khung track theo màu trạng thái."""

    def __init__(self, out_dirs: Mapping[str, Path], fps: Mapping[str, float], sizes: Mapping[str, tuple[int, int]]):
        """`fps`, `sizes`: số frame/giây và cỡ (rộng, cao) video gốc của từng camera."""
        self._writers = {}
        for camera, folder in out_dirs.items():
            Path(folder).mkdir(parents=True, exist_ok=True)
            path = str(Path(folder) / "debug.mp4")
            self._writers[camera] = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps[camera], sizes[camera])

    def on_frame(self, frame: int, results: Mapping[str, FrameResult]) -> None:
        """Vẽ và ghi ngay một frame cho mỗi camera; không giữ ảnh lại."""
        for camera, result in results.items():
            self._writers[camera].write(draw_tracks(result.image, result.tracks))

    def close(self) -> None:
        """Đóng mọi file video."""
        for writer in self._writers.values():
            writer.release()


def output_sinks(out_dirs: Mapping[str, Path], processors: Mapping[str, CameraProcessor],
                 debug_video: bool) -> tuple[CameraCsvSink, list[FrameSink]]:
    """Các sink của một lượt chạy: luôn có CSV, thêm video debug nếu `debug_video`; trả cả sink CSV để lấy `rows`."""
    csv_sink = CameraCsvSink(out_dirs)
    sinks: list[FrameSink] = [csv_sink]
    if debug_video:
        fps = {camera: processor.fps for camera, processor in processors.items()}
        sizes = {camera: processor.image_size for camera, processor in processors.items()}
        sinks.append(DebugVideoSink(out_dirs, fps, sizes))
    return csv_sink, sinks
