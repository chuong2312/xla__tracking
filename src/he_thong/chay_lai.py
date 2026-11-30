"""Chạy lại CHỈ bước ID chung từ kết quả bám người đã lưu (tracks.csv + video), không bám người lại.

Vì sao: bám người không đổi khi ta chỉnh bước ID chung, mà bám người mất 15–30 phút còn ID chung ngoại tuyến chỉ
mất vài phút. Hàm ở đây dựng lại đúng thứ mà chay.py có sau bước bám người:
- các dòng tracks.csv của từng camera (đúng thứ tự, đúng kiểu số như lúc ghi);
- mô hình chiều cao (height_model.json, đã ở tọa độ video GỐC), cỡ ảnh và fps của video;
- với chế độ trực tuyến: từng frame (ảnh gốc + các track của frame đó) đưa vào sink như lúc chạy thật.
Kết quả phải giống chạy đầy đủ từng byte (kiểm bằng tools/so_khop_moc.py).
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import count
from pathlib import Path

from src.chung.tep_csv import read_csv_rows
from src.chung.video import iter_video, video_fps, video_size
from src.he_thong.mot_camera import CameraResult, TrackSnapshot
from src.tim_nguoi import chieu_cao


@dataclass(frozen=True, eq=False)
class ReplayFrame:
    """Giống FrameResult nhưng chỉ có phần bước ID chung dùng: ảnh gốc và các track của frame."""

    image: object
    tracks: tuple[TrackSnapshot, ...]


def read_track_rows(path: Path) -> list[tuple]:
    """Đọc tracks.csv về các dòng (frame, track_id, state, x, y, w, h, n_points), kiểu số nguyên như lúc ghi."""
    columns = ("frame", "track_id", "state", "x", "y", "w", "h", "n_points")
    rows = read_csv_rows(path, columns)
    return [(int(r["frame"]), int(r["track_id"]), r["state"], *(int(r[k]) for k in columns[3:])) for r in rows]


def load_camera(run_dir: Path, camera: str, video: str | Path) -> tuple[CameraResult, object, float]:
    """(CameraResult, mô hình chiều cao hoặc None, fps) của một camera từ thư mục kết quả cũ."""
    folder = run_dir / camera
    rows = read_track_rows(folder / "tracks.csv")
    result = CameraResult(camera, video_fps(video), video_size(video), folder / "tracks.csv",
                          folder / "detections.csv", rows)
    model_path = folder / "height_model.json"
    heights = chieu_cao.load(model_path) if model_path.exists() else None
    return result, heights, result.fps


def replay_frames(videos: Mapping[str, str | Path], camera_rows: Mapping[str, Sequence[tuple]]):
    """Sinh (frame, {camera: ReplayFrame}) cho đến khi mọi video hết; camera hết video thì bị bỏ khỏi dict."""
    by_frame = {camera: defaultdict(list) for camera in camera_rows}
    for camera, rows in camera_rows.items():
        for frame, track_id, state, x, y, w, h, n_points in rows:
            by_frame[camera][frame].append(TrackSnapshot(track_id, state, (x, y, w, h), n_points))
    streams = {camera: iter_video(videos[camera]) for camera in sorted(camera_rows)}
    for frame in count():
        results = {}
        for camera in list(streams):
            item = next(streams[camera], None)
            if item is None:
                del streams[camera]
                continue
            results[camera] = ReplayFrame(item[1], tuple(by_frame[camera].get(frame, ())))
        if not results:
            return
        yield frame, results
