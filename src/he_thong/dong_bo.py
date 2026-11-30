"""Cho mọi camera tiến CÙNG NHỊP, từng frame một (lockstep), rồi đưa kết quả cho các "sink".

Vì sao phải cùng nhịp: bước định danh trực tuyến (gán tên người dựa trên vị trí trên sàn ở cùng một
thời điểm) phải thấy kết quả frame t của TẤT CẢ camera rồi mới được sang frame t + 1. Cách cũ chạy hết
video camera này rồi mới tới camera kia nên không làm được việc đó.
Các camera vẫn độc lập (mỗi camera có bộ tìm người và bộ bám riêng), nên kết quả từng camera giống hệt
khi chạy riêng. Camera nào hết video trước thì bị bỏ ra, các camera còn lại chạy tiếp.
Sink là nơi nhận kết quả (ghi CSV, ghi video debug, sau này là bước định danh); tách sink ra để vòng
lặp không phải biết kết quả được dùng vào việc gì.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from src.he_thong.mot_camera import CameraProcessor, FrameResult


class FrameSink(Protocol):
    """Nơi nhận kết quả của mọi camera ở từng frame."""

    def on_frame(self, frame: int, results: Mapping[str, FrameResult]) -> None:
        """Kết quả frame `frame` của các camera còn chạy (tên camera → FrameResult)."""

    def close(self) -> None:
        """Hết video: đóng file, giải phóng tài nguyên."""


def run_lockstep(processors: Mapping[str, CameraProcessor], sinks: Sequence[FrameSink], max_frames: int | None = None) -> int:
    """Chạy frame t = 0, 1, 2, … trên mọi camera; trả về số frame đã chạy.

    Mỗi frame: gọi step() của từng camera còn chạy theo thứ tự tên camera (để kết quả lặp lại được),
    rồi đưa cả nhóm kết quả cho từng sink. Dừng khi đủ `max_frames` (None = không giới hạn) hoặc khi
    mọi camera hết video. Luôn gọi close() của mọi sink, kể cả khi có lỗi giữa chừng, để file không
    bị ghi dở.
    """
    running = {camera: processors[camera] for camera in sorted(processors)}
    frame = 0
    try:
        while running and (max_frames is None or frame < max_frames):
            results = step_all(running)
            if not results:
                break
            for sink in sinks:
                sink.on_frame(frame, results)
            frame += 1
    finally:
        for sink in sinks:
            sink.close()
    return frame


def step_all(running: dict[str, CameraProcessor]) -> dict[str, FrameResult]:
    """Một bước của mọi camera trong `running` (theo thứ tự có sẵn); camera hết video bị xóa khỏi `running`."""
    results = {}
    for camera in list(running):
        result = running[camera].step()
        if result is None:
            del running[camera]
        else:
            results[camera] = result
    return results
