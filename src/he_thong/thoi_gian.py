"""Đo thời gian từng bước của một lượt chay.py và ghi <out>/thoi_gian.json.

Thời gian chạy đổi theo máy và theo lần chạy, nên để RIÊNG trong thoi_gian.json: mọi file kết quả khác (CSV,
danh_tinh.json, summary.json) phải giống hệt nhau giữa hai lần chạy cùng code, cùng config (so bằng
`python -m tools.so_khop_moc --tat-ca`, công cụ này bỏ qua thoi_gian.json).
Việc đo nằm ở đây, ngoài code thuật toán: một sink được bọc trong TimedSink, một bước được bọc trong `timed`.
"""
from __future__ import annotations

import json
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path


class TimedSink:
    """Bọc một sink (src/he_thong/dong_bo.FrameSink) và cộng dồn số giây nó chạy; kết quả của sink không đổi."""

    def __init__(self, sink):
        self.sink = sink
        self.seconds = 0.0

    def on_frame(self, frame: int, results) -> None:
        """Chuyển frame cho sink bên trong, cộng thời gian."""
        start = time.perf_counter()
        self.sink.on_frame(frame, results)
        self.seconds += time.perf_counter() - start

    def close(self) -> None:
        """Đóng sink bên trong (ghi file cuối lượt), cộng thời gian."""
        start = time.perf_counter()
        self.sink.close()
        self.seconds += time.perf_counter() - start


@contextmanager
def timed(seconds: dict[str, float], step: str) -> Iterator[None]:
    """Cộng số giây của khối lệnh `with timed(seconds, "bước"):` vào seconds["bước"]."""
    start = time.perf_counter()
    try:
        yield
    finally:
        seconds[step] = seconds.get(step, 0.0) + time.perf_counter() - start


def write_timing(out_dir: Path, frames: int, seconds: Mapping[str, float]) -> Path:
    """Ghi thoi_gian.json = {"so_frame", "giay": {bước: giây}, "tong_giay"}; giây làm tròn 0,01."""
    data = {
        "so_frame": int(frames),
        "giay": {step: round(value, 2) for step, value in seconds.items()},
        "tong_giay": round(sum(seconds.values()), 2),
    }
    path = Path(out_dir) / "thoi_gian.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
