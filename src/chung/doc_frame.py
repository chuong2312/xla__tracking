"""Đọc đúng từng frame của video, kể cả khi nhảy tới frame bất kỳ (không dùng tua của bộ giải mã).

Vì sao: `cap.set(CAP_PROP_POS_FRAMES, n)` trên mp4/avi có thể rơi lệch vài frame (nhảy tới khung chính gần nhất),
làm box đáp án gán nhầm frame. Ở đây chỉ đọc tuần tự: tiến thì bỏ qua frame bằng `grab()` (không giải mã ra ảnh),
lùi thì mở lại từ đầu rồi đọc tuần tự tới frame cần. Có nhớ vài frame gần nhất để xem lại không phải đọc lại.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

CACHE_SIZE = 8  # số frame gần nhất được nhớ


class FrameReader:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._cap: cv2.VideoCapture | None = None
        self._next = 0   # chỉ số frame mà cap.read() kế tiếp sẽ trả về
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.reopen_count = 0
        self._open()

    def _open(self) -> None:
        if self._cap is not None:
            self._cap.release()
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            raise ValueError(f"Không mở được video: {self.path}")
        self._next = 0
        self.reopen_count += 1

    def read(self, index: int) -> np.ndarray:
        """Ảnh BGR của frame `index` (đếm từ 0); lỗi nếu video không đủ dài."""
        if index < 0:
            raise ValueError(f"Chỉ số frame âm: {index}")
        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index].copy()
        if index < self._next:
            self._open()
        while self._next < index:
            if not self._cap.grab():
                raise ValueError(f"Video {self.path} không có frame {index}")
            self._next += 1
        ok, frame = self._cap.read()
        if not ok:
            raise ValueError(f"Video {self.path} không có frame {index}")
        self._next += 1
        self._cache[index] = frame
        while len(self._cache) > CACHE_SIZE:
            self._cache.popitem(last=False)
        return frame.copy()

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
