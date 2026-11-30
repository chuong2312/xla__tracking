"""Luật tách của chế độ trực tuyến (chỉ biến thể sàn, QĐ-40): sửa lỗi gắn nhầm khi hai camera cùng thấy một người.

Cùng một người ở cùng một lúc thì chân nhìn từ hai camera phải rơi vào CÙNG một chỗ trên bản đồ sàn. Nếu hai track
(ở hai camera) đang cùng gắn với một người mà chân lệch nhau
    ‖p₁ − p₂‖ > split_distance_m     (mét)
liên tục split_frames frame, thì một trong hai đã bị gắn nhầm. Đếm theo từng cặp track:
- lệch xa: số đếm + 1;   khớp: số đếm về 0;
- frame mà một bên không có chân tin được: không tính, cũng không xóa số đếm (giữ nguyên);
- cặp không còn cùng gắn với người đó: quên số đếm.
Đủ split_frames thì báo cho bộ quản lý (src/danh_tinh/quan_ly.py), bộ quản lý nhả track được gắn SAU CÙNG của cặp.
Chỉ đếm và so ngưỡng, không học gì; hai ngưỡng ở section identity_online của config.yaml.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from itertools import combinations

import numpy as np

TrackKey = tuple[str, int]
Point = tuple[float, float]


class SplitRule:
    """Số frame lệch liên tiếp của từng cặp track đang cùng gắn một người; gọi `check` mỗi frame."""

    def __init__(self, online_cfg: Mapping):
        self.distance_m = float(online_cfg["split_distance_m"])
        self.frames = int(online_cfg["split_frames"])
        self._counts: dict[tuple, int] = {}

    def check(self, bound: Mapping[int, Mapping[str, int]], gid_of: Callable[[TrackKey], int | None],
              floor_of: Callable[[TrackKey], Point | None], split: Callable[[int, tuple], None]) -> None:
        """Đếm lệch cho mọi cặp track đang cùng gắn một người; cặp đủ split_frames frame thì gọi split(gid, cặp).

        `bound`: gid → {camera: track_id} đang gắn; `gid_of(track)`: gid track đang mang (đã có thể đổi vì một lần
        tách trước đó trong cùng frame); `floor_of(track)`: chân tin được ở frame này hoặc None. Người và cặp được duyệt
        theo thứ tự đã sắp, nên chạy lại ra đúng kết quả cũ.
        """
        counts: dict[tuple, int] = {}
        for gid in sorted(bound):
            for pair in combinations(sorted(bound[gid].items()), 2):
                if any(gid_of(track) != gid for track in pair):
                    continue
                key = (gid, *pair)
                counts[key] = self._count(key, floor_of(pair[0]), floor_of(pair[1]))
                if counts[key] >= self.frames:
                    split(gid, pair)
                    del counts[key]
        self._counts = counts

    def _count(self, key: tuple, first: Point | None, second: Point | None) -> int:
        """+1 khi lệch > split_distance_m, về 0 khi khớp, giữ nguyên khi một bên thiếu chân."""
        previous = self._counts.get(key, 0)
        if first is None or second is None:
            return previous
        apart = np.hypot(first[0] - second[0], first[1] - second[1]) > self.distance_m
        return previous + 1 if apart else 0
