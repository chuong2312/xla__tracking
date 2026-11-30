"""Bố trí camera của một cảnh: những cặp camera KHÔNG chung khung nhìn (QĐ-47).

Một người chỉ ở một chỗ tại một thời điểm. Nếu hai camera nhìn hai vùng không giao nhau thì người đó không thể xuất
hiện ở cả hai CÙNG LÚC: hai track ở hai camera ấy mà có mặt chung thời gian thì chắc chắn là hai người khác nhau
(cannot-link). Đây là mô tả cách đặt camera do người dùng khai, không phải đáp án và không học từ dữ liệu.

File `data/canh/<cảnh>/bo_tri_camera.json`:
    {"khong_chung_khung": [["cam_a", "cam_c"], ["cam_b", "cam_c"]]}
Không có file (hoặc thiếu khóa) thì không có ràng buộc nào, hành vi như cũ.
"""
from __future__ import annotations

import json
from collections.abc import Collection
from pathlib import Path

FILE_NAME = "bo_tri_camera.json"
KEY = "khong_chung_khung"

Layout = frozenset  # tập các frozenset({camera_x, camera_y}) không chung khung nhìn


def load_layout(scene_dir: str | Path) -> Layout:
    """Đọc các cặp camera không chung khung của cảnh; tập rỗng nếu thiếu file."""
    path = Path(scene_dir) / FILE_NAME
    if not path.exists():
        return frozenset()
    data = json.loads(path.read_text(encoding="utf-8"))
    return frozenset(frozenset(pair) for pair in data.get(KEY, []))


def separated(layout: Layout, camera_x: str, camera_y: str) -> bool:
    """Hai camera khác nhau và nằm trong danh sách không chung khung."""
    return camera_x != camera_y and frozenset((camera_x, camera_y)) in layout


def separated_from_any(layout: Layout, camera: str, others: Collection[str]) -> bool:
    """`camera` không chung khung với ít nhất một camera trong `others`."""
    return any(separated(layout, camera, other) for other in others)
