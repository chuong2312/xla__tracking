"""Kiểm tra các điều "luôn phải đúng" (bất biến) của bảng danh tính, không cần đáp án.

Bảng danh tính là CSV với các cột IDENTITY_HEADER: mỗi dòng là một track ở một frame của một camera, kèm
global_id (−1 nghĩa là chưa được gán) và vị trí chân trên sàn tính bằng mét. Hai điều phải đúng:
- trong cùng một frame và cùng một camera, hai track khác nhau không được mang cùng một global_id
  (một người không thể xuất hiện hai lần trong một ảnh);
- một track (cam, track_id) không được mang nhiều hơn một global_id (đã gán tên thì giữ tên).
Các hàm nhận danh sách dict (mỗi giá trị là chuỗi, như csv.DictReader) và trả về danh sách mô tả lỗi
bằng tiếng Việt; danh sách rỗng nghĩa là đúng.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from src.chung.tep_csv import IDENTITY_HEADER  # noqa: F401  (giữ tên cũ cho nơi đang import từ đây)


def _assigned(rows: Iterable[Mapping[str, str]]):
    """Các dòng đã có global_id (≥ 0)."""
    return (row for row in rows if int(row["global_id"]) >= 0)


def duplicate_ids_in_frame(rows: Iterable[Mapping[str, str]]) -> list[str]:
    """Mô tả mọi (frame, camera) có hai track_id khác nhau cùng mang một global_id ≥ 0."""
    tracks: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for row in _assigned(rows):
        tracks[(row["frame"], row["cam"], row["global_id"])].add(row["track_id"])
    return [f"frame {frame}, {cam}: global_id {gid} dùng cho các track {', '.join(sorted(ids, key=int))}"
            for (frame, cam, gid), ids in sorted(tracks.items(), key=lambda item: (int(item[0][0]), item[0][1], int(item[0][2])))
            if len(ids) > 1]


def tracks_with_many_ids(rows: Iterable[Mapping[str, str]]) -> list[str]:
    """Mô tả mọi (camera, track_id) mang nhiều hơn một global_id ≥ 0."""
    ids: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in _assigned(rows):
        ids[(row["cam"], row["track_id"])].add(row["global_id"])
    return [f"{cam} track {track}: có các global_id {', '.join(sorted(gids, key=int))}"
            for (cam, track), gids in sorted(ids.items(), key=lambda item: (item[0][0], int(item[0][1])))
            if len(gids) > 1]


def count_people(rows: Iterable[Mapping[str, str]]) -> int:
    """Số người khác nhau = số global_id ≥ 0 khác nhau."""
    return len({row["global_id"] for row in _assigned(rows)})


def check_header(path: str | Path, expected: Sequence[str] = IDENTITY_HEADER) -> list[str]:
    """Báo lỗi nếu dòng tiêu đề của file CSV không đúng bằng `expected` (đúng thứ tự)."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        header = next(csv.reader(stream), None)
    if header is None:
        return [f"{path}: file rỗng, thiếu dòng tiêu đề"]
    if tuple(header) != tuple(expected):
        return [f"{path}: tiêu đề {tuple(header)} khác mong đợi {tuple(expected)}"]
    return []
