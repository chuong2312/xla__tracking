"""Đọc, kiểm tra và ghi file đáp án (ground truth) của bài bám người.

File đáp án có các cột `frame,gt_id,x,y,w,h,occluded,keyframe` (QĐ-15):
- occluded: 0 là không bị che, 1 là che một phần, 2 là che nặng (XLA 3.3);
- keyframe: 1 là box gán tay, 0 là box do máy nội suy.
File định dạng cũ (`frame,gt_id,x,y,w,h`) vẫn đọc được: occluded = 0, keyframe = 1.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path

Box = tuple[int, int, int, int]
GtRow = tuple[int, int, int, int, int, int, int, int]
GT_HEADER = ("frame", "gt_id", "x", "y", "w", "h", "occluded", "keyframe")
OCCLUSION_LEVELS = 3


def read_gt(path: str | Path) -> list[GtRow]:
    """Đọc file đáp án; thiếu cột occluded thì coi là 0, thiếu cột keyframe thì coi là 1."""
    rows: list[GtRow] = []
    with Path(path).open(newline="", encoding="utf-8") as stream:
        for record in csv.DictReader(stream):
            occluded = int(record.get("occluded") or 0)
            keyframe = int(record.get("keyframe") or 1)
            box = tuple(int(record[key]) for key in ("x", "y", "w", "h"))
            rows.append((int(record["frame"]), int(record["gt_id"]), *box, occluded, keyframe))
    return rows


def validate_gt(rows: list[GtRow], width: int, height: int) -> list[str]:
    """Trả về danh sách cảnh báo: box ra ngoài khung, ID bị hở frame, giá trị cột lạ."""
    warnings: list[str] = []
    frames_by_id: dict[int, list[int]] = defaultdict(list)
    for frame, pid, x, y, w, h, occluded, keyframe in rows:
        frames_by_id[pid].append(frame)
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > width or y + h > height:
            warnings.append(f"Box ngoài khung hoặc suy biến: frame={frame}, gt_id={pid}, box={(x, y, w, h)}")
        if occluded not in (0, 1, 2):
            warnings.append(f"occluded phải là 0, 1 hoặc 2: frame={frame}, gt_id={pid}, giá trị={occluded}")
        if keyframe not in (0, 1):
            warnings.append(f"keyframe phải là 0 hoặc 1: frame={frame}, gt_id={pid}, giá trị={keyframe}")
    for pid, frames in frames_by_id.items():
        unique = sorted(set(frames))
        if any(b - a > 1 for a, b in zip(unique, unique[1:])):
            warnings.append(f"gt_id={pid} có lỗ hổng frame")
    return warnings


def interpolate_annotations(
    keyframes: Mapping[int, Mapping[int, Box]],
    occlusion: Mapping[int, Mapping[int, int]] | None = None,
) -> list[GtRow]:
    """Tạo đáp án cho mọi frame từ các keyframe gán tay.

    Chỉ nội suy giữa hai keyframe liên tiếp có nhãn của chính ID đó. Nếu một
    ID chỉ có một keyframe thì chỉ ghi đúng frame đó.
    """
    occlusion = occlusion or {}
    rows: set[GtRow] = set()
    ids = sorted({pid for labels in keyframes.values() for pid in labels})
    for pid in ids:
        marks = sorted((frame, labels[pid]) for frame, labels in keyframes.items() if pid in labels)
        levels = {frame: occlusion.get(frame, {}).get(pid, 0) for frame, _ in marks}
        if len(marks) == 1:
            frame, box = marks[0]
            rows.add((frame, pid, *box, levels[frame], 1))
        for (f0, b0), (f1, b1) in zip(marks, marks[1:]):
            rows.update(_segment_rows(pid, (f0, b0, levels[f0]), (f1, b1, levels[f1])))
    return sorted(rows)


def _segment_rows(pid: int, start: tuple[int, Box, int], end: tuple[int, Box, int]) -> list[GtRow]:
    """Nội suy tuyến tính một đoạn giữa hai keyframe liên tiếp của cùng một ID.

    Với t = (f − f0) / (f1 − f0):  box(f) = box(f0) + t · (box(f1) − box(f0)), rồi làm tròn.
    Frame nội suy lấy mức che lớn hơn của hai đầu đoạn, vì không biết chính xác
    lúc nào người bắt đầu bị che; chọn "che nhiều hơn" thì an toàn hơn khi chấm điểm.
    """
    f0, b0, occ0 = start
    f1, b1, occ1 = end
    rows: list[GtRow] = []
    for frame in range(f0, f1 + 1):
        t = (frame - f0) / (f1 - f0)
        box = tuple(round(a + (b - a) * t) for a, b in zip(b0, b1))
        if frame == f0:
            level, is_key = occ0, 1
        elif frame == f1:
            level, is_key = occ1, 1
        else:
            level, is_key = max(occ0, occ1), 0
        rows.append((frame, pid, *box, level, is_key))
    return rows


def write_gt(path: str | Path, rows: list[GtRow]) -> None:
    """Ghi file đáp án theo định dạng có cột occluded và keyframe."""
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(GT_HEADER)
        writer.writerows(rows)


def cycle_occlusion(level: int) -> int:
    """Đổi mức che theo vòng 0 → 1 → 2 → 0."""
    return (level + 1) % OCCLUSION_LEVELS
