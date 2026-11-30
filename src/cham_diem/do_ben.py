"""Thước đo "độ bền" của hệ thống khi video bị nhiễu toàn cục (QĐ-45, docs/22_do_ben.md).

Vì sao cần: trên video tự quay, camera đổi cân bằng trắng / phơi sáng làm MOG2 coi gần hết khung là foreground
trong vài giây, tracker sinh hàng trăm ID ("bão ID"). Các số chấm không đáp án (QĐ-34) chỉ cho một con số cả
video, không thấy được bão. Các hàm dưới đây (chỉ nhận con số, không đọc ảnh) cắt theo từng giây để thấy bão.

Các ngưỡng là định nghĩa của thước đo nên đặt hằng có tên ở đây, không đưa vào config (không ai chỉnh thước cho đẹp số).
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence

from src.chung.ghep_cap import assign, iou_cost
from src.chung.trang_thai import ACTIVE_STATES

BURST_FG = 0.2   # tỉ lệ foreground (0–1) của một giây vượt mức này thì giây đó là "giây bão"
CALM_IOU = 0.5   # IoU tối thiểu để coi một detection mốc đã được "tìm lại"
CALM_MARGIN_S = 1  # frame yên cách mọi cửa sổ bão ít nhất chừng này giây


def per_second(values: Sequence[float], fps: float, how: str = "mean") -> list[float]:
    """Gom dãy giá trị theo frame thành dãy theo giây: giây s gồm các frame i có floor(i / fps) = s.

    how = "mean" (trung bình) hoặc "max". NaN bị bỏ qua; giây không có giá trị hợp lệ cho NaN.
    """
    if how not in ("mean", "max"):
        raise ValueError("how phải là 'mean' hoặc 'max'")
    groups: dict[int, list[float]] = defaultdict(list)
    for index, value in enumerate(values):
        if not math.isnan(value):
            groups[int(index // fps)].append(float(value))
    count = int((len(values) - 1) // fps) + 1 if len(values) else 0
    result = []
    for second in range(count):
        group = groups.get(second)
        if not group:
            result.append(math.nan)
        else:
            result.append(max(group) if how == "max" else sum(group) / len(group))
    return result


def burst_windows(fg_share_per_second: Sequence[float], threshold: float = BURST_FG) -> list[tuple[int, int]]:
    """Các đoạn giây liên tiếp có foreground > ngưỡng, dạng (giây đầu, giây cuối), gồm cả hai đầu."""
    windows: list[tuple[int, int]] = []
    start = None
    for second, value in enumerate(fg_share_per_second):
        hot = (not math.isnan(value)) and value > threshold
        if hot and start is None:
            start = second
        if not hot and start is not None:
            windows.append((start, second - 1))
            start = None
    if start is not None:
        windows.append((start, len(fg_share_per_second) - 1))
    return windows


def new_ids_per_second(track_rows: Sequence[Sequence], fps: float, confirmed_only: bool = False) -> dict[int, int]:
    """Số ID mới sinh mỗi giây: {giây: số ID}, tính ở frame đầu tiên mỗi track_id xuất hiện.

    track_rows: các dòng (frame, track_id, state, ...). confirmed_only: chỉ tính dòng ở trạng thái
    confirmed/merged/static, nên frame đầu là lần đầu track được xác nhận (bỏ track tentative chưa thành).
    """
    first: dict[int, int] = {}
    for row in track_rows:
        frame, track_id, state = int(row[0]), int(row[1]), row[2]
        if confirmed_only and state not in ACTIVE_STATES:
            continue
        if track_id not in first or frame < first[track_id]:
            first[track_id] = frame
    counts: dict[int, int] = defaultdict(int)
    for frame in first.values():
        counts[int(frame // fps)] += 1
    return dict(counts)


def calm_frames(total_frames: int, fps: float, windows: Sequence[tuple[int, int]], margin_s: int = CALM_MARGIN_S) -> list[int]:
    """Các frame "yên": cách mọi cửa sổ bão (giây) ít nhất margin_s giây."""
    quiet = []
    for frame in range(total_frames):
        second = int(frame // fps)
        if all(second < start - margin_s or second > end + margin_s for start, end in windows):
            quiet.append(frame)
    return quiet


def calm_agreement(base_dets: Mapping[int, Sequence], new_dets: Mapping[int, Sequence],
                   calm: Sequence[int], iou: float = CALM_IOU) -> float:
    """Tỉ lệ detection của mốc được tìm lại (ghép Hungarian, IoU ≥ iou) ở các frame yên.

    = số cặp ghép được / số detection mốc ở các frame đó; không có detection mốc thì trả 1,0.
    Một thay đổi tốt phải giữ số này gần 1: nó chỉ được sửa lúc bão, không phá lúc yên.
    """
    total = matched = 0
    for frame in calm:
        base = list(base_dets.get(frame, ()))
        new = list(new_dets.get(frame, ()))
        total += len(base)
        if base and new:
            matched += len(assign(iou_cost(base, new, iou), 1.0 - iou))
    return matched / total if total else 1.0
