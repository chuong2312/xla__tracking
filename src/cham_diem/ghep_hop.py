"""Phần dùng chung của các bài chấm có đáp án: đọc box từ CSV và ghép box bằng IoU.

Cả chấm phát hiện, chấm bám, MOTA/IDF1 và chấm toàn hệ thống đều cần hai việc giống nhau:
đọc các box theo từng frame, rồi ghép box dự đoán với box đáp án (Hungarian trên chi phí 1 − IoU).
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.chung.cau_hinh import load_config
from src.chung.hop import iou
from src.chung.tep_csv import int_field, read_csv_rows
from src.chung.trang_thai import SCORED_TRACK_STATES


def _box(row: dict[str, str], source: str) -> tuple[float, float, float, float]:
    try:
        box = tuple(float(row[k]) for k in ("x", "y", "w", "h"))
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"Box không hợp lệ trong {source}: {row}") from exc
    if box[2] < 0 or box[3] < 0:
        raise ValueError(f"Box có kích thước âm trong {source}: {row}")
    return box  # type: ignore[return-value]


def load_boxes(path: str | Path, kind: str) -> dict[int, list[dict[str, Any]]]:
    """Đọc box theo frame; kind = "det" (phát hiện), "gt" (đáp án) hoặc "track" (chỉ lấy track đã xác nhận)."""
    required = ("frame", "x", "y", "w", "h") if kind == "det" else ("frame", "gt_id", "x", "y", "w", "h")
    if kind == "track":
        required = ("frame", "track_id", "state", "x", "y", "w", "h")
    rows = read_csv_rows(path, required)
    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        frame = int_field(row, "frame", str(path))
        if kind == "track" and row["state"] not in SCORED_TRACK_STATES:
            continue
        identity = None if kind == "det" else int_field(row, "track_id" if kind == "track" else "gt_id", str(path))
        by_frame[frame].append({"id": identity, "box": _box(row, str(path))})
    return by_frame


def match_boxes(left: list[dict[str, Any]], right: list[dict[str, Any]], threshold: float) -> list[tuple[int, int]]:
    """Hungarian matching với chi phí 1-IoU, bỏ cặp dưới ngưỡng."""
    if not left or not right:
        return []
    overlaps = np.array([[iou(a["box"], b["box"]) for b in right] for a in left], dtype=float)
    rows, cols = linear_sum_assignment(1.0 - overlaps)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if overlaps[i, j] >= threshold]


def validate_threshold(value: float) -> float:
    if not 0 <= value <= 1:
        raise ValueError("IoU threshold phải nằm trong [0, 1]")
    return float(value)


def default_iou_threshold() -> float:
    """Đọc ngưỡng IoU mặc định từ section metrics của config.yaml."""
    return validate_threshold(float(load_config()["metrics"]["iou_threshold"]))
