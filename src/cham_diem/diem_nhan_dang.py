"""Chấm nhận dạng lại giữa các camera: độ đúng theo cặp đáp án, rank-1, ma trận nhầm lẫn.

Tên camera là tham số (mặc định cam_a, cam_b); cột của gt_reid.csv vẫn là cam_a_id, cam_b_id.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from src.chung.tep_csv import int_field, read_csv_rows


def reid_metrics(global_ids_csv: str | Path, gt_reid_csv: str | Path, cam_a: str = "cam_a", cam_b: str = "cam_b") -> dict[str, int | float | str]:
    """So sánh global ID hai track cục bộ trong từng cặp GT; thiếu/-1 là sai, total là số cặp GT."""
    mapping = _global_id_map(global_ids_csv)
    pairs = _gt_pairs(gt_reid_csv)
    correct = 0
    for row in pairs:
        a = mapping.get((cam_a, int_field(row, "cam_a_id", str(gt_reid_csv))))
        b = mapping.get((cam_b, int_field(row, "cam_b_id", str(gt_reid_csv))))
        if a is not None and b is not None and a != -1 and a == b:
            correct += 1
    total = len(pairs)
    return {"correct": correct, "total": total, "accuracy": correct / total if total else 0.0, "accuracy_str": f"{correct}/{total}"}


def rank1(scores_csv: str | Path, gt_reid_csv: str | Path, method: str) -> dict[str, int | float | str]:
    """Tính top-1 accuracy: mỗi cam_a_track chọn ứng viên có score cao nhất của method."""
    rows = read_csv_rows(scores_csv, ("cam_a_track", "cam_b_track", "method", "score"))
    pairs = _gt_pairs(gt_reid_csv)
    scores = []
    for row in rows:
        if row["method"] != method:
            continue
        try:
            score = float(row["score"])
        except ValueError as exc:
            raise ValueError(f"score không hợp lệ: {row['score']!r}") from exc
        scores.append((row["cam_a_track"], row["cam_b_track"], score))
    best: dict[str, tuple[str, float]] = {}
    for a, b, score in scores:
        if a not in best or score > best[a][1]:
            best[a] = (b, score)
    expected = {str(int_field(row, "cam_a_id", str(gt_reid_csv))): str(int_field(row, "cam_b_id", str(gt_reid_csv))) for row in pairs}
    correct = sum(a in best and best[a][0] == b for a, b in expected.items())
    total = len(expected)
    return {"correct": correct, "total": total, "accuracy": correct / total if total else 0.0, "accuracy_str": f"{correct}/{total}"}


def confusion_matrix(global_ids_csv: str | Path, gt_reid_csv: str | Path, cam_a: str = "cam_a", cam_b: str = "cam_b") -> dict[str, dict[str, int]]:
    """Ma trận đếm GT person theo predicted global_id; '-1' là không ghép hoặc thiếu ID."""
    mapping = _global_id_map(global_ids_csv)
    matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in _gt_pairs(gt_reid_csv):
        person = row["person"]
        for cam, key in ((cam_a, "cam_a_id"), (cam_b, "cam_b_id")):
            track = int_field(row, key, "gt_reid")
            predicted = mapping.get((cam, track), -1)
            matrix[person][str(predicted)] += 1
    return {person: dict(counts) for person, counts in matrix.items()}


def _global_id_map(path: str | Path) -> dict[tuple[str, int], int]:
    rows = read_csv_rows(path, ("cam", "track_id", "global_id"))
    mapping = {}
    for row in rows:
        key = (row["cam"], int_field(row, "track_id", str(path)))
        value = int_field(row, "global_id", str(path))
        if key in mapping and mapping[key] != value:
            raise ValueError(f"Global ID bị khai báo trùng khác nhau: {key}")
        mapping[key] = value
    return mapping


def _gt_pairs(path: str | Path) -> list[dict[str, str]]:
    return read_csv_rows(path, ("person", "cam_a_id", "cam_b_id"))
