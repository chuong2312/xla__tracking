"""Chấm bộ phát hiện người: precision và recall so với đáp án (XLA 3.3)."""
from __future__ import annotations

from pathlib import Path

from src.chung.tep_csv import int_field, read_csv_rows
from src.cham_diem.ghep_hop import default_iou_threshold, load_boxes, match_boxes, validate_threshold


def detection_pr(det_csv: str | Path, gt_csv: str | Path, iou_thr: float | None = None) -> dict[str, float | int]:
    """Tính precision=TP/(TP+FP), recall=TP/(TP+FN); Hungarian ghép riêng từng frame có GT.

    Detection ở frame không có hàng GT bị bỏ qua theo hợp đồng chỉ chấm frame có GT.
    Nếu file đáp án có cột occluded và keyframe (QĐ-15) thì chỉ chấm frame gán tay
    và không có box bị che nặng (XLA 3.3), xem `scored_frames`.
    Ghép được tính khi IoU lớn hơn hoặc bằng ngưỡng.
    Mẫu số bằng 0 cho precision/recall được quy ước là 0.
    """
    threshold = default_iou_threshold() if iou_thr is None else validate_threshold(iou_thr)
    detections = load_boxes(det_csv, "det")
    ground_truth = load_boxes(gt_csv, "gt")
    allowed = scored_frames(gt_csv)
    tp = fp = fn = 0
    for frame, truths in ground_truth.items():
        if allowed is not None and frame not in allowed:
            continue
        found = detections.get(frame, [])
        matches = match_boxes(found, truths, threshold)
        tp += len(matches)
        fp += len(found) - len(matches)
        fn += len(truths) - len(matches)
    return {"precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0, "tp": tp, "fp": fp, "fn": fn}


def scored_frames(gt_csv: str | Path) -> set[int] | None:
    """Các frame được dùng để chấm precision/recall của detector (XLA 3.3).

    Một frame được chấm khi mọi box của nó đều gán tay (keyframe = 1) và không
    box nào bị che nặng (occluded = 2). Frame nội suy không được chấm vì box do
    máy đoán, không phải đáp án thật.
    Trả về None nếu file đáp án theo định dạng cũ (không có hai cột này): khi đó
    mọi frame có đáp án đều được chấm như trước.
    """
    rows = read_csv_rows(gt_csv, ("frame",))
    if not rows or "keyframe" not in rows[0] or "occluded" not in rows[0]:
        return None
    all_frames: set[int] = set()
    excluded: set[int] = set()
    for row in rows:
        frame = int_field(row, "frame", str(gt_csv))
        all_frames.add(frame)
        if int_field(row, "keyframe", str(gt_csv)) != 1 or int_field(row, "occluded", str(gt_csv)) == 2:
            excluded.add(frame)
    return all_frames - excluded
