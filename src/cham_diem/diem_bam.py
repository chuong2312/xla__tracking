"""Chấm bộ bám người: đổi tên (ID switch), đứt đoạn, độ thuần của track, mostly tracked."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.chung.cau_hinh import load_config
from src.cham_diem.ghep_hop import default_iou_threshold, load_boxes, match_boxes, validate_threshold


def _count_fragments(gt_states: dict[int, list[bool]]) -> int:
    """Đếm số lần một GT ID chuyển từ từng được ghép sang mất ghép rồi được ghép lại."""
    fragments = 0
    for states in gt_states.values():
        was_matched = False
        gap = False
        for visible in states:
            if visible:
                if was_matched and gap:
                    fragments += 1
                was_matched = True
                gap = False
            elif was_matched:
                gap = True
    return fragments


def tracking_metrics(tracks_csv: str | Path, gt_csv: str | Path, iou_thr: float | None = None, mostly_tracked_ratio: float | None = None) -> dict[str, int | float]:
    """Đánh giá track confirmed bằng ghép Hungarian theo frame và IoU >= ngưỡng.

    ID switch đếm lần một GT ID được ghép với track ID khác lần ghép thành công trước đó,
    kể cả khi giữa hai lần có frame mất ghép. Fragmentation đếm mỗi lần một GT ID chuyển
    từ trạng thái từng được ghép sang mất ghép rồi được ghép lại. Purity mỗi track là số
    lần ghép với GT ID chiếm đa số chia cho tổng quan sát confirmed của track trong frame
    có GT (quan sát không ghép cũng nằm ở mẫu số); purity_mean là trung bình không trọng số
    trên các track quan sát được. Mostly tracked là số GT ID được ghép ở ít nhất tỷ lệ
    `mostly_tracked_ratio` số frame GT của ID đó. Mẫu số rỗng cho tỷ lệ được quy ước là 0.
    """
    threshold = default_iou_threshold() if iou_thr is None else validate_threshold(iou_thr)
    ratio = default_mostly_tracked_ratio() if mostly_tracked_ratio is None else validate_ratio(mostly_tracked_ratio)
    tracked = load_boxes(tracks_csv, "track")
    truth = load_boxes(gt_csv, "gt")
    gt_ids = {entry["id"] for entries in truth.values() for entry in entries}
    track_ids = {entry["id"] for entries in tracked.values() for entry in entries}
    gt_total: Counter = Counter()
    gt_matched: Counter = Counter()
    gt_states: dict[int, list[bool]] = defaultdict(list)
    previous_match: dict[int, int] = {}
    switches = 0
    track_total: Counter = Counter()
    track_by_gt: dict[int, Counter[int]] = defaultdict(Counter)
    for frame, truths in sorted(truth.items()):
        detections = tracked.get(frame, [])
        matches = match_boxes(truths, detections, threshold)
        matched_gt = {i for i, _ in matches}
        mapping = {truths[i]["id"]: detections[j]["id"] for i, j in matches}
        for idx, gt in enumerate(truths):
            gid = gt["id"]
            gt_total[gid] += 1
            visible = idx in matched_gt
            gt_matched[gid] += int(visible)
            gt_states[gid].append(visible)
            if visible:
                tid = mapping[gid]
                if gid in previous_match and previous_match[gid] != tid:
                    switches += 1
                previous_match[gid] = tid
                track_by_gt[tid][gid] += 1
        for det in detections:
            track_total[det["id"]] += 1
    fragments = _count_fragments(gt_states)
    purity_values = [max(track_by_gt[tid].values(), default=0) / total for tid, total in track_total.items()]
    mostly = sum(gt_matched[gid] / total >= ratio for gid, total in gt_total.items() if total)
    return {"id_switches": switches, "fragmentations": fragments, "purity_mean": float(np.mean(purity_values)) if purity_values else 0.0,
            "mostly_tracked": mostly, "n_gt_ids": len(gt_ids), "n_track_ids": len(track_ids)}


def validate_ratio(value: float) -> float:
    if not 0 <= value <= 1:
        raise ValueError("mostly_tracked_ratio phải nằm trong [0, 1]")
    return float(value)


def default_mostly_tracked_ratio() -> float:
    """Đọc tỷ lệ mostly-tracked mặc định từ section metrics của config.yaml."""
    return validate_ratio(float(load_config()["metrics"]["mostly_tracked_ratio"]))
