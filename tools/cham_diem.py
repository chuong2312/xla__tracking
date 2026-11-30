"""Chấm điểm từ dòng lệnh: phát hiện (det), bám (track) hoặc nhận dạng lại (reid).

Cách dùng:
    python -m tools.cham_diem det <detections.csv> <gt_tracking.csv> [--iou-thr 0.5]
    python -m tools.cham_diem track <tracks.csv> <gt_tracking.csv> [--iou-thr 0.5]
    python -m tools.cham_diem reid <global_ids.csv> <gt_reid.csv> [--scores <csv> --method <tên>]
"""
from __future__ import annotations

import argparse
from typing import Any

from src.cham_diem.diem_bam import tracking_metrics
from src.cham_diem.diem_nhan_dang import confusion_matrix, rank1, reid_metrics
from src.cham_diem.diem_phat_hien import detection_pr
from src.cham_diem.mota_idf1 import mot_metrics


def print_table(title: str, values: dict[str, Any]) -> None:
    """In một bảng hai cột: tên chỉ số | giá trị."""
    print(title)
    width = max((len(key) for key in values), default=5)
    for key, value in values.items():
        print(f"{key:<{width}} | {value}")


def build_parser() -> argparse.ArgumentParser:
    """Khai báo ba lệnh con det, track, reid."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    det = sub.add_parser("det")
    det.add_argument("detections")
    det.add_argument("gt")
    det.add_argument("--iou-thr", type=float)
    track = sub.add_parser("track")
    track.add_argument("tracks")
    track.add_argument("gt")
    track.add_argument("--iou-thr", type=float)
    reid = sub.add_parser("reid")
    reid.add_argument("global_ids")
    reid.add_argument("gt_reid")
    reid.add_argument("--scores")
    reid.add_argument("--method")
    return parser


def main() -> None:
    """Chạy lệnh con được chọn và in kết quả dạng bảng."""
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "det":
        print_table("Detection metrics", detection_pr(args.detections, args.gt, args.iou_thr))
    elif args.command == "track":
        print_table("Tracking metrics", tracking_metrics(args.tracks, args.gt, args.iou_thr))
        print_table("MOT metrics (MOTA, MOTP, IDF1)", mot_metrics(args.tracks, args.gt, args.iou_thr))
    else:
        print_table("Re-ID metrics", reid_metrics(args.global_ids, args.gt_reid))
        print_table("Confusion matrix", confusion_matrix(args.global_ids, args.gt_reid))
        if args.scores:
            if not args.method:
                parser.error("--scores cần --method")
            print_table(f"Rank-1 ({args.method})", rank1(args.scores, args.gt_reid, args.method))


if __name__ == "__main__":
    main()
