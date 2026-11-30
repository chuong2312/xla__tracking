"""Kiểm tra file đáp án (ground truth) và xuất video có vẽ box để xem bằng mắt.

Cách dùng:
    python -m tools.kiem_tra_dap_an --video <video> --gt <gt.csv> --out <video_kiem_tra.mp4> [--size RỘNG CAO]

Đọc được cả định dạng cũ (`frame,gt_id,x,y,w,h`) lẫn định dạng mới có thêm
`occluded,keyframe` (QĐ-15). File cũ được coi là occluded = 0 và keyframe = 1.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2

from src.cham_diem.dap_an import GtRow, read_gt, validate_gt
from src.chung.video import iter_video, video_size

OCCLUSION_COLORS = {0: (0, 220, 0), 1: (0, 200, 255), 2: (0, 0, 255)}


def write_overlay(video: str, rows: list[GtRow], out: str, size: tuple[int, int]) -> dict[int, set[int]]:
    """Vẽ box đáp án lên video, màu theo mức che (xanh 0, vàng 1, đỏ 2)."""
    source = cv2.VideoCapture(video)
    fps = source.get(cv2.CAP_PROP_FPS)
    source.release()
    if fps <= 0:
        raise ValueError(f"Không đọc được FPS hợp lệ từ video: {video}")
    grouped: dict[int, list[GtRow]] = defaultdict(list)
    for row in rows:
        grouped[row[0]].append(row)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Không tạo được video: {out}")
    seen: dict[int, set[int]] = defaultdict(set)
    try:
        for frame_index, frame in iter_video(video, size):
            for _, pid, x, y, w, h, occluded, _ in grouped.get(frame_index, []):
                color = OCCLUSION_COLORS.get(occluded, (255, 255, 255))
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, f"{pid} che{occluded}", (x, max(12, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                seen[pid].add(frame_index)
            writer.write(frame)
    finally:
        writer.release()
    return seen


def main() -> None:
    """In số frame của từng ID và các cảnh báo; ghi video kiểm tra."""
    parser = argparse.ArgumentParser(description="Kiểm tra file đáp án")
    parser.add_argument("--video", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"),
                        help="đổi cỡ ảnh (mặc định: giữ cỡ gốc của video, đúng với hệ thống mới)")
    args = parser.parse_args()
    size = tuple(args.size) if args.size else video_size(args.video)
    rows = read_gt(args.gt)
    seen = write_overlay(args.video, rows, args.out, size)
    print(f"Số gt_id: {len(seen)}")
    for pid, frames in sorted(seen.items()):
        print(f"gt_id={pid}: {len(frames)} frame")
    for warning in validate_gt(rows, *size):
        print(f"CẢNH BÁO: {warning}")


if __name__ == "__main__":
    main()
