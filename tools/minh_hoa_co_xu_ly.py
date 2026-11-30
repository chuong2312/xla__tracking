"""Ảnh minh họa độ phân giải xử lý (src/tim_nguoi/co_xu_ly.py, QĐ-42).

Cách dùng:
    python -m tools.minh_hoa_co_xu_ly [--scene data/canh/hanh_lang_tu_quay] [--camera cam_a] [--frame 150]
                                      [--out outputs/explain/co_xu_ly]

Chạy bước tìm người trên frame đã thu nhỏ, rồi ghi hai ảnh (cùng một frame video thật):
1. `1_anh_xu_ly.png`: ảnh đã thu nhỏ kèm box tìm được (xanh lá): đây là thứ thuật toán "nhìn thấy".
2. `2_anh_goc.png`: ảnh gốc, box ở tọa độ xử lý vẽ thẳng (đỏ, nếu không đổi tọa độ thì lệch/nhỏ hơn người)
   và box đã đổi về tọa độ gốc (xanh lá): hai box xanh phải ôm đúng người ở hai ảnh.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.chung.cau_hinh import DEFAULT_CONFIG, load_config
from src.chung.video import camera_video, iter_video, video_size
from src.tim_nguoi.co_xu_ly import ProcessingSize
from src.tim_nguoi.phat_hien import PersonDetector

ROOT = Path(__file__).resolve().parents[1]
GREEN, RED = (0, 200, 0), (0, 0, 255)


def draw(image, boxes, color, thickness):
    """Vẽ các box (x, y, w, h) lên bản sao của ảnh."""
    canvas = image.copy()
    for x, y, w, h in boxes:
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, thickness)
    return canvas


def boxes_at(video: Path, config: dict, processing: ProcessingSize, frame_index: int):
    """Chạy tìm người trên các frame đã thu nhỏ; trả về (frame gốc, frame xử lý, box xử lý) ở frame_index."""
    detector = PersonDetector(config["detection"])
    for index, frame in iter_video(video):
        small = processing.shrink(frame)
        boxes = detector.detect(small)
        detector.update_background(small, [])
        if index == frame_index:
            return frame, small, boxes
    raise ValueError(f"Video ngắn hơn {frame_index} frame")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", type=Path, default=ROOT / "data/canh/hanh_lang_tu_quay")
    parser.add_argument("--camera", default="cam_a")
    parser.add_argument("--frame", type=int, default=150)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/explain/co_xu_ly")
    args = parser.parse_args()
    config = load_config(args.config)
    video = camera_video(args.scene / args.camera)
    processing = ProcessingSize.from_config(video_size(video), config["processing"])
    frame, small, boxes = boxes_at(video, config, processing, args.frame)
    native = [processing.box_to_native(box) for box in boxes]
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out / "1_anh_xu_ly.png"), draw(small, boxes, GREEN, 2))
    cv2.imwrite(str(args.out / "2_anh_goc.png"), draw(draw(frame, boxes, RED, 2), native, GREEN, 3))
    print(f"{video.name}: gốc {processing.native}, xử lý {processing.processed}, {len(boxes)} box -> {args.out}")


if __name__ == "__main__":
    main()
