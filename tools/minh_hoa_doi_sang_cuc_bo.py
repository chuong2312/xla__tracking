"""Ảnh minh họa lọc đổi sáng cục bộ (src/tim_nguoi/doi_sang_cuc_bo.py, QĐ-46).

Cách dùng:
    python -m tools.minh_hoa_doi_sang_cuc_bo [--scene data/canh/meva_truong_hoc] [--camera cam_b] [--frame 645]
                                            [--out outputs/explain/doi_sang_cuc_bo]

Chạy MOG2 trên video thật từ frame 0 tới `--frame` rồi ghi hai ảnh ở frame đó:
1. `1_mask_<camera>_<frame>.png`: frame | foreground của MOG2 (đỏ) | foreground còn lại sau lọc (đỏ).
2. `2_do_<camera>_<frame>.png`: tương quan chéo chuẩn hóa NCC | tỉ số sáng r = I/B | độ lệch chuẩn nền σ_B (mặt phẳng = tối).
Frame gợi ý: MEVA cam_b 645 (giây 21,5: cửa ngoài mở, tường trái sáng lên).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.chung.cau_hinh import DEFAULT_CONFIG, load_config
from src.chung.video import camera_video, iter_video, video_size
from src.tim_nguoi.co_xu_ly import ProcessingSize
from src.tim_nguoi.doi_sang_cuc_bo import classify, window_stats
from src.tim_nguoi.mo_hinh_nen import Mog2Background

ROOT = Path(__file__).resolve().parents[1]


def paint(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Frame với các pixel của mask tô đỏ."""
    out = frame.copy()
    out[mask] = (0, 0, 255)
    return out


def heat(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """Bản đồ màu JET của `values` kẹp vào [low, high]."""
    scaled = np.clip((values - low) / (high - low), 0, 1) * 255
    return cv2.applyColorMap(scaled.astype(np.uint8), cv2.COLORMAP_JET)


def run_to_frame(video: Path, detection: dict, processing: ProcessingSize, last: int):
    """Chạy MOG2 (không lọc) tới frame `last`; trả về (frame đã bù, nền, mask thô 255) của frame đó."""
    model = Mog2Background(dict(detection, local_light=dict(detection["local_light"], enabled=False)))
    for index, frame in iter_video(video):
        model.apply(processing.shrink(frame))
        if index == last:
            return model.last_inputs
    raise ValueError(f"Video ngắn hơn {last} frame")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", type=Path, default=ROOT / "data/canh/meva_truong_hoc")
    parser.add_argument("--camera", default="cam_b")
    parser.add_argument("--frame", type=int, default=645)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/explain/doi_sang_cuc_bo")
    args = parser.parse_args()
    config = load_config(args.config)
    video = camera_video(args.scene / args.camera)
    processing = ProcessingSize.from_config(video_size(video), config["processing"])
    inputs = run_to_frame(video, config["detection"], processing, args.frame)
    if inputs is None:
        raise SystemExit("Frame nằm trong giai đoạn khởi động của MOG2; chọn --frame lớn hơn.")
    frame, background, raw = inputs
    cfg = dict(config["detection"]["local_light"], enabled=True)
    foreground = raw == 255
    masks = classify(frame, background, cfg)
    gray_i = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_b = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu_i, mu_b, _, sigma_b, ncc = window_stats(gray_i, gray_b, int(cfg["window"]))
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.camera}_{args.frame}"
    cv2.imwrite(str(args.out / f"1_mask_{tag}.png"),
                np.hstack([frame, paint(frame, foreground), paint(frame, foreground & ~masks["brightened"])]))
    cv2.imwrite(str(args.out / f"2_do_{tag}.png"),
                np.hstack([heat(ncc, -1, 1), heat(mu_i / np.maximum(mu_b, 1e-3), 0.6, 1.6), heat(sigma_b, 0, 20)]))
    print(f"foreground {foreground.mean():.1%} → {(foreground & ~masks['brightened']).mean():.1%}; ảnh ở {args.out}")


if __name__ == "__main__":
    main()
