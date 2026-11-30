"""Ảnh minh họa bù phơi sáng / cân bằng trắng (src/tim_nguoi/bu_phoi_sang.py, QĐ-41).

Cách dùng:
    python -m tools.minh_hoa_bu_phoi_sang [--scene data/canh/hanh_lang_tu_quay] [--camera cam_a] [--frame 840]
                                         [--out outputs/explain/bu_phoi_sang]

Chạy song song hai mô hình nền MOG2 trên cùng video thật (đã thu nhỏ như hệ thống, QĐ-42): một CÓ bù, một KHÔNG bù,
từ frame 0 tới `--frame`, rồi ghi:
1. `1_he_so_<camera>.png`: hệ số ĝ của ba kênh B, G, R theo thời gian (trên) và % ảnh bị coi là chuyển động
   của hai mô hình (dưới). Lúc camera tự đổi màu/sáng, đường "không bù" vọt lên, đường "có bù" nằm yên.
2. `2_mask_<camera>_<frame>.png`: frame gốc | frame đã bù | mask không bù | mask có bù, ở frame chọn (nên là frame
   giữa đợt đổi sáng: cam_a ~840, cam_b ~1340).
Gợi ý: cam_a `--frame 1140` cho cả đợt giây 26–37; cam_b `--camera cam_b --frame 1360`.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import cv2
import numpy as np

from src.chung.cau_hinh import DEFAULT_CONFIG, load_config
from src.chung.video import camera_video, iter_video, video_fps, video_size
from src.tim_nguoi.co_xu_ly import ProcessingSize
from src.tim_nguoi.mo_hinh_nen import Mog2Background

ROOT = Path(__file__).resolve().parents[1]


def run_both(video: Path, config: dict, processing: ProcessingSize, last: int):
    """Chạy hai MOG2 (có / không bù) tới frame `last`; trả về chuỗi hệ số, chuỗi % foreground và các ảnh của frame cuối."""
    detection = config["detection"]
    plain_cfg = copy.deepcopy(detection)
    plain_cfg["exposure"]["enabled"] = False
    with_comp, plain = Mog2Background(detection), Mog2Background(plain_cfg)
    gains, shares = [], []
    for index, frame in iter_video(video):
        small = processing.shrink(frame)
        mask_comp, mask_plain = with_comp.apply(small), plain.apply(small)
        gains.append(with_comp.gains)
        shares.append(((mask_plain > 0).mean(), (mask_comp > 0).mean()))
        if index == last:
            compensated = with_comp._exposure.apply_table(small)   # đúng phép bù của frame vừa xử lý (gain hoặc lut)
            return np.array(gains), np.array(shares), (small, compensated, mask_plain, mask_comp)
    raise ValueError(f"Video ngắn hơn {last} frame")


def plot(gains: np.ndarray, shares: np.ndarray, fps: float, out: Path, title: str) -> None:
    """Biểu đồ hệ số B/G/R và % foreground theo giây."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seconds = np.arange(len(gains)) / fps
    figure, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for channel, (name, color) in enumerate((("B (xanh dương)", "b"), ("G (xanh lá)", "g"), ("R (đỏ)", "r"))):
        axes[0].plot(seconds, gains[:, channel], color=color, label=name)
    axes[0].axhline(1.0, color="k", lw=0.6)
    axes[0].set_ylabel("hệ số ĝ (frame / nền)")
    axes[0].legend()
    axes[1].plot(seconds, 100 * shares[:, 0], color="0.4", label="không bù")
    axes[1].plot(seconds, 100 * shares[:, 1], color="k", label="có bù")
    axes[1].set_ylabel("% ảnh là chuyển động")
    axes[1].set_xlabel("giây")
    axes[1].legend()
    axes[0].set_title(title)
    figure.tight_layout()
    figure.savefig(out, dpi=100)
    plt.close(figure)


def tiles(images, labels) -> np.ndarray:
    """Ghép ngang các ảnh (mask 1 kênh đổi sang 3 kênh), mỗi ảnh có nhãn."""
    row = []
    for image, label in zip(images, labels):
        tile = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
        cv2.putText(tile, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        row.append(tile)
    return np.hstack(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", type=Path, default=ROOT / "data/canh/hanh_lang_tu_quay")
    parser.add_argument("--camera", default="cam_a")
    parser.add_argument("--frame", type=int, default=840)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/explain/bu_phoi_sang")
    args = parser.parse_args()
    config = load_config(args.config)
    video = camera_video(args.scene / args.camera)
    processing = ProcessingSize.from_config(video_size(video), config["processing"])
    gains, shares, images = run_both(video, config, processing, args.frame)
    args.out.mkdir(parents=True, exist_ok=True)
    plot(gains, shares, video_fps(video), args.out / f"1_he_so_{args.camera}.png", f"{args.scene.name}/{args.camera}")
    labels = ("frame goc", "frame da bu", "mask KHONG bu", "mask CO bu")
    cv2.imwrite(str(args.out / f"2_mask_{args.camera}_{args.frame}.png"), tiles(images, labels))
    blue, green, red = gains[-1]
    print(f"{video.name} frame {args.frame}: ĝ = B {blue:.3f}, G {green:.3f}, R {red:.3f}; "
          f"foreground không bù {100 * shares[-1, 0]:.1f}%, có bù {100 * shares[-1, 1]:.1f}% -> {args.out}")


if __name__ == "__main__":
    main()
