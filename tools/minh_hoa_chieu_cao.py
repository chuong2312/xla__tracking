"""Ảnh minh họa cho mô hình chiều cao người, việc gộp mảnh và bảng chiều cao dự phòng
(src/tim_nguoi/chieu_cao.py QĐ-26; src/tim_nguoi/bang_chieu_cao.py QĐ-43).

Cách dùng:
    python -m tools.minh_hoa_chieu_cao --video data/canh/epfl_lab4p_c0_c1/cam_b/video.avi --frame 1800 --out outputs/explain/chieu_cao
    python -m tools.minh_hoa_chieu_cao --video data/canh/meva_truong_hoc/cam_b/video.mp4 --out outputs/explain/chieu_cao/meva_cam_b

Chạy lượt ước lượng chiều cao giống hệ thống (cùng cỡ xử lý, cùng ổn định hình, các frame đầu) rồi ghi:
1. `1_mo_hinh_chieu_cao.png`: mỗi chấm là một box tìm được (vị trí chân, chiều cao). Chấm đỏ là phân vị
   90% của từng khoảng, đường xanh là chiều cao mong đợi h(y) = a·y + b (nếu đường được chấp nhận).
   Đám chấm thấp bên dưới đường là các mảnh người (chỉ đầu, chỉ chân).
2. `2_gop_manh.png` (chỉ khi có đường thẳng): cùng một frame, trái là box KHÔNG gộp mảnh, phải là box CÓ gộp mảnh.
3. `3_lam_sach_va_bang.png`: trái là box bị làm sạch loại đi (đỏ: thuộc khung bão, chạm mép, kẹt trần
   diện tích) và box còn lại (xám); phải là bảng chiều cao dự phòng dựng từ box còn lại: điểm xanh lá là
   khoảng được giữ, dấu x cam là khoảng mơ hồ bị bỏ, đoạn nối là chiều cao bảng nội suy (chỉ giữa hai khoảng
   liền nhau; chỗ không có đoạn nối là bảng "không biết", cửa sinh track mở).
Tọa độ trong ảnh là tọa độ XỬ LÝ (sau khi thu nhỏ, nếu video rộng hơn processing.max_width).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.bam_nguoi.sinh_track import foreground_share
from src.chung.cau_hinh import DEFAULT_CONFIG, load_config
from src.chung.video import video_size
from src.he_thong.mot_camera import make_stabilizer, stable_frames
from src.tim_nguoi.bang_chieu_cao import ADJACENT_BINS, bin_spread, fit_height_table
from src.tim_nguoi.chieu_cao import envelope_points, fit_height_model, height_bins, usable_height_boxes
from src.tim_nguoi.co_xu_ly import ProcessingSize
from src.tim_nguoi.phat_hien import PersonDetector

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def collect_boxes(video: Path, config: dict, processing: ProcessingSize) -> tuple[list, list]:
    """Box (không gộp mảnh) trên các frame đầu, như estimate_heights; trả (box thô, box sau làm sạch)."""
    cfg = config["detection"]["height_model"]
    detector = PersonDetector(config["detection"])
    raw, clean = [], []
    for index, _, work, valid in stable_frames(video, make_stabilizer(config), processing):
        if index >= int(cfg["frames"]):
            break
        boxes = detector.detect(work, valid)
        detector.update_background(work, [])
        raw.extend(boxes)
        clean.extend(usable_height_boxes(boxes, foreground_share(detector.last_mask), processing.processed, cfg,
                                         config["detection"]["max_area"]))
    return raw, clean


def scatter(axis, boxes, **style) -> None:
    """Đám chấm (y chân, chiều cao) của các box."""
    if boxes:
        axis.scatter([y + h for _, y, _, h in boxes], [h for *_, h in boxes], s=2, **style)


def plot_model(boxes, cfg, model, out: Path) -> None:
    """Đám chấm, các điểm phân vị và đường h(y) nếu đường được chấp nhận."""
    figure, axis = plt.subplots(figsize=(8, 5))
    scatter(axis, boxes, alpha=0.2, color="gray", label="box tìm được (chưa gộp mảnh)")
    points = envelope_points(boxes, cfg)
    if points:
        ys, hs = zip(*points)
        axis.scatter(ys, hs, color="red", zorder=3, label="phân vị 90% từng khoảng")
    if model is not None:
        line_y = [min(y + h for _, y, _, h in boxes), max(y + h for _, y, _, h in boxes)]
        axis.plot(line_y, [model.expected(y) for y in line_y], color="blue", label=f"h(y) = {model.a:.2f}·y + {model.b:.1f}")
    axis.set_title("đường thẳng được chấp nhận" if model is not None else "đường thẳng BỊ LOẠI (lệch quá max_residual)")
    finish(figure, axis, out)


def finish(figure, axis, out: Path) -> None:
    """Nhãn trục, chú thích, ghi file."""
    for ax in figure.axes:
        ax.set_xlabel("vị trí chân trong ảnh, y (pixel, càng lớn càng gần camera)")
        ax.set_ylabel("chiều cao box (pixel)")
        ax.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(out, dpi=120)
    plt.close(figure)


def plot_cleaning_and_table(raw, clean, cfg, out: Path) -> None:
    """Trái: box bị làm sạch loại; phải: bảng dự phòng (khoảng giữ / khoảng mơ hồ) từ box còn lại."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(14, 5))
    kept = set(clean)
    scatter(left, [b for b in raw if tuple(b) not in kept], alpha=0.4, color="red", label="bị loại khi làm sạch")
    scatter(left, clean, alpha=0.2, color="gray", label="còn lại")
    left.set_title(f"làm sạch: còn {len(clean)}/{len(raw)} box")
    scatter(right, clean, alpha=0.15, color="gray", label="box còn lại")
    quantile = float(cfg["quantile"])
    limit = float(cfg["fallback_max_spread"])
    for y, heights in height_bins(clean, cfg):
        if bin_spread(heights, quantile) > limit:
            right.scatter([y], [float(np.percentile(heights, quantile))], marker="x", color="orange", s=60, zorder=3)
    table = fit_height_table(clean, cfg)
    if table is not None:
        ys, hs = zip(*table.points)
        right.scatter(ys, hs, color="green", zorder=4, label="khoảng được giữ")
        for (y1, h1), (y2, h2) in zip(table.points, table.points[1:]):
            if y2 - y1 <= ADJACENT_BINS * table.bin_px:    # chỉ nối hai khoảng liền nhau, như HeightTable.expected
                right.plot([y1, y2], [h1, h2], color="green", alpha=0.6)
    right.scatter([], [], marker="x", color="orange", label="khoảng mơ hồ (bỏ)")
    model = fit_height_model(clean, cfg)
    state = "được chấp nhận" if model is not None else "bị loại"
    right.set_title(f"bảng dự phòng; đường thẳng từ box đã làm sạch {state}")
    finish(figure, right, out)


def draw_frame(video: Path, config: dict, model, processing: ProcessingSize, frame_index: int, out: Path) -> None:
    """Hai detector chạy song song đến `frame_index`; vẽ box của cả hai cạnh nhau."""
    plain = PersonDetector(config["detection"])
    grouped = PersonDetector(config["detection"], heights=model)
    for index, _, frame, valid in stable_frames(video, make_stabilizer(config), processing):
        results = [(name, det.detect(frame, valid)) for name, det in (("khong gop", plain), ("co gop", grouped))]
        for det in (plain, grouped):
            det.update_background(frame, [])
        if index == frame_index:
            tiles = []
            for name, boxes in results:
                tile = frame.copy()
                for x, y, w, h in boxes:
                    cv2.rectangle(tile, (x, y), (x + w, y + h), (0, 0, 255), 2)
                cv2.putText(tile, f"{name}: {len(boxes)} box", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                tiles.append(tile)
            image = cv2.hconcat(tiles)
            cv2.imwrite(str(out), cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
            return


def main() -> None:
    """Đọc tham số và ghi các ảnh minh họa."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=PROJECT_ROOT / "data/canh/epfl_lab4p_c0_c1/cam_b/video.avi")
    parser.add_argument("--frame", type=int, default=1800)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs/explain/chieu_cao")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    cfg = config["detection"]["height_model"]
    args.out.mkdir(parents=True, exist_ok=True)
    processing = ProcessingSize.from_config(video_size(args.video), config["processing"])
    raw, clean = collect_boxes(args.video, config, processing)
    if not raw:
        raise SystemExit("Không tìm được box nào trong các frame đầu.")
    model = fit_height_model(raw, cfg)
    plot_model(raw, cfg, model, args.out / "1_mo_hinh_chieu_cao.png")
    if model is not None:
        draw_frame(args.video, config, model, processing, args.frame, args.out / "2_gop_manh.png")
    plot_cleaning_and_table(raw, clean, cfg, args.out / "3_lam_sach_va_bang.png")
    print(f"Đã ghi ảnh vào {args.out}")


if __name__ == "__main__":
    main()
