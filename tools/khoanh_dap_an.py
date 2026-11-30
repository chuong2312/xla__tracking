"""Công cụ gán nhãn đáp án (ground truth) bằng tay trên video.

Cách dùng:
    python -m tools.khoanh_dap_an --video <video> --out <gt.csv> [--step 5] [--size RỘNG CAO]

Thao tác trong cửa sổ:
- Kéo chuột: vẽ một box đang chờ gán ID.
- Phím số 0–9: gõ ID (nhiều chữ số được); Enter: gán ID đã gõ cho box đang chờ; Backspace: xóa chữ số cuối;
  Esc: xóa phần đang gõ.
- o: đổi mức che của box vừa gán ở frame này (0 → 1 → 2 → 0).
- n / p: sang keyframe sau / trước.
- u: bỏ box đang chờ.
- s: lưu file. q: lưu rồi thoát.

File đáp án có các cột `frame,gt_id,x,y,w,h,occluded,keyframe` (QĐ-15):
- occluded: 0 là không bị che, 1 là che một phần, 2 là che nặng (XLA 3.3).
- keyframe: 1 là box gán tay, 0 là box do máy nội suy.
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from src.cham_diem.dap_an import Box, GtRow, cycle_occlusion, interpolate_annotations, write_gt
from src.chung.doc_frame import FrameReader
from src.chung.video import video_size

WINDOW = "Gan nhan GT"
OCCLUSION_COLORS = {0: (0, 220, 0), 1: (0, 200, 255), 2: (0, 0, 255)}


class DigitBuffer:
    """Bộ đệm gõ ID nhiều chữ số: thêm số, xóa lùi, hủy, lấy giá trị khi Enter."""

    MAX_DIGITS = 6

    def __init__(self) -> None:
        self.text = ""

    def push(self, digit: str) -> None:
        if digit.isdigit() and len(digit) == 1 and len(self.text) < self.MAX_DIGITS:
            self.text += digit

    def backspace(self) -> None:
        self.text = self.text[:-1]

    def clear(self) -> None:
        self.text = ""

    def take(self) -> int | None:
        """ID đã gõ (rồi xóa bộ đệm), hoặc None nếu chưa gõ gì."""
        value = int(self.text) if self.text else None
        self.text = ""
        return value


class Annotator:
    """Giữ trạng thái gán nhãn: box đang chờ, box đã gán và mức che."""

    def __init__(self) -> None:
        self.start: tuple[int, int] | None = None
        self.pending: list[Box] = []
        self.boxes: dict[int, dict[int, Box]] = {}
        self.occlusion: dict[int, dict[int, int]] = {}
        self.last_assigned: dict[int, int] = {}

    def on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        """Kéo chuột từ góc này sang góc kia để tạo một box đang chờ."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.start is not None:
            x0, y0 = self.start
            box = (min(x0, x), min(y0, y), abs(x - x0), abs(y - y0))
            if box[2] > 0 and box[3] > 0:
                self.pending.append(box)
            self.start = None

    def assign_id(self, frame: int, pid: int) -> None:
        """Gán ID cho box đang chờ mới nhất; mức che bắt đầu từ 0."""
        self.boxes.setdefault(frame, {})[pid] = self.pending.pop()
        self.occlusion.setdefault(frame, {})[pid] = 0
        self.last_assigned[frame] = pid

    def toggle_occlusion(self, frame: int) -> None:
        """Đổi mức che của box vừa gán ở frame này."""
        pid = self.last_assigned.get(frame)
        if pid is None:
            return
        levels = self.occlusion.setdefault(frame, {})
        levels[pid] = cycle_occlusion(levels.get(pid, 0))

    def rows(self) -> list[GtRow]:
        """Đáp án của mọi frame sau khi nội suy."""
        return interpolate_annotations(self.boxes, self.occlusion)


def draw(frame: np.ndarray, ui: Annotator, frame_index: int, typing: str = "") -> np.ndarray:
    """Vẽ box đã gán (màu theo mức che), box đang chờ và dòng hướng dẫn."""
    canvas = frame.copy()
    levels = ui.occlusion.get(frame_index, {})
    for pid, (x, y, w, h) in ui.boxes.get(frame_index, {}).items():
        level = levels.get(pid, 0)
        color = OCCLUSION_COLORS[level]
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        cv2.putText(canvas, f"{pid} che{level}", (x, max(12, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    for x, y, w, h in ui.pending:
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 255, 255), 1)
    help_text = f"frame {frame_index} | keo chuot, so+Enter=ID [{typing}], o=che, n/p/u/s/q"
    cv2.putText(canvas, help_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    return canvas


def annotate_video(video: str, out: str, step: int, size: tuple[int, int]) -> None:
    """Mở cửa sổ gán nhãn trên các keyframe cách nhau `step` frame; mỗi keyframe đọc đúng bằng FrameReader."""
    reader = FrameReader(video)
    frame_count = int(cv2.VideoCapture(video).get(cv2.CAP_PROP_FRAME_COUNT))
    keyframe_ids = list(range(0, frame_count, step))
    ui = Annotator()
    digits = DigitBuffer()
    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, ui.on_mouse)
    position = 0
    while keyframe_ids:
        frame_index = keyframe_ids[position]
        image = reader.read(frame_index)
        if (image.shape[1], image.shape[0]) != tuple(size):
            image = cv2.resize(image, size)
        cv2.imshow(WINDOW, draw(image, ui, frame_index, digits.text))
        key = cv2.waitKey(20) & 0xFF
        if key == ord("q"):
            break
        if key in (ord("n"), ord("p")):
            delta = 1 if key == ord("n") else -1
            position = min(max(position + delta, 0), len(keyframe_ids) - 1)
            ui.pending.clear()
            digits.clear()
        elif key == ord("u") and ui.pending:
            ui.pending.pop()
        elif key == ord("o"):
            ui.toggle_occlusion(frame_index)
        elif key == ord("s"):
            write_gt(out, ui.rows())
        elif ord("0") <= key <= ord("9"):
            digits.push(chr(key))
        elif key == 8:
            digits.backspace()
        elif key == 27:
            digits.clear()
        elif key in (10, 13) and ui.pending:
            pid = digits.take()
            if pid is not None:
                ui.assign_id(frame_index, pid)
    reader.close()
    cv2.destroyAllWindows()
    write_gt(out, ui.rows())


def main() -> None:
    """Đọc tham số dòng lệnh; kích thước và bước keyframe mặc định lấy từ config."""
    parser = argparse.ArgumentParser(description="Gán nhãn đáp án bằng tay")
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--step", type=int, help="khoảng cách giữa hai keyframe (frame)")
    parser.add_argument("--size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"),
                        help="đổi cỡ ảnh (mặc định: giữ cỡ gốc của video, đúng với hệ thống mới)")
    args = parser.parse_args()
    size = tuple(args.size) if args.size else video_size(args.video)
    step = args.step if args.step is not None else 5
    if step <= 0:
        raise ValueError("--step phải dương")
    annotate_video(args.video, args.out, step, size)


if __name__ == "__main__":
    main()
