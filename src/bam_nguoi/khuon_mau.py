"""Ảnh mẫu và màu của một người (bước D): cắt vùng box, so bằng NCC, cập nhật dần theo thời gian.

Tracker phải nhớ mỗi người "trông thế nào" để không tráo tên khi hai người đi sát hay đi qua nhau.
Mỗi track giữ hai thứ:
- Ảnh mẫu (template): vùng box trên ảnh xám, thu về cỡ cố định `template_size_px` = (rộng, cao),
  để hai ảnh mẫu luôn so được với nhau dù người ở gần hay xa camera.
- Màu: histogram H-S (sắc độ, độ bão hòa) của thân trên và thân dưới (src/dac_trung/mau_sac.py).

So hai ảnh mẫu A, B cùng cỡ bằng NCC (tương quan chéo chuẩn hóa):
    NCC = Σ (A − Ā)·(B − B̄) / sqrt( Σ (A − Ā)² · Σ (B − B̄)² )
Ā, B̄ là độ sáng trung bình. NCC = 1 là giống hệt, 0 là không liên quan, âm là sáng tối ngược nhau;
ở đây kẹp về 0–1. Vì đã trừ trung bình và chia cho độ tương phản, NCC không đổi khi cả vùng ảnh
sáng lên hay tối đi đều (ví dụ người đi từ chỗ sáng sang chỗ tối hơn).

Cập nhật ảnh mẫu và màu bằng trung bình trượt (r = `appearance_update_rate`):
    mới = (1 − r)·cũ + r·hiện tại
r nhỏ thì một lần ghép nhầm không làm track "đổi danh tính" ngay; r = 1 là thay hẳn mỗi frame.

Tùy chọn `template_search` (mặc định tắt): khi người đang dính trong blob gộp, trượt ảnh mẫu quanh
vị trí dự đoán và lấy chỗ có NCC cao nhất làm một phép đo vị trí cho Kalman.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import cv2
import numpy as np

from src.chung.hop import center, clipped_slices
from src.dac_trung.mau_sac import body_histograms
from src.bam_nguoi.ho_so import Track


def crop(frame: np.ndarray, box: Sequence[float]) -> np.ndarray | None:
    """Cắt box ra khỏi ảnh; None nếu box nằm ngoài ảnh."""
    x, y, w, h = (int(round(v)) for v in box)
    piece = frame[clipped_slices(x, y, x + w, y + h)]
    return piece if piece.size else None


def make_template(gray: np.ndarray, box: Sequence[float], size: Sequence[int]) -> np.ndarray | None:
    """Ảnh mẫu: crop xám thu về cỡ cố định `size` = (rộng, cao) để so bằng NCC."""
    piece = crop(gray, box)
    return None if piece is None else cv2.resize(piece, (int(size[0]), int(size[1])), interpolation=cv2.INTER_AREA)


def ncc(template_a: np.ndarray | None, template_b: np.ndarray | None) -> float:
    """Tương quan chéo chuẩn hóa giữa hai ảnh mẫu cùng cỡ, kẹp về 0–1."""
    if template_a is None or template_b is None:
        return 0.0
    score = cv2.matchTemplate(template_a, template_b, cv2.TM_CCOEFF_NORMED)[0, 0]
    return float(np.clip(score, 0.0, 1.0)) if np.isfinite(score) else 0.0


def colors_of(frame_bgr: np.ndarray, box: Sequence[float], features_cfg: Mapping) -> dict | None:
    """Histogram màu thân trên / thân dưới của vùng box."""
    piece = crop(frame_bgr, box)
    return None if piece is None else body_histograms(piece, None, features_cfg)


def update_appearance(track: Track, gray: np.ndarray, frame_bgr: np.ndarray, box: Sequence[int],
                      cfg: Mapping, features_cfg: Mapping) -> None:
    """Cập nhật ảnh mẫu và màu bằng trung bình trượt: mới = (1 − r)·cũ + r·hiện tại.

    Cập nhật từ từ để một lần ghép nhầm không làm track "đổi danh tính" ngay lập tức.
    """
    rate = float(cfg["appearance_update_rate"])
    template = make_template(gray, box, cfg["template_size_px"])
    colors = colors_of(frame_bgr, box, features_cfg)
    if track.template is None or template is None or rate >= 1.0:
        track.template = template if template is not None else track.template
    else:
        blended = (1 - rate) * track.template.astype(np.float32) + rate * template.astype(np.float32)
        track.template = blended.astype(np.uint8)
    if track.colors is None or colors is None or rate >= 1.0:
        track.colors = colors if colors is not None else track.colors
    else:
        track.colors = {part: ((1 - rate) * track.colors[part] + rate * colors[part]).astype(np.float32) for part in colors}


def locate_by_template(track: Track, gray: np.ndarray, cfg: Mapping) -> None:
    """Trong blob gộp, tìm lại người bằng so khớp ảnh mẫu (NCC) quanh vị trí dự đoán.

    Ảnh mẫu chụp lúc người còn đi riêng, phóng về đúng cỡ box hiện tại, rồi trượt trong vùng
    box nới thêm `template_search_margin` × cỡ box. Chỗ có NCC cao nhất, nếu ≥ template_min_score,
    được dùng làm một phép đo cho Kalman. Nhờ vậy vị trí của từng người không trôi dần trong
    lúc dính nhau, và khi tách ra thì ít bị tráo tên hơn.
    """
    if track.template is None:
        return
    w, h = int(round(track.size[0])), int(round(track.size[1]))
    min_w, min_h = cfg["template_min_size_px"]
    if w < int(min_w) or h < int(min_h):
        return
    margin = float(cfg["template_search_margin"])
    x, y, _, _ = track.box
    left, top = max(0, int(x - margin * w)), max(0, int(y - margin * h))
    right = min(gray.shape[1], int(x + w + margin * w))
    bottom = min(gray.shape[0], int(y + h + margin * h))
    if right - left <= w or bottom - top <= h:
        return
    template = cv2.resize(track.template, (w, h), interpolation=cv2.INTER_LINEAR)
    scores = cv2.matchTemplate(gray[top:bottom, left:right], template, cv2.TM_CCOEFF_NORMED)
    _, best, _, (dx, dy) = cv2.minMaxLoc(scores)
    if np.isfinite(best) and best >= float(cfg["template_min_score"]):
        track.kalman.correct(*center((left + dx, top + dy, w, h)), "lk")
