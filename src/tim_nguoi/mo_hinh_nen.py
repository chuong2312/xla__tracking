"""Mô hình nền để tìm vùng chuyển động (bước C). Có hai cách, chọn bằng `detection.background` (QĐ-03).

Cả hai đều bù phơi sáng / cân bằng trắng trước khi so với nền nếu bật `detection.exposure` (QĐ-41,
src/tim_nguoi/bu_phoi_sang.py): frame I được chia từng kênh cho hệ số ĝ đo so với CHÍNH ảnh nền của mô hình.
Vùng loại trừ khi đo hệ số = mask thô frame trước ∪ box người do `update` đưa vào.

1. "median_running" (thuần xử lý ảnh):
   - Khởi tạo: ảnh nền B = trung vị theo thời gian của `init_frames` frame đầu (cảnh trống).
   - Bù phơi sáng (nếu bật): mọi bước sau dùng frame ĐÃ bù I′ (phép trừ, khử bóng, cập nhật nền).
   - Foreground: pixel có ‖I′ − B‖ > diff_threshold (độ dài vector chênh lệch 3 kênh màu).
   - Khử bóng (Cucchiara 2003): pixel foreground là bóng nếu trong HSV:
       v_min ≤ V_I / V_B ≤ v_max,  |S_I − S_B| ≤ s_max,  |H_I − H_B| ≤ h_max
     tức tối đi nhưng gần như giữ nguyên màu.
   - Cập nhật CÓ CHỌN LỌC: B ← (1 − a)·B + a·I chỉ ở pixel KHÔNG thuộc người đang được
     theo dõi (cv2.accumulateWeighted với mask). Người đứng yên vì thế không bị "nuốt"
     vào nền (XLA 2.2), còn ánh sáng đổi dần thì nền vẫn theo kịp.
2. "mog2": mô hình nền hỗn hợp Gaussian thích nghi của OpenCV. Chỉ phát hiện foreground,
   không biết đâu là người. learningRate áp cho cả ảnh nên không cập nhật có chọn lọc được.
   Khởi động nhanh (QĐ-33): trong `mog2_warmup_frames` frame đầu, MOG2 tự chọn tốc độ học
   (learningRate = −1, tức học nhanh: khoảng 1 / số frame đã thấy) để nhớ cảnh trống; sau đó
   mới học chậm `mog2_learning_rate` để người đứng yên không bị nuốt vào nền. Không khởi động
   nhanh thì vài giây đầu khoảng 20% ảnh bị coi là chuyển động và sinh rất nhiều khung ma.
Cả hai đều trả về mask 0/255 cùng cỡ ảnh.
"""
from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np

from src.tim_nguoi.bu_phoi_sang import make_compensator
from src.tim_nguoi.doi_sang_cuc_bo import make_local_light

NO_GAINS = np.ones(3)   # hệ số khi tắt bù: không đổi kênh nào


def shadow_mask(frame_bgr: np.ndarray, background_bgr: np.ndarray, cfg: Mapping) -> np.ndarray:
    """Mảng bool: pixel nào trông như bóng (tối đi nhưng giữ màu) so với nền."""
    hsv_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv_back = cv2.cvtColor(background_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    ratio = hsv_frame[..., 2] / np.maximum(hsv_back[..., 2], 1.0)
    hue_diff = np.abs(hsv_frame[..., 0] - hsv_back[..., 0])
    hue_diff = np.minimum(hue_diff, 180.0 - hue_diff)
    sat_diff = np.abs(hsv_frame[..., 1] - hsv_back[..., 1])
    return (
        (ratio >= float(cfg["shadow_v_min"])) & (ratio <= float(cfg["shadow_v_max"]))
        & (sat_diff <= float(cfg["shadow_s_max"])) & (hue_diff <= float(cfg["shadow_h_max"]))
    )


class MedianRunningBackground:
    """Nền trung vị + cập nhật có chọn lọc."""

    def __init__(self, cfg: Mapping):
        self._cfg = cfg
        self._init_frames = int(cfg["init_frames"])
        self._threshold = float(cfg["diff_threshold"])
        self._rate = float(cfg["update_rate"])
        self._buffer: list[np.ndarray] = []
        self.background: np.ndarray | None = None
        self._exposure = make_compensator(cfg)
        self._local_light = make_local_light(cfg)
        self._changed: np.ndarray | None = None   # pixel khác nền ở frame trước (kể cả bóng): không lấy mẫu đo sáng
        self._people: np.ndarray | None = None    # vùng người do update() đưa vào

    @property
    def ready(self) -> bool:
        """Đã có ảnh nền hay còn đang gom các frame đầu."""
        return self.background is not None

    @property
    def gains(self) -> np.ndarray:
        """Hệ số bù sáng hiện tại (B, G, R); [1, 1, 1] nếu tắt bù. Chỉ để đọc."""
        return NO_GAINS.copy() if self._exposure is None else self._exposure.gains

    def apply(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Trả về mask foreground; trong lúc gom frame đầu thì trả mask rỗng."""
        if self.background is None:
            self._buffer.append(frame_bgr)
            if len(self._buffer) >= self._init_frames:
                self.background = np.median(np.stack(self._buffer), axis=0).astype(np.float32)
                self._buffer.clear()
            return np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
        work = frame_bgr
        if self._exposure is not None:
            excluded = self._exposure.exclusion([self._changed, self._people])
            work = self._exposure.compensate(frame_bgr, self.background, excluded)
        difference = np.linalg.norm(work.astype(np.float32) - self.background, axis=2)
        changed = difference > self._threshold
        self._changed = changed
        foreground = changed & ~shadow_mask(work, self.background.astype(np.uint8), self._cfg)
        foreground = foreground.astype(np.uint8) * 255
        if self._local_light is not None:
            foreground = self._local_light.remove(foreground, work, self.background.astype(np.uint8))
        return foreground

    def update(self, frame_bgr: np.ndarray, exclude_mask: np.ndarray) -> None:
        """Cập nhật nền ở những pixel không bị loại trừ (không thuộc người đang theo dõi), bằng frame đã bù."""
        self._people = exclude_mask
        if self.background is None:
            return
        work = frame_bgr if self._exposure is None else self._exposure.apply_table(frame_bgr)
        allowed = (exclude_mask == 0).astype(np.uint8)
        cv2.accumulateWeighted(work, self.background, self._rate, mask=allowed)


class Mog2Background:
    """MOG2 của OpenCV (mặc định, QĐ-25)."""

    def __init__(self, cfg: Mapping):
        self._model = cv2.createBackgroundSubtractorMOG2(
            history=int(cfg["mog2_history"]), varThreshold=float(cfg["mog2_var_threshold"]), detectShadows=True
        )
        self._model.setVarMin(float(cfg["mog2_var_min"]))
        self._rate = float(cfg["mog2_learning_rate"])
        self._warmup = int(cfg["mog2_warmup_frames"])
        self._seen = 0
        self._exposure = make_compensator(cfg)
        self._local_light = make_local_light(cfg)
        self.last_inputs = None                  # (frame đã bù, nền, mask thô) của frame vừa xử lý; chỉ cho công cụ đo
        self._raw: np.ndarray | None = None      # mask thô của frame trước (255 foreground, 127 bóng)
        self._people: np.ndarray | None = None   # vùng người do update() đưa vào

    @property
    def ready(self) -> bool:
        """MOG2 luôn trả kết quả, kể cả ở frame đầu."""
        return True

    @property
    def gains(self) -> np.ndarray:
        """Hệ số bù sáng hiện tại (B, G, R); [1, 1, 1] nếu tắt bù hoặc đang khởi động. Chỉ để đọc."""
        return NO_GAINS.copy() if self._exposure is None else self._exposure.gains

    def apply(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Giữ pixel bằng 255 (foreground), bỏ pixel 127 (bóng do MOG2 tự đánh dấu).

        `mog2_warmup_frames` frame đầu học nhanh (learningRate = −1), sau đó học chậm (QĐ-33).
        Bù sáng (QĐ-41) chỉ chạy sau khởi động: lúc đó MOG2 mới có ảnh nền đáng tin để so.
        """
        warming_up = self._seen < self._warmup
        background = None
        if not warming_up and self._seen > 0:
            background = self._model.getBackgroundImage()
            if self._exposure is not None:
                excluded = self._exposure.exclusion([self._raw, self._people])
                frame_bgr = self._exposure.compensate(frame_bgr, background, excluded)
        rate = -1.0 if warming_up else self._rate
        self._seen += 1
        raw = self._model.apply(frame_bgr, learningRate=rate)
        self._raw = raw
        foreground = np.where(raw == 255, 255, 0).astype(np.uint8)
        self.last_inputs = None if background is None else (frame_bgr, background, raw)
        if self._local_light is not None and background is not None:
            foreground = self._local_light.remove(foreground, frame_bgr, background)
        return foreground

    def update(self, frame_bgr: np.ndarray, exclude_mask: np.ndarray) -> None:
        """MOG2 tự cập nhật trong `apply` (không loại trừ được vùng nào); ở đây chỉ nhớ vùng người
        để bộ bù sáng của frame sau không lấy mẫu ở đó."""
        self._people = exclude_mask


def make_background_model(cfg: Mapping):
    """Tạo mô hình nền theo `detection.background`."""
    kinds = {"median_running": MedianRunningBackground, "mog2": Mog2Background}
    if cfg["background"] not in kinds:
        raise ValueError(f"detection.background phải là một trong {sorted(kinds)}")
    return kinds[cfg["background"]](cfg)
