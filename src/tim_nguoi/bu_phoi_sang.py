"""Bù phơi sáng / cân bằng trắng trước mô hình nền (QĐ-41, docs/19_bu_phoi_sang.md).

Vấn đề: camera thật (điện thoại, camera an ninh, cả camera EPFL) tự chỉnh độ sáng (AE) và tông màu (AWB) của CẢ khung
hình khi người mặc đồ tối đi sát hoặc cửa mở. Mô hình nền so từng pixel với nền đã nhớ, nên lúc đó 20–78% ảnh bị báo là
chuyển động và sinh hàng trăm ID giả. MOG2 chỉ tự "quên" nền cũ sau khoảng 100 frame (learningRate 0,001).

Cách làm, mỗi frame (trên một lưới thưa cho nhanh):
1. Tập mẫu S = pixel trên lưới bước `sample_step_px` mà
   - nền không quá tối: min_c B_c ≥ dark_min (pixel tối có tỉ số nhiễu vì lượng tử hóa),
   - nền và frame không cháy sáng: max_c B_c ≤ bright_max và max_c I_c ≤ bright_max (pixel cháy không đổi theo hệ số),
   - nằm NGOÀI vùng loại trừ E = (mask thô frame trước, kể cả pixel bóng) ∪ (box người đang bám), nới `exclude_dilate_px`.
   S quá ít (< min_valid_share của lưới) thì lấy lại không có E: trung vị vẫn đúng khi vật chuyển động chiếm < 50% mẫu.
   Vẫn quá ít (ảnh gần như toàn tối/cháy) thì giữ hệ số cũ.
2. Hệ số từng kênh c ∈ {B, G, R}:   g_c = trung vị_{p∈S} I_c(p) / B_c(p)
   Trung vị chứ không trung bình: người còn sót trong S chỉ là số ít, không kéo lệch được trung vị.
3. Làm mượt và kẹp:   ĝ_c ← (1 − α)·ĝ_c + α·clip(g_c, gain_min, gain_max)
4. Để NGUYÊN frame (không làm tròn lại ảnh) khi
   - vùng chết: max_c |ĝ_c − 1| < dead_band (thay đổi quá nhỏ, mô hình nền tự chịu được), hoặc
   - cả ảnh tối đi ĐỀU (nếu `skip_uniform_darkening`): max_c ĝ_c < 1 và max_c ĝ_c − min_c ĝ_c < uniform_darkening_spread. Bước khử
     bóng của MOG2 (và của median_running) đã coi "tối đi mà giữ màu" là bóng, không phải chuyển động; bù trường hợp
     này đo được làm TỆ hơn (MEVA cam_c giây 131 tối đi 4%: foreground 3,3% → 6,6%, 25 ID mới trong một giây).
   Ngược lại áp bảng tra 256 mức cho từng kênh (cv2.LUT), theo `mode`:
   - "gain":  I′_c = clip(round(I_c / ĝ_c), 0, 255)   (camera nhân mỗi kênh một hệ số: đúng với cân bằng trắng).
   - "lut":   I′_c = f_c⁻¹(I_c), với f_c là đường cong tông "nền → frame" đo trên S: chia mẫu theo độ sáng nền thành
     các khoảng rộng `lut_bin_px`, mỗi khoảng đủ `lut_min_count` mẫu cho một điểm (trung vị B_c, trung vị I_c), ép f_c
     không giảm, nối các điểm bằng đoạn thẳng, ngoài khoảng có dữ liệu thì theo tỉ số ở điểm mút. Cần khi phơi sáng
     tăng mạnh: điện thoại nén vùng sáng nên vùng tối tăng ×1,6–1,8 mà vùng sáng chỉ ×1,0–1,1, một hệ số không bù hết.
Vì sao không "đánh nhau" với MOG2: ĝ đo so với CHÍNH ảnh nền của mô hình và theo kịp ngay trong 1 frame, còn mô hình
nền cần khoảng 100 frame mới đổi; frame đưa vào mô hình luôn đã được đưa về độ sáng của nền nó đang nhớ.
Đây không phải học máy: chỉ là tỉ số và trung vị, không có trọng số học từ dữ liệu.
"""
from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np

MODES = ("gain", "lut")
KEYS = ("enabled", "mode", "lut_bin_px", "lut_min_count", "sample_step_px", "dark_min", "bright_max",
        "exclude_dilate_px", "min_valid_share", "gain_min", "gain_max", "smoothing", "dead_band", "skip_uniform_darkening",
        "uniform_darkening_spread")


def sample_mask(frame_samples: np.ndarray, back_samples: np.ndarray, dark_min: float, bright_max: float) -> np.ndarray:
    """Mẫu nào dùng được để đo hệ số: nền không quá tối, nền và frame không cháy sáng.

    `frame_samples`, `back_samples`: mảng (..., 3) giá trị B, G, R tại các điểm lấy mẫu. Trả về mảng bool (...).
    """
    return ((back_samples.min(axis=-1) >= dark_min) & (back_samples.max(axis=-1) <= bright_max)
            & (frame_samples.max(axis=-1) <= bright_max))


def channel_gains(frame_samples: np.ndarray, back_samples: np.ndarray) -> np.ndarray:
    """g_c = trung vị (I_c / B_c) trên các mẫu, từng kênh B, G, R. Đầu vào (N, 3), N ≥ 1, B_c > 0."""
    ratios = np.asarray(frame_samples, np.float64) / np.asarray(back_samples, np.float64)
    return np.median(ratios, axis=0)


def smooth_gains(previous: np.ndarray, measured: np.ndarray, alpha: float, gain_min: float, gain_max: float) -> np.ndarray:
    """ĝ ← (1 − α)·ĝ + α·clip(g, gain_min, gain_max). α = 1: không làm mượt, dùng ngay hệ số vừa đo."""
    return (1.0 - alpha) * np.asarray(previous, np.float64) + alpha * np.clip(measured, gain_min, gain_max)


def in_dead_band(gains: np.ndarray, dead_band: float) -> bool:
    """max_c |ĝ_c − 1| < dead_band: thay đổi quá nhỏ, để nguyên frame."""
    return bool(np.max(np.abs(np.asarray(gains) - 1.0)) < dead_band)


def uniform_darkening(gains: np.ndarray, tolerance: float) -> bool:
    """Cả ảnh tối đi đều: mọi kênh ĝ_c < 1 và các kênh lệch nhau ít hơn `tolerance` (giữ màu, như một cái bóng lớn)."""
    gains = np.asarray(gains)
    return bool(gains.max() < 1.0 and gains.max() - gains.min() < tolerance)


def gain_table(gains: np.ndarray) -> np.ndarray:
    """Bảng tra cho cv2.LUT, cỡ (256, 1, 3): T_c(v) = clip(round(v / ĝ_c), 0, 255)."""
    values = np.arange(256, dtype=np.float64)[:, None] / np.asarray(gains, np.float64)[None, :]
    return np.clip(np.rint(values), 0, 255).astype(np.uint8).reshape(256, 1, 3)


def tone_curve(back_values: np.ndarray, frame_values: np.ndarray, bin_px: float, min_count: int):
    """Các điểm (x_k, y_k) của đường cong tông một kênh: x = trung vị nền, y = trung vị frame trong mỗi khoảng độ sáng nền
    rộng `bin_px` có ít nhất `min_count` mẫu; y ép không giảm (y_k ← max(y_0..y_k)). Trả về hai mảng (có thể rỗng)."""
    back_values = np.asarray(back_values, np.float64)
    frame_values = np.asarray(frame_values, np.float64)
    bins = (back_values // bin_px).astype(int)
    xs, ys = [], []
    for k in np.unique(bins):
        inside = bins == k
        if inside.sum() >= min_count:
            xs.append(np.median(back_values[inside]))
            ys.append(np.median(frame_values[inside]))
    if not ys:
        return np.array(xs), np.array(ys)
    return np.array(xs), np.maximum.accumulate(np.array(ys))


def inverse_curve_column(xs: np.ndarray, ys: np.ndarray, gain: float) -> np.ndarray:
    """Cột bảng tra một kênh: T(v) = f⁻¹(v), với f nối các điểm (xs, ys), ngoài khoảng thì f(x) = x·y_mút/x_mút.
    Ít hơn 2 điểm thì quay về phép chia hệ số: T(v) = v / gain."""
    grid = np.arange(256, dtype=np.float64)
    if len(xs) < 2:
        return np.clip(np.rint(grid / gain), 0, 255)
    forward = np.interp(grid, xs, ys)
    forward = np.where(grid < xs[0], grid * ys[0] / xs[0], forward)
    forward = np.where(grid > xs[-1], grid * ys[-1] / xs[-1], forward)
    forward = np.maximum.accumulate(forward) + grid * 1e-6     # tăng ngặt để lấy nghịch đảo bằng nội suy
    return np.clip(np.rint(np.interp(grid, forward, grid)), 0, 255)


def tone_curve_table(frame_samples: np.ndarray, back_samples: np.ndarray, gains: np.ndarray, bin_px: float,
                     min_count: int) -> np.ndarray:
    """Bảng tra (256, 1, 3) chế độ "lut": mỗi kênh là nghịch đảo đường cong tông đo trên các mẫu (N, 3)."""
    columns = []
    for channel in range(3):
        xs, ys = tone_curve(back_samples[:, channel], frame_samples[:, channel], bin_px, min_count)
        columns.append(inverse_curve_column(xs, ys, float(gains[channel])))
    return np.stack(columns, axis=1).astype(np.uint8).reshape(256, 1, 3)


def check_config(cfg: Mapping) -> None:
    """Báo lỗi rõ ràng nếu `detection.exposure` thiếu khóa (không có giá trị mặc định ngầm) hoặc `mode` lạ."""
    missing = [key for key in KEYS if key not in cfg]
    if missing:
        raise KeyError(f"detection.exposure thiếu khóa: {', '.join(missing)}")
    if cfg["mode"] not in MODES:
        raise ValueError(f"detection.exposure.mode phải là một trong {list(MODES)}")


class ExposureCompensator:
    """Đo hệ số sáng từng kênh so với ảnh nền và đưa frame về độ sáng của nền."""

    def __init__(self, cfg: Mapping):
        check_config(cfg)
        self._cfg = cfg
        self._step = int(cfg["sample_step_px"])
        self._dilate = int(cfg["exclude_dilate_px"])
        self._gains = np.ones(3)
        self._table: np.ndarray | None = None   # None = đang trong vùng chết, để nguyên frame

    @property
    def gains(self) -> np.ndarray:
        """Hệ số ĝ hiện tại (B, G, R); bản sao, chỉ để đọc."""
        return self._gains.copy()

    def exclusion(self, masks: list[np.ndarray | None]) -> np.ndarray | None:
        """Vùng loại trừ E trên lưới lấy mẫu: hợp các mask (pixel > 0), nới exclude_dilate_px. None nếu không có mask."""
        present = [m for m in masks if m is not None]
        if not present:
            return None
        union = np.zeros(present[0].shape[:2], np.uint8)
        for mask in present:
            union[mask > 0] = 255
        if self._dilate > 0:
            size = 2 * self._dilate + 1
            union = cv2.dilate(union, cv2.getStructuringElement(cv2.MORPH_RECT, (size, size)))
        return union[::self._step, ::self._step] > 0

    def _samples(self, frame: np.ndarray, background: np.ndarray, excluded: np.ndarray | None):
        """Tập mẫu S: (giá trị frame (N, 3), giá trị nền (N, 3)); None nếu không đủ mẫu kể cả khi bỏ vùng loại trừ."""
        cfg = self._cfg
        frame_s = frame[::self._step, ::self._step].astype(np.float64)
        back_s = background[::self._step, ::self._step].astype(np.float64)
        usable = sample_mask(frame_s, back_s, float(cfg["dark_min"]), float(cfg["bright_max"]))
        min_count = max(1, int(np.ceil(float(cfg["min_valid_share"]) * usable.size)))
        chosen = usable if excluded is None else usable & ~excluded
        if chosen.sum() < min_count:
            chosen = usable
        if chosen.sum() < min_count:
            return None
        return frame_s[chosen], back_s[chosen]

    def compensate(self, frame: np.ndarray, background: np.ndarray, excluded: np.ndarray | None) -> np.ndarray:
        """Cập nhật ĝ từ frame và ảnh nền rồi trả frame đã bù (hoặc chính frame nếu trong vùng chết).

        `excluded`: vùng loại trừ trên lưới (từ `exclusion`), hoặc None.
        """
        cfg = self._cfg
        samples = self._samples(frame, background, excluded)
        if samples is not None:
            measured = channel_gains(*samples)
            self._gains = smooth_gains(self._gains, measured, float(cfg["smoothing"]), float(cfg["gain_min"]), float(cfg["gain_max"]))
        dead_band = float(cfg["dead_band"])
        if in_dead_band(self._gains, dead_band) or (cfg["skip_uniform_darkening"] and uniform_darkening(self._gains, float(cfg["uniform_darkening_spread"]))):
            self._table = None
        elif cfg["mode"] == "lut" and samples is not None:
            self._table = tone_curve_table(*samples, self._gains, float(cfg["lut_bin_px"]), int(cfg["lut_min_count"]))
        else:
            self._table = gain_table(self._gains)
        return self.apply_table(frame)

    def apply_table(self, frame: np.ndarray) -> np.ndarray:
        """Áp lại đúng phép bù của lần `compensate` gần nhất (để cập nhật nền bằng cùng frame đã bù)."""
        return frame if self._table is None else cv2.LUT(frame, self._table)


def make_compensator(detection_cfg: Mapping) -> ExposureCompensator | None:
    """Bộ bù theo `detection.exposure`; None nếu tắt."""
    cfg = detection_cfg["exposure"]
    return ExposureCompensator(cfg) if cfg["enabled"] else None
