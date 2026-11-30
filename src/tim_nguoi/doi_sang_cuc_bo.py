"""Lọc pixel "chỉ sáng lên cục bộ" khỏi foreground (QĐ-46, docs/19_bu_phoi_sang.md).

Vấn đề: khi cửa ngoài mở, nắng rọi thành vệt trên sàn và hắt lên tường. Các pixel đó SÁNG lên so với nền nhưng
vẫn giữ nguyên vân bề mặt (gạch, vân tường) và màu. Khử bóng của MOG2 chỉ xử lý pixel TỐI hơn nền, nên vệt sáng
bị coi là chuyển động và sinh box giả. Người thật thì khác: che mất nền, nên vân thay đổi.

Cách đo (chỉ xét pixel đang là foreground, trên ảnh xám Y; cửa sổ w×w, tính bằng cv2.blur nên O(N)):
  μ_I, μ_B = trung bình cục bộ;  σ²_I, σ²_B = phương sai cục bộ;  σ_IB = E[I·B] − μ_I·μ_B
  NCC = σ_IB / sqrt(σ²_I · σ²_B)        (tương quan chéo chuẩn hóa, −1…1; 1 = cùng vân, chỉ khác độ sáng)
  r   = μ_I / μ_B                        (tỉ số sáng)
Pixel được trả về nền (đổi sáng) khi cùng lúc:
  - không cháy sáng:  max(I, B) < bright_max          (pixel cháy mất vân, không đo được)
  - sáng lên vừa phải: 1 + brighten_min ≤ r ≤ brighten_max
  - sắc độ giữ nguyên: max_c |I_c/ΣI − B_c/ΣB| ≤ chroma_tol  (nắng trắng không đổi màu; người mặc áo màu thì đổi)
  - giữ vân:  σ_B ≥ texture_min  và  NCC ≥ ncc_min
  - HOẶC mặt phẳng không vân (σ_B < texture_min, ví dụ tường sơn): NCC vô nghĩa, thay bằng luật "r mượt":
    độ lệch chuẩn tương đối của r trong cửa sổ < smooth_max (ranh giới người/nền tạo bước nhảy r).
Đây là phép đo cổ điển (nhân độ sáng giữ nguyên vân), không có trọng số học từ dữ liệu: không phải học máy.
"""
from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np

KEYS = ("enabled", "window", "ncc_min", "brighten_min", "brighten_max", "bright_max", "chroma_tol", "texture_min",
        "flat_rule", "smooth_max")
EPS = 1e-3


def check_config(cfg: Mapping) -> None:
    """Báo lỗi rõ nếu `detection.local_light` thiếu khóa (không có mặc định ngầm)."""
    missing = [key for key in KEYS if key not in cfg]
    if missing:
        raise KeyError(f"detection.local_light thiếu khóa: {', '.join(missing)}")


def _mean(image: np.ndarray, size: int) -> np.ndarray:
    return cv2.blur(image, (size, size), borderType=cv2.BORDER_REPLICATE)


def window_stats(gray_i: np.ndarray, gray_b: np.ndarray, size: int):
    """(μ_I, μ_B, σ_I, σ_B, NCC) cục bộ; ảnh float32 cùng cỡ. NCC = 0 ở nơi σ_I·σ_B ≈ 0 (vô nghĩa)."""
    mu_i, mu_b = _mean(gray_i, size), _mean(gray_b, size)
    var_i = np.maximum(_mean(gray_i * gray_i, size) - mu_i * mu_i, 0.0)
    var_b = np.maximum(_mean(gray_b * gray_b, size) - mu_b * mu_b, 0.0)
    cov = _mean(gray_i * gray_b, size) - mu_i * mu_b
    sigma_i, sigma_b = np.sqrt(var_i), np.sqrt(var_b)
    ncc = np.where(sigma_i * sigma_b > 1.0, cov / np.maximum(sigma_i * sigma_b, EPS), 0.0)
    return mu_i, mu_b, sigma_i, sigma_b, ncc


def chroma_shift(frame: np.ndarray, background: np.ndarray, size: int) -> np.ndarray:
    """max_c |I_c/ΣI − B_c/ΣB| trên ảnh đã làm mượt cửa sổ (lệch sắc độ, 0…1)."""
    blur_i = _mean(frame.astype(np.float32), size)
    blur_b = _mean(background.astype(np.float32), size)
    chroma_i = blur_i / np.maximum(blur_i.sum(axis=2, keepdims=True), EPS)
    chroma_b = blur_b / np.maximum(blur_b.sum(axis=2, keepdims=True), EPS)
    return np.abs(chroma_i - chroma_b).max(axis=2)


def ratio_roughness(gray_i: np.ndarray, gray_b: np.ndarray, size: int) -> np.ndarray:
    """Độ lệch chuẩn tương đối của tỉ số sáng từng pixel trong cửa sổ: σ_r / μ_r (nhỏ = r mượt)."""
    ratio = (gray_i + 1.0) / (gray_b + 1.0)
    mean = _mean(ratio, size)
    var = np.maximum(_mean(ratio * ratio, size) - mean * mean, 0.0)
    return np.sqrt(var) / np.maximum(mean, EPS)


def classify(frame: np.ndarray, background: np.ndarray, cfg: Mapping) -> dict[str, np.ndarray]:
    """Các mặt nạ bool trên cả ảnh: `burnt` (cháy), `flat` (phẳng không vân), `ncc_low`, `ratio_out`, `chroma_bad`,
    `rough` (r không mượt), và kết quả `brightened` (đổi sáng, trả về nền). Chỉ để dùng cho foreground."""
    size = int(cfg["window"])
    gray_i = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_b = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu_i, mu_b, _, sigma_b, ncc = window_stats(gray_i, gray_b, size)
    ratio = mu_i / np.maximum(mu_b, EPS)
    burnt = np.maximum(frame.max(axis=2), background.max(axis=2)) >= float(cfg["bright_max"])
    flat = sigma_b < float(cfg["texture_min"])
    ratio_out = (ratio < 1.0 + float(cfg["brighten_min"])) | (ratio > float(cfg["brighten_max"]))
    chroma_bad = chroma_shift(frame, background, size) > float(cfg["chroma_tol"])
    ncc_low = ncc < float(cfg["ncc_min"])
    rough = ratio_roughness(gray_i, gray_b, size) >= float(cfg["smooth_max"])
    base = ~burnt & ~ratio_out & ~chroma_bad
    textured = base & ~flat & ~ncc_low
    smooth_flat = base & flat & ~rough if cfg["flat_rule"] else np.zeros_like(base)
    return {"burnt": burnt, "flat": flat, "ncc_low": ncc_low, "ratio_out": ratio_out, "chroma_bad": chroma_bad,
            "rough": rough, "brightened": textured | smooth_flat}


class LocalLightFilter:
    """Bộ lọc đổi sáng cục bộ gắn vào mô hình nền."""

    def __init__(self, cfg: Mapping):
        check_config(cfg)
        self._cfg = cfg

    def remove(self, foreground: np.ndarray, frame: np.ndarray, background: np.ndarray) -> np.ndarray:
        """Trả foreground (0/255) đã bỏ các pixel chỉ đổi sáng. `frame` là frame đã bù sáng toàn ảnh, `background` cùng cỡ."""
        if not foreground.any():
            return foreground
        brightened = classify(frame, background, self._cfg)["brightened"]
        return np.where(brightened, 0, foreground).astype(np.uint8)


def make_local_light(detection_cfg: Mapping) -> LocalLightFilter | None:
    """Bộ lọc theo `detection.local_light`; None nếu tắt."""
    cfg = detection_cfg["local_light"]
    return LocalLightFilter(cfg) if cfg["enabled"] else None
