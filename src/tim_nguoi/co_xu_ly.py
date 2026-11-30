"""Độ phân giải xử lý: thu nhỏ khung MỘT LẦN ở đầu vào (QĐ-42).

Vấn đề: mọi ngưỡng pixel của hệ thống (min_area, max_area, kernel hình thái, bin_px, exclude_margin_px...)
được hiệu chỉnh cho ảnh EPFL 360×288. Video 1280×720 có người đứng gần lớn hơn max_area (bị bỏ mất),
còn nhiễu nén nhỏ lọt qua min_area. Nhân từng ngưỡng với hệ số thu phóng (diện tích theo s², kernel
theo s...) dễ sai; thu nhỏ ảnh một lần thì mọi ngưỡng giữ nguyên nghĩa của thang EPFL.

Công thức (W, H là cỡ gốc, `max_width` lấy từ config):
    s = min(1, max_width / W)            (max_width ≤ 0: không thu nhỏ, s = 1)
    W_p = round(W·s),  H_p = round(H·s)
    s_x = W_p / W,  s_y = H_p / H        (hai hệ số riêng để tọa độ về gốc không lệch do làm tròn)
Thu nhỏ bằng INTER_AREA (trung bình theo vùng) nên còn làm mịn nhiễu nén.

Khi s = 1 mọi hàm ở đây trả về ĐÚNG đối tượng/hàm cũ (frame không sao chép, box đi qua
Stabilizer.to_original hoặc tuple), nên kết quả giữ nguyên từng byte so với trước khi có module này.

Thứ tự: frame gốc → thu nhỏ → ổn định hình → tìm/bám người. Box trả ra được đổi về tọa độ gốc.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.tim_nguoi.bang_chieu_cao import HeightTable
from src.tim_nguoi.chieu_cao import HeightModel, save

INTERPOLATIONS = {"area": cv2.INTER_AREA, "linear": cv2.INTER_LINEAR}


@dataclass(frozen=True)
class ProcessingSize:
    """Cỡ gốc và cỡ xử lý của một camera, kèm các phép đổi tọa độ giữa hai cỡ."""

    native: tuple[int, int]       # (rộng, cao) video gốc
    processed: tuple[int, int]    # (rộng, cao) sau khi thu nhỏ
    interpolation: int = cv2.INTER_AREA

    @classmethod
    def from_config(cls, native_size: Sequence[int], cfg: Mapping) -> "ProcessingSize":
        """Tính cỡ xử lý từ section `processing` (max_width, interpolation)."""
        width, height = int(native_size[0]), int(native_size[1])
        max_width = int(cfg["max_width"])
        scale = 1.0 if max_width <= 0 or width <= max_width else max_width / width
        processed = (width, height) if scale == 1.0 else (round(width * scale), round(height * scale))
        return cls((width, height), processed, INTERPOLATIONS[str(cfg["interpolation"])])

    @property
    def is_identity(self) -> bool:
        """Không thu nhỏ."""
        return self.processed == self.native

    @property
    def scale(self) -> tuple[float, float]:
        """(s_x, s_y) = (W_p / W, H_p / H)."""
        return self.processed[0] / self.native[0], self.processed[1] / self.native[1]

    def shrink(self, frame: np.ndarray) -> np.ndarray:
        """Thu nhỏ frame; không thu nhỏ thì trả về chính frame (không sao chép)."""
        if self.is_identity:
            return frame
        return cv2.resize(frame, self.processed, interpolation=self.interpolation)

    def box_to_native(self, box: Sequence[float], stabilizer=None) -> tuple[int, int, int, int]:
        """Đổi box (x, y, w, h) từ tọa độ xử lý (đã ổn định) về tọa độ video gốc.

        4 góc → M⁻¹ của ổn định hình (nếu có) → chia (s_x, s_y) → min/max → làm tròn MỘT lần
        (gọi to_original rồi chia sẽ làm tròn hai lần, lệch tới 1–2 px).
        """
        if self.is_identity:
            return stabilizer.to_original(box) if stabilizer is not None else tuple(box)
        x, y, w, h = box
        corners = np.array([[x, y], [x + w, y], [x, y + h], [x + w, y + h]], dtype=np.float64)
        if stabilizer is not None:
            inverse = cv2.invertAffineTransform(stabilizer.matrix)
            corners = corners @ inverse[:, :2].T + inverse[:, 2]
        corners = corners / np.array(self.scale)
        left, top = corners.min(axis=0)
        right, bottom = corners.max(axis=0)
        return int(round(left)), int(round(top)), int(round(right - left)), int(round(bottom - top))

    def height_model_to_native(self, model: HeightModel | None) -> HeightModel | None:
        """Mô hình chiều cao từ tọa độ xử lý sang tọa độ gốc.

        h_p = a·y_p + b với y_p = s_y·y, h_p = s_y·h  ⇒  h = a·y + b/s_y (a′ = a, b′ = b/s_y);
        điểm (y, h) thành (y/s_y, h/s_y). Độ lệch tương đối là tỉ lệ nên không đổi.
        """
        if model is None or self.is_identity:
            return model
        s_y = self.scale[1]
        points = [(y / s_y, h / s_y) for y, h in model.points]
        return HeightModel(model.a, model.b / s_y, points, model.residual)


def height_table_to_native(table: HeightTable | None, processing: "ProcessingSize") -> HeightTable | None:
    """Bảng chiều cao dự phòng từ tọa độ xử lý sang tọa độ gốc: điểm (y, h) thành (y/s_y, h/s_y), bin_px chia s_y."""
    if table is None or processing.is_identity:
        return table
    s_y = processing.scale[1]
    return HeightTable([(y / s_y, h / s_y) for y, h in table.points], table.bin_px / s_y, table.min_ratio)


def save_height_table(table: HeightTable, path: Path, processing: "ProcessingSize") -> None:
    """Ghi height_table.json (tọa độ gốc): các điểm (y_chân, chiều cao), bin_px, tỉ lệ tối thiểu; `he_so_thu_nho` khi có thu nhỏ."""
    data = {"points": table.points, "bin_px": table.bin_px, "fallback_min_height_ratio": table.min_ratio}
    if not processing.is_identity:
        data["he_so_thu_nho"] = list(processing.scale)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def save_height_tier(tier: str, path: Path) -> None:
    """Ghi height_tier.json: bậc ước lượng chiều cao đã dùng của camera (để báo cáo đọc lại)."""
    path.write_text(json.dumps({"bac": tier}, indent=2, ensure_ascii=False), encoding="utf-8")


def save_height_model(model: HeightModel, path: Path, processing: ProcessingSize) -> None:
    """Ghi height_model.json (tọa độ gốc); thêm khóa `he_so_thu_nho` [s_x, s_y] CHỈ khi có thu nhỏ."""
    save(model, path)
    if processing.is_identity:
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    data["he_so_thu_nho"] = list(processing.scale)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
