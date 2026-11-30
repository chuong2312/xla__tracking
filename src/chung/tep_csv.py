"""Đọc và ghi file CSV kết quả (luôn dùng UTF-8, để chạy được cả trên Windows)."""
import csv
from collections.abc import Iterable, Sequence
from pathlib import Path

# Cột của tracks.csv (một track ở một frame của một camera; box ở tọa độ video gốc).
TRACK_HEADER = ("frame", "track_id", "state", "x", "y", "w", "h", "n_points")

# Cột của detections.csv (một box tìm được ở một frame; area = w × h của box trên ảnh đã ổn định hình).
DETECTION_HEADER = ("frame", "x", "y", "w", "h", "area")

# Cột của bảng danh tính danh_tinh_<biến thể>.csv (QĐ-38): global_id = −1 nghĩa là chưa gán ID chung;
# floor_x_m, floor_y_m là vị trí chân trên sàn (mét), để trống khi chân không đáng tin.
IDENTITY_HEADER = ("frame", "cam", "track_id", "global_id", "state", "floor_x_m", "floor_y_m")

# Cột của global_ids_<biến thể>.csv: mỗi track của mỗi camera một dòng, global_id = ID chung (−1 = không có).
GLOBAL_ID_HEADER = ("cam", "track_id", "global_id")


def write_csv(path: str | Path, header: Sequence[str], rows: Iterable[Sequence]) -> None:
    """Ghi một file CSV: dòng tiêu đề rồi các dòng dữ liệu."""
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def read_dict_rows(path: str | Path) -> list[dict]:
    """Đọc một file CSV có tiêu đề thành danh sách dict (mọi giá trị là chuỗi)."""
    with Path(path).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_csv_rows(path: str | Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    """Đọc CSV, xác thực header bắt buộc; cho phép CSV rỗng chỉ khi vẫn có header."""
    try:
        with Path(path).open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None:
                raise ValueError(f"CSV '{path}' rỗng hoặc thiếu header")
            missing = [name for name in required if name not in reader.fieldnames]
            if missing:
                raise ValueError(f"CSV '{path}' thiếu cột: {', '.join(missing)}")
            return [row for row in reader]
    except OSError as exc:
        raise ValueError(f"Không đọc được CSV '{path}': {exc}") from exc


def int_field(row: dict[str, str], key: str, source: str) -> int:
    """Đọc một cột số nguyên của một dòng CSV; báo lỗi tiếng Việt nêu rõ file nguồn."""
    try:
        return int(row[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Giá trị {key} không hợp lệ trong {source}: {row.get(key)!r}") from exc
