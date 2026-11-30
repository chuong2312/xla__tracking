"""So hai thư mục kết quả chay.py để biết có đổi hành vi hay không (kiểm tra sau khi tái cấu trúc code).

Cách dùng:
    python -m tools.so_khop_moc --moc <thư mục kết quả mốc> --moi <thư mục kết quả mới> [--file cam_a/tracks.csv ...]

Với mỗi file, so SHA-256 của hai bản và in một trong ba nhãn:
- GIONG: hai file giống hệt từng byte;
- KHAC: có ở cả hai nhưng nội dung khác;
- THIEU: không có ở thư mục mới.
Mặc định so các file cam_*/tracks.csv, detections.csv, tracks_linked.csv và height_model.json có trong thư mục mốc.
Với --tat-ca: so đệ quy mọi file *.csv và *.json trong thư mục mốc, BỎ QUA config.yaml, thoi_gian.json, log.txt,
khong_dap_an.json, mọi *.mp4 và thư mục do_ben/ (các file đó đổi theo lần chạy hoặc không phải kết quả thuật toán).
Thoát với mã 1 nếu có file KHAC hoặc THIEU, ngược lại mã 0.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

DEFAULT_NAMES = ("tracks.csv", "detections.csv", "tracks_linked.csv", "height_model.json")


def sha256(path: Path) -> str:
    """Mã băm SHA-256 của nội dung file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def default_files(moc: Path) -> list[str]:
    """Các file mặc định có trong thư mục mốc, dạng đường dẫn tương đối (cam_a/tracks.csv, ...)."""
    found = []
    for camera in sorted(moc.glob("cam_*")):
        for name in DEFAULT_NAMES:
            if (camera / name).exists():
                found.append(f"{camera.name}/{name}")
    return found


SKIP_NAMES = ("config.yaml", "thoi_gian.json", "log.txt", "khong_dap_an.json")
SKIP_DIRS = ("do_ben",)


def all_files(moc: Path) -> list[str]:
    """Mọi file *.csv và *.json trong thư mục mốc (đệ quy), trừ các file và thư mục không so (SKIP_NAMES, SKIP_DIRS)."""
    found = []
    for path in sorted(moc.rglob("*")):
        relative = path.relative_to(moc)
        if not path.is_file() or path.suffix not in (".csv", ".json") or path.name in SKIP_NAMES:
            continue
        if any(part in SKIP_DIRS for part in relative.parts[:-1]):
            continue
        found.append(relative.as_posix())
    return found


def compare_file(moc: Path, moi: Path, relative: str) -> str:
    """Nhãn so một file: GIONG, KHAC hoặc THIEU."""
    new_path = moi / relative
    if not new_path.exists():
        return "THIEU"
    return "GIONG" if sha256(moc / relative) == sha256(new_path) else "KHAC"


def main() -> int:
    """In nhãn từng file; trả mã thoát 0 nếu mọi file GIONG."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--moc", type=Path, required=True, help="thư mục kết quả mốc")
    parser.add_argument("--moi", type=Path, required=True, help="thư mục kết quả mới")
    parser.add_argument("--file", action="extend", nargs="+", help="các đường dẫn tương đối cần so (một hoặc nhiều, lặp lại được); mặc định: danh sách chuẩn")
    parser.add_argument("--tat-ca", action="store_true", help="so đệ quy mọi file csv/json trong thư mục mốc")
    args = parser.parse_args()
    files = args.file or (all_files(args.moc) if args.tat_ca else default_files(args.moc))
    if not files:
        print("Không có file nào để so", file=sys.stderr)
        return 1
    labels = {relative: compare_file(args.moc, args.moi, relative) for relative in files}
    for relative, label in labels.items():
        print(f"{label:<5} {relative}")
    return 0 if all(label == "GIONG" for label in labels.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
