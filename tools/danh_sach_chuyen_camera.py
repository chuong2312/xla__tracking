"""Danh sách lượt chuyển camera + clip để người dùng kiểm bằng mắt (QĐ-45, docs/22).

Cách dùng:
    python -m tools.danh_sach_chuyen_camera --run outputs/he_thong/<cảnh> --scene data/canh/<cảnh>
        --che-do ngoai_tuyen|truc_tuyen --bien-the ngoai_hinh|ngoai_hinh_san
        [--out <thư mục>] [--clip-giay 3] [--toi-da N] [--khoang-trong-toi-da 10] [--ca-chong]
    python -m tools.danh_sach_chuyen_camera --doc-danh-gia <chuyen_camera.csv> [...]   # in % đúng

Một lượt chuyển: một ID chung rời camera X rồi xuất hiện ở camera Y ≠ X trong ≤ 10 giây (loại `noi_tiep`);
`--ca-chong` thêm loại `chong` (hai camera cùng thấy người đó cùng lúc). Mỗi lượt ghi một dòng vào chuyen_camera.csv
(cột `danh_gia` để trống: điền dung / sai / khong_ro) và một clip clip_NNN.mp4: nửa trái là camera X quanh frame cuối,
nửa phải là camera Y quanh frame đầu, chạy cùng nhịp; khung màu theo ID chung. Chỉ đọc kết quả của chay.py, không sửa gì.
Cách chọn khi có --toi-da: lấy rải đều theo thứ tự thời gian (chỉ số round(k·(n−1)/(N−1))), không ngẫu nhiên.
box lấy từ cam_x/tracks.csv: cả hai chế độ ghi danh_tinh với track_id GỐC của tracks.csv (giống tools/video_danh_tinh).
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2

from src.cham_diem.chuyen_camera import (MAX_GAP_S, TRANSFER_HEADER, Transfer, build_segments, find_transfers,
                                         pick_even, summarize_ratings, transfer_rows)
from src.chung.doc_frame import FrameReader
from src.chung.tep_csv import read_dict_rows, write_csv
from src.chung.video import camera_video, video_fps
from src.he_thong.canh import CAMERA_NAMES
from src.hien_thi.video_ghep import draw_camera, draw_label, tile
from tools.video_danh_tinh import read_boxes, read_identities

README = """Cách chọn mẫu: các lượt chuyển được sắp theo thời gian (frame_dau); khi có --toi-da N thì lấy N lượt rải đều
(chỉ số round(k*(n-1)/(N-1))), không ngẫu nhiên. Clip_NNN.mp4 ứng với dòng stt = NNN trong chuyen_camera.csv.
Điền cột danh_gia: dung (cùng một người) / sai (hai người khác nhau) / khong_ro. Rồi chạy lại với --doc-danh-gia.
"""


def sightings(mode_dir: Path, variant: str) -> list[tuple[int, str, int, int]]:
    rows = read_dict_rows(mode_dir / f"danh_tinh_{variant}.csv")
    return [(int(r["frame"]), r["cam"], int(r["track_id"]), int(r["global_id"])) for r in rows]


def render_clip(transfer: Transfer, index: int, readers: dict, boxes: dict, fps: float, seconds: float,
                out: Path) -> None:
    """Clip ghép trái (từ) | phải (đến), cửa sổ ±seconds/2 quanh frame cuối / frame đầu, chạy cùng nhịp."""
    half = int(round(seconds * fps / 2))
    sides = [(transfer.cam_from, transfer.last_frame), (transfer.cam_to, transfer.first_frame)]
    writer = None
    for offset in range(-half, half + 1):
        images = []
        for cam, center in sides:
            frame = max(center + offset, 0)
            try:
                image = readers[cam].read(frame)
            except ValueError:
                image = readers[cam].read(center)
                frame = center
            images.append(draw_camera(image, boxes[cam].get(frame, []), cam, frame, 1.0))
        picture = tile(images)
        draw_label(picture, f"luot {index} | ID {transfer.gid} | {transfer.cam_from} -> {transfer.cam_to} | "
                            f"{transfer.kind} {transfer.gap_s:.1f}s", (0, picture.shape[0] - 40), (0, 0, 0), 0.6, 1)
        if writer is None:
            out.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (picture.shape[1], picture.shape[0]))
        writer.write(picture)
    if writer is not None:
        writer.release()


def rate_report(paths: list[str]) -> None:
    for path in paths:
        print(f"== {path}")
        for (mode, variant), e in sorted(summarize_ratings(read_dict_rows(path)).items()):
            pct = "chưa có đánh giá" if e["phan_tram_dung"] is None else f"{e['phan_tram_dung']:.1f}% đúng"
            print(f"{mode}/{variant}: {e['so_dong']} lượt; dung={e['dung']} sai={e['sai']} khong_ro={e['khong_ro']} "
                  f"chua_danh_gia={e['chua_danh_gia']} -> {pct} (trên dung+sai, khong_ro không tính)")


def run(args: argparse.Namespace) -> Path:
    run_dir, scene = Path(args.run), Path(args.scene)
    mode_dir = run_dir / args.che_do
    ident = mode_dir / f"danh_tinh_{args.bien_the}.csv"
    if not ident.exists():
        raise SystemExit(f"Không có {ident}: chế độ/biến thể này chưa được chạy (cảnh thiếu camera.json thì không có ngoai_hinh_san).")
    cameras = [c for c in CAMERA_NAMES if camera_video(scene / c) is not None and (run_dir / c / "tracks.csv").exists()]
    fps = video_fps(camera_video(scene / cameras[0]))
    segments = build_segments(sightings(mode_dir, args.bien_the), fps)
    found = find_transfers(segments, fps, args.khoang_trong_toi_da, args.ca_chong)
    chosen = pick_even(found, args.toi_da)
    out = Path(args.out) if args.out else mode_dir / f"chuyen_camera_{args.bien_the}"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "chuyen_camera.csv", TRANSFER_HEADER, transfer_rows(chosen, args.che_do, args.bien_the))
    (out / "README.txt").write_text(README, encoding="utf-8")
    pairs = Counter(f"{t.cam_from}->{t.cam_to}" for t in found)
    print(f"{args.che_do}/{args.bien_the}: {len(found)} lượt (theo cặp camera: {dict(pairs)}), chọn {len(chosen)}")
    if not args.khong_clip and chosen:
        gids, _floor = read_identities(ident)
        boxes = {c: read_boxes(run_dir / c / "tracks.csv", c, gids) for c in cameras}
        readers = {c: FrameReader(camera_video(scene / c)) for c in cameras}
        for k, transfer in enumerate(chosen, start=1):
            render_clip(transfer, k, readers, boxes, fps, args.clip_giay, out / f"clip_{k:03d}.mp4")
        for reader in readers.values():
            reader.close()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Danh sách lượt chuyển camera + clip kiểm bằng mắt.")
    p.add_argument("--run")
    p.add_argument("--scene")
    p.add_argument("--che-do", default="ngoai_tuyen", choices=("truc_tuyen", "ngoai_tuyen"))
    p.add_argument("--bien-the", default="ngoai_hinh_san", choices=("ngoai_hinh", "ngoai_hinh_san"))
    p.add_argument("--out")
    p.add_argument("--clip-giay", type=float, default=3.0, help="độ dài clip (giây) quanh mỗi đầu của lượt chuyển")
    p.add_argument("--toi-da", type=int, default=None, help="chỉ lấy N lượt rải đều theo thời gian")
    p.add_argument("--khoang-trong-toi-da", type=float, default=MAX_GAP_S, help="khoảng trống tối đa giữa hai đoạn (giây)")
    p.add_argument("--ca-chong", action="store_true", help="thêm lượt loại `chong` (hai camera cùng thấy người đó)")
    p.add_argument("--khong-clip", action="store_true", help="chỉ ghi CSV, không dựng clip")
    p.add_argument("--doc-danh-gia", nargs="+", metavar="CSV", help="đọc cột danh_gia và in phần trăm đúng")
    args = p.parse_args()
    if args.doc_danh_gia:
        rate_report(args.doc_danh_gia)
        return
    if not args.run or not args.scene:
        p.error("cần --run và --scene (hoặc --doc-danh-gia)")
    run(args)


if __name__ == "__main__":
    main()
