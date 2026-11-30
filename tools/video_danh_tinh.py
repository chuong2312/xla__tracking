"""Video để mắt kiểm tra ID chung: mỗi người một màu ở mọi camera, kèm bản đồ sàn nhìn từ trên.

Cách dùng:
    python -m tools.video_danh_tinh --run outputs/he_thong/<cảnh> --scene data/canh/<cảnh>
        [--che-do ngoai_tuyen] [--bien-the ngoai_hinh_san] [--tu-frame A] [--den-frame B] [--max-frames N]
        [--phong K] [--khong-ban-do] [--out <mp4>]

Đọc video cảnh (các camera chạy song song từng frame), cam_x/tracks.csv (box) ghép với
<chế độ>/danh_tinh_<biến thể>.csv (ID chung theo từng frame + vị trí sàn). Chỉ vẽ, không tính toán thuật toán.
Mặc định ghi <run>/<chế độ>/video_danh_tinh_<biến thể>.mp4 (thêm _<A>_<B> khi chọn đoạn) với fps của video gốc.
Các camera khác cỡ được phóng để cùng chiều cao = phong × chiều cao camera thấp nhất; `--phong` mặc định 1 khi
camera rộng nhất ≥ 640 pixel, 2 khi nhỏ hơn (EPFL 360×288). `--tu-frame/--den-frame`: chỉ dựng frame A … B (lấy cả
hai đầu); các frame trước A vẫn được đọc rồi bỏ để chỉ số frame luôn đúng.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2

from src.chung.tep_csv import read_dict_rows
from src.chung.video import camera_video, iter_video, video_fps, video_size
from src.hien_thi.ban_do_tren import TopView, bounds_from_points
from src.he_thong.canh import CAMERA_NAMES
from src.hien_thi.video_ghep import draw_camera, grid_shape, tile

WIDE_PX = 640  # camera rộng từ chừng này pixel trở lên thì không cần phóng ảnh để đọc được chữ


def read_identities(path: Path) -> tuple[dict, dict]:
    """(gid theo (frame, cam, track_id), điểm sàn theo frame → [(gid, cam, x, y)]) từ danh_tinh_<biến thể>.csv."""
    gids: dict[tuple[int, str, int], int] = {}
    floor: dict[int, list[tuple[int, str, float, float]]] = defaultdict(list)
    for row in read_dict_rows(path):
        frame, cam, track = int(row["frame"]), row["cam"], int(row["track_id"])
        gid = int(row["global_id"])
        gids[(frame, cam, track)] = gid
        if row["floor_x_m"] != "" and row["floor_y_m"] != "":
            floor[frame].append((gid, cam, float(row["floor_x_m"]), float(row["floor_y_m"])))
    return gids, floor


def read_boxes(path: Path, camera: str, gids: dict) -> dict[int, list[tuple[int, tuple[int, int, int, int]]]]:
    """Box (x, y, w, h) kèm gid cho từng frame; chỉ lấy track có trong bảng danh tính (track đang sống)."""
    boxes: dict[int, list] = defaultdict(list)
    for row in read_dict_rows(path):
        frame, track = int(row["frame"]), int(row["track_id"])
        key = (frame, camera, track)
        if key in gids:
            box = (int(row["x"]), int(row["y"]), int(row["w"]), int(row["h"]))
            boxes[frame].append((gids[key], box))
    return boxes


def camera_scales(sizes: dict[str, tuple[int, int]], zoom: int | None) -> tuple[dict[str, float], int]:
    """(hệ số phóng từng camera, chiều cao chung của một ô): ô cao = phong × chiều cao camera thấp nhất."""
    if zoom is None:
        zoom = 1 if max(width for width, _ in sizes.values()) >= WIDE_PX else 2
    height = zoom * min(h for _, h in sizes.values())
    return {camera: height / h for camera, (_, h) in sizes.items()}, height


def output_path(args: argparse.Namespace, mode_dir: Path) -> Path:
    """File mp4 đầu ra: --out, hoặc <chế độ>/video_danh_tinh_<biến thể>[_<từ>_<đến>].mp4."""
    if args.out:
        return Path(args.out)
    suffix = ""
    if args.tu_frame or args.den_frame is not None:
        suffix = f"_{args.tu_frame}_{args.den_frame if args.den_frame is not None else 'het'}"
    return mode_dir / f"video_danh_tinh_{args.bien_the}{suffix}.mp4"


def run(args: argparse.Namespace) -> Path:
    """Dựng video; trả đường dẫn mp4."""
    run_dir, scene = Path(args.run), Path(args.scene)
    mode_dir = run_dir / args.che_do
    gids, floor = read_identities(mode_dir / f"danh_tinh_{args.bien_the}.csv")
    cameras = [c for c in CAMERA_NAMES if camera_video(scene / c) is not None and (run_dir / c / "tracks.csv").exists()]
    if not cameras:
        raise SystemExit(f"Không có camera nào vừa có video trong {scene} vừa có tracks.csv trong {run_dir}.")
    boxes = {c: read_boxes(run_dir / c / "tracks.csv", c, gids) for c in cameras}
    streams = {c: iter_video(camera_video(scene / c)) for c in cameras}
    fps = video_fps(camera_video(scene / cameras[0]))
    scales, tile_height = camera_scales({c: video_size(camera_video(scene / c)) for c in cameras}, args.phong)
    out = output_path(args, mode_dir)
    top = None
    if not args.khong_ban_do and floor:   # cảnh không có bản đồ sàn (không có vị trí sàn nào) thì bỏ khung bản đồ
        all_points = [(x, y) for items in floor.values() for _g, _c, x, y in items]
        side = tile_height * grid_shape(len(cameras))[0]  # bản đồ cao bằng phần ghép camera
        top = TopView(bounds_from_points(all_points), (side, side), cameras, int(round(args.vet_giay * fps)))
    writer = None
    count = 0
    while args.max_frames is None or count < args.max_frames:
        frames = [next(streams[c], None) for c in cameras]
        if any(item is None for item in frames):
            break
        index = frames[0][0]
        if index < args.tu_frame:
            continue
        if args.den_frame is not None and index > args.den_frame:
            break
        tiles = [draw_camera(image, boxes[c].get(index, []), c, index, scales[c])
                 for c, (_i, image) in zip(cameras, frames)]
        picture = tile(tiles)
        if top is not None:
            picture = cv2.hconcat([picture, top.render(index, floor.get(index, []))])
        if writer is None:
            out.parent.mkdir(parents=True, exist_ok=True)
            height, width = picture.shape[:2]
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        writer.write(picture)
        count += 1
    if writer is not None:
        writer.release()
    print(f"Đã ghi {count} frame vào {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Video kiểm tra ID chung (màu theo ID, bản đồ sàn nhìn từ trên).")
    parser.add_argument("--run", required=True, help="thư mục kết quả outputs/he_thong/<cảnh>")
    parser.add_argument("--scene", required=True, help="thư mục cảnh data/canh/<cảnh> (lấy video)")
    parser.add_argument("--che-do", default="ngoai_tuyen", choices=("truc_tuyen", "ngoai_tuyen"))
    parser.add_argument("--bien-the", default="ngoai_hinh_san", choices=("ngoai_hinh", "ngoai_hinh_san"))
    parser.add_argument("--tu-frame", type=int, default=0, help="frame đầu tiên được dựng (mặc định 0)")
    parser.add_argument("--den-frame", type=int, default=None, help="frame cuối cùng được dựng, lấy cả frame này (mặc định: hết video)")
    parser.add_argument("--max-frames", type=int, default=None, help="dựng tối đa N frame (tính từ --tu-frame)")
    parser.add_argument("--khong-ban-do", action="store_true", help="không vẽ bản đồ sàn nhìn từ trên")
    parser.add_argument("--phong", type=int, default=None,
                        help="số lần phóng camera thấp nhất (mặc định 1 nếu camera rộng nhất ≥ 640 pixel, ngược lại 2)")
    parser.add_argument("--vet-giay", type=float, default=2.0, help="độ dài vệt đi trên bản đồ (giây)")
    parser.add_argument("--out", default=None, help="file mp4 đầu ra (mặc định trong thư mục chế độ)")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
