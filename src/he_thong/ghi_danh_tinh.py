"""Ghi kết quả gán ID chung của một chế độ, một biến thể ra <out>/<chế độ>/ (dùng được cho cả hai chế độ, QĐ-38).

Đầu vào là các dòng danh tính (cột IDENTITY_HEADER: frame, cam, track_id, global_id, state, floor_x_m, floor_y_m,
global_id −1 = chưa có ID chung) và các dòng tracks.csv GỐC của từng camera. Ghi ra:
- danh_tinh_<biến thể>.csv: chính các dòng danh tính, sắp theo (frame, cam, track_id);
- global_ids_<biến thể>.csv (cam, track_id, global_id): mỗi track gốc một dòng, global_id là ID chung mà track mang
  ở NHIỀU frame nhất (hòa thì ID nhỏ hơn; chưa bao giờ có thì −1), sắp theo (cam, track_id);
- cam_x/tracks_<biến thể>.csv: đúng các dòng tracks.csv (cùng thứ tự), track_id thay bằng ID chung của dòng đó.
  Dòng không có ID chung (−1, tentative, lost) mang ID riêng −(track_id + 1): track chưa gán vẫn được bảng chấm
  QĐ-34 đếm là một ID riêng, nên bỏ trống không làm số ID trông ít đi.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from src.chung.tep_csv import GLOBAL_ID_HEADER, IDENTITY_HEADER, TRACK_HEADER, write_csv
from src.chung.trang_thai import ACTIVE_STATES


def global_id_rows(rows: Sequence[tuple]) -> list[tuple]:
    """(cam, track_id, global_id) cho mọi track có trong bảng danh tính (xem đầu file)."""
    tallies: dict[tuple[str, int], Counter] = defaultdict(Counter)
    for _, camera, track_id, gid, *_ in rows:
        tally = tallies[(camera, track_id)]
        if gid >= 0:
            tally[gid] += 1
    result = []
    for (camera, track_id), tally in sorted(tallies.items()):
        gid = min(tally, key=lambda g: (-tally[g], g)) if tally else -1
        result.append((camera, track_id, gid))
    return result


def relabel_tracks(camera: str, track_rows: Sequence[tuple], rows: Sequence[tuple]) -> list[tuple]:
    """Các dòng tracks.csv của `camera` với track_id thay bằng ID chung (hoặc ID riêng −(track_id + 1))."""
    gid_at = {(track_id, frame): gid for frame, cam, track_id, gid, *_ in rows if cam == camera}
    result = []
    for row in track_rows:
        gid = gid_at.get((row[1], row[0]), -1)
        result.append((row[0], gid if gid >= 0 else -(row[1] + 1), *row[2:]))
    return result


def write_identity_outputs(mode_dir: Path, variant: str, rows: Sequence[tuple],
                           camera_rows: Mapping[str, Sequence[tuple]]) -> dict:
    """Ghi ba loại file của một biến thể; trả về thống kê (ghi vào danh_tinh.json, xem camera_stats).

    so_nguoi: số ID chung khác nhau; so_track_cuc_bo: số track (cam, track_id) có trong bảng danh tính.
    """
    mode_dir = Path(mode_dir)
    mode_dir.mkdir(parents=True, exist_ok=True)
    write_csv(mode_dir / f"danh_tinh_{variant}.csv", IDENTITY_HEADER, rows)
    main = global_id_rows(rows)
    write_csv(mode_dir / f"global_ids_{variant}.csv", GLOBAL_ID_HEADER, main)
    relabelled = {}
    for camera in sorted(camera_rows):
        relabelled[camera] = relabel_tracks(camera, camera_rows[camera], rows)
        (mode_dir / camera).mkdir(parents=True, exist_ok=True)
        write_csv(mode_dir / camera / f"tracks_{variant}.csv", TRACK_HEADER, relabelled[camera])
    return {
        "so_nguoi": len({row[3] for row in rows if row[3] >= 0}),
        "so_track_cuc_bo": len({(row[1], row[2]) for row in rows}),
        **camera_stats(rows, main, relabelled),
    }


def camera_stats(rows: Sequence[tuple], main: Sequence[tuple], relabelled: Mapping[str, Sequence[tuple]]) -> dict:
    """Số liệu theo từng camera (mọi camera có tracks.csv, kể cả camera chưa có dòng danh tính nào):

    - so_id_moi_camera: số ID khác nhau ở các dòng track đang sống của tracks_<biến thể>.csv (như so_id của QĐ-34);
    - so_gid_moi_camera: số ID chung (≥ 0) khác nhau đã xuất hiện ở camera đó;
    - track_chua_gan_moi_camera: số track chưa từng mang ID chung (global_id −1 trong global_ids);
    - ty_le_dong_co_gid_moi_camera: số dòng danh tính có ID chung / số dòng danh tính (0 khi không có dòng nào).
    """
    cameras = sorted(relabelled)
    gids: dict[str, set[int]] = {camera: set() for camera in cameras}
    assigned = Counter(row[1] for row in rows if row[3] >= 0)
    total = Counter(row[1] for row in rows)
    for row in rows:
        if row[3] >= 0:
            gids[row[1]].add(row[3])
    return {
        "so_id_moi_camera": {c: len({r[1] for r in relabelled[c] if r[2] in ACTIVE_STATES}) for c in cameras},
        "so_gid_moi_camera": {camera: len(gids[camera]) for camera in cameras},
        "track_chua_gan_moi_camera": {c: sum(cam == c and gid < 0 for cam, _, gid in main) for c in cameras},
        "ty_le_dong_co_gid_moi_camera": {c: round(assigned[c] / total[c], 3) if total[c] else 0.0 for c in cameras},
    }
