"""Dựng thư mục kết quả theo chế độ (<run>/<chế độ>/...) từ các dòng số, cho test và kiểm tra tay công cụ chấm.

Không vẽ ảnh: chỉ ghi CSV theo đúng bố cục của hợp đồng P4 (danh_tinh_<biến thể>.csv, global_ids_<biến thể>.csv,
cam_x/tracks_<biến thể>.csv). Chạy trực tiếp để dựng từ kết quả thật của một lần chay.py:
    python -m tests.dung_che_do <thư mục kết quả chay.py> <thư mục đích> [truc_tuyen|ngoai_tuyen]
"""
from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from src.chung.tep_csv import IDENTITY_HEADER, TRACK_HEADER, read_dict_rows
from src.chung.tep_csv import write_csv as _write_csv
from src.chung.trang_thai import ACTIVE_STATES

GidOf = Callable[[str, int, int], int]  # (camera, track_id, frame) -> global_id (−1 = chưa có)


def write_csv(path, header, rows) -> None:
    """write_csv của dự án, thêm tạo thư mục cha."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    _write_csv(path, header, rows)


def write_mode_run(run_dir: Path, mode: str, camera_rows: Mapping[str, Sequence[tuple]], gid_of: GidOf,
                   variants: Sequence[str], detections: Mapping[str, Sequence[tuple]] | None = None) -> None:
    """Ghi cam_x/tracks.csv (+ detections.csv) và thư mục chế độ cho mọi biến thể, gid lấy từ `gid_of`.

    Dòng track: (frame, track_id, state, x, y, w, h, n_points). detections mặc định là các hộp của dòng confirmed.
    """
    mode_dir = run_dir / mode
    for camera, rows in camera_rows.items():
        write_csv(run_dir / camera / "tracks.csv", TRACK_HEADER, rows)
        boxes = (detections or {}).get(camera) or [(r[0], r[3], r[4], r[5], r[6], r[5] * r[6]) for r in rows if r[2] == "confirmed"]
        write_csv(run_dir / camera / "detections.csv", ("frame", "x", "y", "w", "h", "area"), boxes)
    for variant in variants:
        identity, votes, relabelled = [], {}, {camera: [] for camera in camera_rows}
        for camera in sorted(camera_rows):
            for row in sorted(camera_rows[camera], key=lambda r: (r[0], r[1])):
                frame, track_id, state = row[0], row[1], row[2]
                gid = gid_of(camera, track_id, frame) if state in ACTIVE_STATES else -1
                if state in ACTIVE_STATES:
                    identity.append((frame, camera, track_id, gid, state, "", ""))
                    votes.setdefault((camera, track_id), Counter())[gid] += 1
                new_id = gid if gid >= 0 else -(track_id + 1)
                relabelled[camera].append((frame, new_id, *row[2:]))
        identity.sort(key=lambda r: (r[0], r[1], r[2]))
        write_csv(mode_dir / f"danh_tinh_{variant}.csv", IDENTITY_HEADER, identity)
        write_csv(mode_dir / f"global_ids_{variant}.csv", ("cam", "track_id", "global_id"),
                  [(cam, tid, _majority(counter)) for (cam, tid), counter in sorted(votes.items())])
        for camera, rows in relabelled.items():
            write_csv(mode_dir / camera / f"tracks_{variant}.csv", TRACK_HEADER, rows)


def _majority(counter: Counter) -> int:
    """gid mang nhiều frame nhất; hòa thì gid nhỏ hơn."""
    return sorted(counter.items(), key=lambda item: (-item[1], item[0]))[0][0]


def from_baseline(source: Path, target: Path, mode: str = "ngoai_tuyen") -> None:
    """Dựng thư mục chế độ từ cam_*/tracks.csv thật: gid = id track gốc (ánh xạ đồng nhất)."""
    cameras, detections = {}, {}
    for path in sorted(source.glob("cam_*")):
        cameras[path.name] = [(int(r["frame"]), int(r["track_id"]), r["state"], *(int(r[k]) for k in "xywh"), int(r["n_points"]))
                              for r in read_dict_rows(path / "tracks.csv")]
        detections[path.name] = [tuple(int(r[k]) for k in ("frame", "x", "y", "w", "h", "area"))
                                 for r in read_dict_rows(path / "detections.csv")]
    write_mode_run(target, mode, cameras, lambda camera, track_id, frame: track_id, ("ngoai_hinh", "ngoai_hinh_san"), detections)


if __name__ == "__main__":
    from_baseline(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:4])
