"""Chạy TOÀN BỘ hệ thống trên một cảnh (tối đa 4 camera), gán ID chung, rồi chấm điểm nếu có đáp án.

Cách dùng:
    python chay.py --scene data/canh/epfl_lab4p_c0_c1 [--out outputs/he_thong/epfl_lab4p_c0_c1] [--che-do ca_hai]
                   [--debug-video] [--max-frames N] [--cameras cam_a,cam_c]

Thư mục cảnh cần có cam_a/video.<đuôi>, cam_b/video.<đuôi>… (mp4, avi, mov…; xem data/README.md). Bản đồ sàn lấy từ
camera.json nếu có (src/san/ban_do.py); không có thì chỉ chạy biến thể "ngoai_hinh" (chỉ ngoại hình).
Chế độ gán ID chung (--che-do; mặc định system.mode của config; QĐ-38, QĐ-44):
- truc_tuyen: gán ngay trong lúc các camera chạy từng frame, chỉ dùng frame ≤ t (src/he_thong/truc_tuyen.py);
- ngoai_tuyen: chạy hết video rồi mới gộp đoạn track thành người (src/he_thong/ngoai_tuyen.py);
- ca_hai: bám người MỘT lượt, ra kết quả của cả hai chế độ (bước ID chung không tác động ngược vào bộ bám);
- goc: đường cũ, chỉ ghép một-một cam_a ↔ cam_b (src/he_thong/nhan_dang_cu.py), giữ để so sánh.
Các bước:
1. Mọi camera cùng nhịp, từng frame: tìm người → bám người (src/he_thong/mot_camera.py, dong_bo.py); chế độ trực
   tuyến nhận kết quả từng frame qua một sink.
2. Mỗi camera: nối các đoạn track bị đứt bằng pixel (QĐ-23) → cam_x/tracks_linked.csv. Chế độ ngoại tuyến tự làm bước
   này (cùng kết quả từng byte), các chế độ khác dùng nhan_dang_cu.link_camera.
3. Ngoại tuyến: gộp tracklet mọi camera (Kruskal). goc: nhận dạng lại cam_a ↔ cam_b.
4. summary.json (chấm điểm nếu có đáp án), danh_tinh.json (số liệu ID chung), thoi_gian.json (thời gian từng bước),
   config.yaml (config đã dùng, system.mode = chế độ đã chạy).
"""
from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path

from src.chung.cau_hinh import DEFAULT_CONFIG, load_config
from src.chung.tep_csv import TRACK_HEADER, write_csv
from src.danh_tinh.chi_phi import FLOOR_VARIANT, VARIANTS, usable_variants
from src.he_thong.bao_cao import write_identity_summary, write_run_config, write_summary
from src.danh_tinh.bo_tri_camera import load_layout
from src.he_thong.chay_lai import load_camera, replay_frames
from src.he_thong.canh import Scene, discover, select_cameras
from src.he_thong.dong_bo import run_lockstep
from src.he_thong.ghi_ket_qua import output_sinks
from src.he_thong.mot_camera import CameraProcessor, CameraResult, camera_result
from src.he_thong.ngoai_tuyen import run_offline
from src.he_thong.nhan_dang_cu import CAMERA_PAIR, link_camera, reidentify
from src.he_thong.thoi_gian import TimedSink, timed, write_timing
from src.he_thong.truc_tuyen import OnlineIdentitySink
from src.san.ban_do import FloorMap, load_floor_map

MODES = ("goc", "truc_tuyen", "ngoai_tuyen", "ca_hai")


@dataclass(frozen=True)
class Plan:
    """Một lượt chạy: chế độ, các biến thể ID chung chạy được, bản đồ sàn (None nếu cảnh không có camera.json)."""

    mode: str
    variants: tuple[str, ...]
    floor_map: FloorMap | None

    @property
    def online(self) -> bool:
        return self.mode in ("truc_tuyen", "ca_hai")

    @property
    def offline(self) -> bool:
        return self.mode in ("ngoai_tuyen", "ca_hai")


@dataclass
class Tracked:
    """Kết quả bám người của mọi camera (+ số liệu chế độ trực tuyến nếu có chạy)."""

    results: dict[str, CameraResult]
    heights: dict          # camera → mô hình chiều cao người ở tọa độ video GỐC (hoặc None)
    fps: float
    frames: int
    online: dict | None


def parse_args() -> argparse.Namespace:
    """Đọc tham số dòng lệnh."""
    parser = argparse.ArgumentParser(description="Chạy toàn bộ hệ thống trên một cảnh (1–4 camera) và gán ID chung")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--che-do", choices=MODES, help="chế độ gán ID chung (mặc định: system.mode của config)")
    parser.add_argument("--debug-video", action="store_true")
    parser.add_argument("--max-frames", type=int, help="chỉ xử lý bấy nhiêu frame đầu (chạy thử nhanh)")
    parser.add_argument("--tu-ket-qua", type=Path, help="thư mục kết quả bám người đã có: chỉ chạy lại bước ID chung (nhanh)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cameras", help="chỉ chạy các camera này, cách nhau bằng dấu phẩy, ví dụ cam_a,cam_c (chạy thử nhanh)")
    return parser.parse_args()


def make_plan(scene: Scene, config: dict, mode: str) -> Plan:
    """Chọn biến thể theo bản đồ sàn của cảnh; báo một lần nếu phải bỏ biến thể sàn."""
    if mode not in MODES:
        raise SystemExit(f"Chế độ '{mode}' không hợp lệ, phải là một trong {', '.join(MODES)} (system.mode hoặc --che-do)")
    floor_map = load_floor_map(scene.path, scene.cameras, config["floor_map"])
    variants = tuple(usable_variants(VARIANTS, floor_map is not None))
    if mode != "goc" and FLOOR_VARIANT not in variants:
        print(f"Không có bản đồ sàn (camera.json): bỏ biến thể {FLOOR_VARIANT}, chỉ chạy {', '.join(variants)}.")
    return Plan(mode, variants, floor_map)


def scene_fps(processors: dict[str, CameraProcessor]) -> float:
    """fps cho bước ID chung: của camera đầu tiên theo tên; báo nếu các camera khác fps."""
    first = sorted(processors)[0]
    fps = processors[first].fps
    others = {camera: p.fps for camera, p in sorted(processors.items()) if p.fps != fps}
    if others:
        print(f"Cảnh báo: các camera khác fps ({first}: {fps}; {others}); bước ID chung dùng fps của {first}.")
    return fps


def track_cameras(scene: Scene, out_dir: Path, config: dict, plan: Plan, debug_video: bool, max_frames: int | None,
                  seconds: dict) -> Tracked:
    """Bước C, D trên mọi camera, cùng nhịp từng frame; ghi tracks.csv, detections.csv (và debug.mp4, truc_tuyen/)."""
    with timed(seconds, "bam_nguoi"):
        out_dirs = {camera: out_dir / camera for camera in scene.cameras}
        processors = {camera: CameraProcessor(scene.videos[camera], camera, config, out_dirs[camera]) for camera in scene.cameras}
        heights = {camera: processors[camera].heights for camera in scene.cameras}
        fps = scene_fps(processors)
        csv_sink, sinks = output_sinks(out_dirs, processors, debug_video)
        online = None
        if plan.online:
            sizes = {camera: processors[camera].image_size for camera in scene.cameras}
            online = TimedSink(OnlineIdentitySink(out_dir, plan.variants, fps, sizes, heights, plan.floor_map, config,
                                                  load_layout(scene.path)))
            sinks.append(online)
        frames = run_lockstep(processors, sinks, max_frames)
    if online is not None:
        seconds["bam_nguoi"] -= online.seconds
        seconds["truc_tuyen"] = online.seconds
    results = {camera: camera_result(processors[camera], csv_sink) for camera in scene.cameras}
    return Tracked(results, heights, fps, frames, online.sink.stats if online is not None else None)


def link_all(scene: Scene, out_dir: Path, results: dict[str, CameraResult], config: dict) -> dict[str, list[tuple]]:
    """Nối tracklet từng camera bằng đường cũ (nhan_dang_cu.link_camera), ghi tracks_linked.csv, in số đoạn đã nối."""
    linked = {}
    for camera in scene.cameras:
        linked[camera], mapping = link_camera(str(scene.videos[camera]), results[camera], config)
        write_csv(out_dir / camera / "tracks_linked.csv", TRACK_HEADER, linked[camera])
        merged = sum(old != new for old, new in mapping.items())
        print(f"{camera}: xong, nối {merged} đoạn track bị đứt")
    return linked


def legacy_identities(scene: Scene, out_dir: Path, tracked: Tracked, linked: dict, config: dict) -> dict:
    """Chế độ goc: nhận dạng lại một-một cam_a ↔ cam_b (global_ids_<biến thể>.csv ở gốc); {} nếu thiếu một camera."""
    if not all(camera in scene.cameras for camera in CAMERA_PAIR):
        print("Không đủ cam_a và cam_b: chế độ goc bỏ qua bước nhận dạng lại giữa hai camera.")
        return {}
    return reidentify(scene.path, out_dir, tracked.results, linked, config)


def offline_identities(scene: Scene, out_dir: Path, tracked: Tracked, config: dict, plan: Plan) -> dict:
    """Chế độ ngoại tuyến trên các dòng tracks.csv gốc; tự ghi cam_x/tracks_linked.csv và <out>/ngoai_tuyen/."""
    rows = {camera: result.rows for camera, result in tracked.results.items()}
    sizes = {camera: result.image_size for camera, result in tracked.results.items()}
    return run_offline(out_dir, rows, scene.videos, sizes, tracked.heights, tracked.fps, plan.floor_map, config,
                       plan.variants, load_layout(scene.path))


def print_identities(identities: dict) -> None:
    """Mỗi chế độ, mỗi biến thể một dòng: số người và số ID mỗi camera."""
    for mode, variants in identities.items():
        for variant, stats in variants.items():
            print(f"{mode}/{variant}: {stats['so_nguoi']} người, ID mỗi camera {stats.get('so_id_moi_camera', {})}")


def run_scene(scene: Scene, out_dir: Path, config: dict, mode: str, debug_video: bool = False,
              max_frames: int | None = None) -> dict:
    """Chạy cả hệ thống trên một cảnh ở chế độ `mode`; trả về nội dung danh_tinh.json."""
    config = {**config, "system": {**config["system"], "mode": mode}}
    plan = make_plan(scene, config, mode)
    write_run_config(out_dir, config)
    seconds: dict[str, float] = {}
    tracked = track_cameras(scene, out_dir, config, plan, debug_video, max_frames, seconds)
    identities, global_rows = {}, {}
    if tracked.online is not None:
        identities["truc_tuyen"] = tracked.online
    if plan.offline:
        with timed(seconds, "ngoai_tuyen"):
            identities["ngoai_tuyen"] = offline_identities(scene, out_dir, tracked, config, plan)
    else:
        with timed(seconds, "noi_tracklet"):
            linked = link_all(scene, out_dir, tracked.results, config)
    if mode == "goc":
        with timed(seconds, "goc_nhan_dang_lai"):
            global_rows = legacy_identities(scene, out_dir, tracked, linked, config)
        identities["goc"] = {variant: {"so_nguoi": len({gid for _, _, gid in rows if gid >= 0})}
                             for variant, rows in global_rows.items()}
    write_summary(scene.path, out_dir, tracked.results, global_rows)
    write_identity_summary(out_dir, identities)
    write_timing(out_dir, tracked.frames, seconds)
    print_identities(identities)
    return identities


def rerun_identity(scene: Scene, src_dir: Path, out_dir: Path, config: dict, mode: str) -> dict:
    """Chạy lại CHỈ bước ID chung từ <src_dir>/cam_x/tracks.csv (không bám người lại); ghi vào out_dir.

    Chép tracks.csv, detections.csv, height_model.json sang out_dir cho đủ bộ file; kết quả ID chung phải giống
    từng byte với chạy đầy đủ (chế độ goc không hỗ trợ).
    """
    if mode == "goc":
        raise SystemExit("--tu-ket-qua chỉ dùng với truc_tuyen, ngoai_tuyen, ca_hai")
    config = {**config, "system": {**config["system"], "mode": mode}}
    plan = make_plan(scene, config, mode)
    write_run_config(out_dir, config)
    loaded = {camera: load_camera(src_dir, camera, scene.videos[camera]) for camera in scene.cameras}
    results = {camera: item[0] for camera, item in loaded.items()}
    heights = {camera: item[1] for camera, item in loaded.items()}
    fps = loaded[sorted(loaded)[0]][2]
    for camera in scene.cameras:
        (out_dir / camera).mkdir(parents=True, exist_ok=True)
        for name in ("tracks.csv", "detections.csv", "height_model.json"):
            if (src_dir / camera / name).exists():
                shutil.copyfile(src_dir / camera / name, out_dir / camera / name)
    seconds: dict[str, float] = {}
    identities = {}
    if plan.online:
        with timed(seconds, "truc_tuyen"):
            sizes = {camera: results[camera].image_size for camera in scene.cameras}
            sink = OnlineIdentitySink(out_dir, plan.variants, fps, sizes, heights, plan.floor_map, config,
                                      load_layout(scene.path))
            for frame, frame_results in replay_frames(scene.videos, {c: r.rows for c, r in results.items()}):
                sink.on_frame(frame, frame_results)
            identities["truc_tuyen"] = sink.close()
    if plan.offline:
        tracked = Tracked(results, heights, fps, 0, None)
        with timed(seconds, "ngoai_tuyen"):
            identities["ngoai_tuyen"] = offline_identities(scene, out_dir, tracked, config, plan)
    write_summary(scene.path, out_dir, results, {})
    write_identity_summary(out_dir, identities)
    write_timing(out_dir, 0, seconds)
    print_identities(identities)
    return identities


def main() -> None:
    """Đọc tham số, chạy hệ thống và in báo cáo."""
    args = parse_args()
    config = load_config(args.config)
    out_dir = args.out or Path("outputs/he_thong") / args.scene.name
    scene = select_cameras(discover(args.scene), args.cameras.split(",") if args.cameras else None)
    mode = args.che_do or config["system"]["mode"]
    if args.tu_ket_qua:
        rerun_identity(scene, args.tu_ket_qua, out_dir, config, mode)
        return
    run_scene(scene, out_dir, config, mode, args.debug_video, args.max_frames)


if __name__ == "__main__":
    main()
