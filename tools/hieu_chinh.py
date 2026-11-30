"""Hiệu chỉnh tham số: chạy toàn hệ thống với nhiều giá trị tham số, in bảng điểm để so sánh.

CHỈ DÙNG VIDEO THẬT (QĐ-31): mọi cảnh trong data/canh/ (mỗi cảnh là một thư mục có cam_a/video.*).

Cách dùng:
    python -m tools.hieu_chinh                                   # chấm config.yaml hiện tại
    python -m tools.hieu_chinh --set "people_tracker.max_misses=[2, 3, 5]"
    python -m tools.hieu_chinh --set "detection.min_area=[200, 400]" --set "reid.match_threshold=[0.2, 0.4]"
    python -m tools.hieu_chinh --chi-dap-an                      # chỉ chạy cảnh có đáp án (nhanh hơn)

- Mỗi `--set` được thử RIÊNG: chỉ đổi đúng tham số đó, các tham số khác giữ như config.yaml.
  Luôn có thêm một lượt "hien_tai" (config.yaml không đổi) để so.
- Cảnh CÓ đáp án (camera có gt_tracking.csv, do nhóm khoanh bằng tools/khoanh_dap_an.py): in MOTA, IDF1 trung bình
  các camera sau khi nối tracklet, và số người nhận dạng lại đúng (chỉ ngoại hình | ngoại hình + sàn).
  ĐIỂM = (MOTA + IDF1) / 2, càng cao càng tốt.
- Cảnh CHƯA có đáp án: in bài chấm không cần đáp án (QĐ-34, src/cham_diem/khong_dap_an.py) cho từng camera:
  số ID (ít là tốt), phủ người (cao là tốt), track ma (thấp là tốt), cú nhảy (thấp là tốt), track mỗi frame.
  Cảnh có hiệu chỉnh camera thì in thêm kiểm tra ghép hai camera bằng vị trí sàn (QĐ-35) cho từng biến thể:
  số cặp khớp (nhiều là tốt), lệch (ít là tốt), và số "cặp hình học" được ghép đúng.
- Chế độ gán ID chung lấy từ `system.mode` của config từng lượt (truc_tuyen, ngoai_tuyen hoặc ca_hai = cả hai). Với mỗi chế độ
  và biến thể có thêm cột `<cảnh>/<chế độ>/<biến thể>`: số người (danh_tinh.json), ID mỗi camera, phủ, track ma, nhảy,
  khớp/lệch sàn (QĐ-35) và bất biến (đạt hay vi phạm) của bảng danh_tinh.
Kết quả ghi vào outputs/hieu_chinh/<thời gian>/bang_diem.csv, kèm config của từng lượt.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from src.chung.cau_hinh import DEFAULT_CONFIG, load_config

from src.chung.tep_csv import read_dict_rows
from src.chung.video import camera_video, video_fps
from src.cham_diem import do_ben
from tools.cham_khong_dap_an import score_cross_camera, score_mode, score_scene

REAL_MODES = ("truc_tuyen", "ngoai_tuyen")

ROOT = Path(__file__).resolve().parents[1]
SCENE_ROOT = ROOT / "data/canh"


def parse_set(text: str) -> tuple[str, list]:
    """'a.b=[1, 2]' → ('a.b', [1, 2]). Vế phải đọc như YAML; một giá trị đơn cũng được."""
    key, _, raw = text.partition("=")
    values = yaml.safe_load(raw)
    return key.strip(), values if isinstance(values, list) else [values]


def with_value(config: dict, dotted: str, value) -> dict:
    """Bản sao config với khóa dạng 'section.key' (hoặc 'section.sub.key') đổi thành value."""
    result = copy.deepcopy(config)
    node = result
    *parents, last = dotted.split(".")
    for part in parents:
        node = node[part]
    if last not in node:
        raise SystemExit(f"Không có khóa {dotted} trong config.yaml")
    node[last] = value
    return result


def make_variants(config: dict, sets: list[str]) -> list[tuple[str, dict]]:
    """Lượt 'hien_tai' cộng một lượt cho mỗi giá trị của mỗi --set."""
    variants = [("hien_tai", config)]
    for text in sets:
        key, values = parse_set(text)
        variants += [(f"{key}={value}", with_value(config, key, value)) for value in values]
    return variants


def run_scene(config_path: Path, scene: Path, out_dir: Path, threads: int, extra: tuple[str, ...] = ()) -> None:
    """Chạy chay.py cho một cảnh; lỗi thì ghi log để xem lại.

    Mỗi lượt chỉ được dùng `threads` luồng CPU (OpenCV, NumPy), để nhiều lượt chạy song song
    không tranh nhau làm máy quá tải. `extra`: tham số chay.py thêm (--max-frames, --cameras, --chay-them).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OPENCV_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
               PYTHONUTF8="1")  # Windows: in tiếng Việt ra file log không bị lỗi mã hóa
    with (out_dir / "log.txt").open("w", encoding="utf-8") as log:
        subprocess.run([sys.executable, str(ROOT / "chay.py"), "--scene", str(scene), "--out", str(out_dir),
                        "--config", str(config_path), *extra], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)


def scenes() -> list[Path]:
    """Mọi thư mục cảnh trong data/canh có video ở cam_a (cam_b có thể thiếu)."""
    return sorted(path for path in SCENE_ROOT.iterdir() if camera_video(path / "cam_a") is not None) if SCENE_ROOT.is_dir() else []


def pick_scenes(names: list[str]) -> list[Path]:
    """Cảnh được chọn bằng --scene (tên hoặc đường dẫn, lặp được); không chọn gì thì lấy mọi cảnh trong data/canh."""
    if not names:
        return scenes()
    chosen = [Path(n) if Path(n).is_dir() else SCENE_ROOT / n for n in names]
    missing = [str(path) for path in chosen if camera_video(path / "cam_a") is None]
    if missing:
        raise SystemExit(f"Không thấy video cam_a trong cảnh: {', '.join(missing)}")
    return chosen


def chay_extra(args: argparse.Namespace) -> tuple[str, ...]:
    """Tham số thêm truyền cho chay.py: --max-frames, --cameras và chuỗi tự do --chay-them (ví dụ "--che-do goc")."""
    extra: list[str] = []
    if args.max_frames:
        extra += ["--max-frames", str(args.max_frames)]
    if args.cameras:
        extra += ["--cameras", args.cameras]
    return (*extra, *shlex.split(args.chay_them or ""))


def has_answers(scene: Path) -> bool:
    """Cảnh có đáp án: camera A có gt_tracking.csv."""
    return (scene / "cam_a" / "gt_tracking.csv").exists()


def scored_metrics(run_dir: Path, scenes_with_answers: list[Path]) -> dict:
    """MOTA, IDF1 trung bình các camera (sau khi nối) và số người nhận dạng lại đúng, trên cảnh có đáp án."""
    mota, idf1, reid, reid_floor, people = [], [], 0, 0, 0
    for scene in scenes_with_answers:
        summary = json.loads((run_dir / scene.name / "summary.json").read_text(encoding="utf-8"))
        for camera in sorted(key for key in summary if key.startswith("cam_")):
            if "sau_khi_noi" in summary[camera]:
                mota.append(summary[camera]["sau_khi_noi"]["MOTA"])
                idf1.append(summary[camera]["sau_khi_noi"]["IDF1"])
        if "reid_ngoai_hinh" in summary:
            reid += int(summary["reid_ngoai_hinh"].split("/")[0])
            reid_floor += int(summary["reid_ngoai_hinh_san"].split("/")[0])
            people += int(summary["reid_ngoai_hinh"].split("/")[1])
    if not mota:
        return {}
    mean_mota, mean_idf1 = sum(mota) / len(mota), sum(idf1) / len(idf1)
    return {"MOTA": round(mean_mota, 3), "IDF1": round(mean_idf1, 3), "DIEM": round((mean_mota + mean_idf1) / 2, 3),
            "nhan_dang_lai": f"{reid}/{people} | {reid_floor}/{people}"}


def no_answer_scores(run_dir: Path, scene_list: list[Path]) -> dict:
    """Bài chấm không cần đáp án (QĐ-34) của từng camera, và kiểm tra ghép hai camera (QĐ-35) của từng cảnh."""
    result = {}
    for scene in scene_list:
        for camera, values in score_scene(run_dir / scene.name, scene).items():
            for metric in NUMERIC_METRICS:
                if metric in values:
                    result[f"{scene.name}/{camera}/{metric}"] = values[metric]
        for variant, values in score_cross_camera(run_dir / scene.name, scene).items():
            for metric in ("khop", "lech", "khong_kiem_duoc", "bat_duoc", "cap_hinh_hoc"):
                result[f"{scene.name}/{variant}/{metric}"] = values[metric]
    return result


NUMERIC_METRICS = ("so_id", "phu_nguoi", "track_ma", "nhay", "track_moi_frame", "cao_hop_ly")  # cột số của cảnh không đáp án


def do_ben_scores(run_dir: Path, scene_list: list[Path], base_dir: Path | None) -> dict:
    """Chỉ số độ bền suy từ CSV (bản nhẹ, không chạy lại video): `<cảnh>/<cam>/so_id_tho`, `id_moi_max_giay`, `id_xac_nhan_moi_max_giay`,
    và `dong_y_phat_hien` = tỉ lệ detection của lượt gốc (base_dir) được tìm lại ở lượt này, trên MỌI frame (không loại frame bão;
    muốn tách frame yên dùng tools/chan_doan_do_ben --so-voi). Foreground và hệ số sáng cần video nên không có ở đây."""
    result = {}
    for scene in scene_list:
        for camera_dir in sorted((run_dir / scene.name).glob("cam_*")):
            tracks_path = camera_dir / "tracks.csv"
            video = camera_video(scene / camera_dir.name)
            if not tracks_path.exists() or video is None:
                continue
            rows = [(int(r["frame"]), int(r["track_id"]), r["state"]) for r in read_dict_rows(tracks_path)]
            fps, key = video_fps(video), f"{scene.name}/{camera_dir.name}"
            result[f"{key}/so_id_tho"] = len({r[1] for r in rows})
            result[f"{key}/id_moi_max_giay"] = max(do_ben.new_ids_per_second(rows, fps).values(), default=0)
            result[f"{key}/id_xac_nhan_moi_max_giay"] = max(do_ben.new_ids_per_second(rows, fps, True).values(), default=0)
            base = base_dir / scene.name / camera_dir.name / "detections.csv" if base_dir else None
            if base and base.exists() and base != camera_dir / "detections.csv":
                new = read_boxes(camera_dir / "detections.csv")
                old = read_boxes(base)
                result[f"{key}/dong_y_phat_hien"] = round(do_ben.calm_agreement(old, new, sorted(old)), 4)
    return result


def read_boxes(path: Path) -> dict[int, list]:
    """detections.csv → {frame: [(x, y, w, h), ...]}."""
    boxes: dict[int, list] = {}
    for row in read_dict_rows(path):
        boxes.setdefault(int(row["frame"]), []).append(tuple(int(row[k]) for k in "xywh"))
    return boxes


def modes_of(config: dict) -> list[str]:
    """Các chế độ gán ID chung sẽ có kết quả theo `system.mode` (ca_hai = cả hai; thiếu mục thì không có chế độ nào)."""
    mode = (config.get("system") or {}).get("mode")
    if mode == "ca_hai":
        return list(REAL_MODES)
    return [mode] if mode in REAL_MODES else []


def read_identity_stats(run_dir: Path, mode: str, variant: str) -> dict:
    """Thống kê danh_tinh.json của chế độ và biến thể ({} nếu không có)."""
    path = run_dir / "danh_tinh.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get(mode, {}).get(variant, {})


def describe_mode(values: dict, stats: dict, variant: str) -> str:
    """Biến kết quả score_mode của một cảnh thành các ô chữ `<chế độ>/<biến thể>` cho bảng điểm."""
    cross = values.get("hai_camera", {}).get(variant)
    invariant = values["bat_bien"][variant]
    cameras = values["diem"][variant]
    text = f"{stats.get('so_nguoi', invariant['so_nguoi'])} người; "
    text += ", ".join(f"{cam[-1]}: {v['so_id']} ID phủ {v['phu_nguoi']:.2f} ma {v['track_ma']:.2f} nhảy {v['nhay']}" for cam, v in cameras.items())
    if cross:
        text += f"; khớp {cross['khop']} lệch {cross['lech']} ko-kiểm {cross['khong_kiem_duoc']}"
    text += "; bất biến " + ("đạt" if invariant["dat"] else f"VI PHẠM {invariant['so_vi_pham']}")
    return text


def mode_scores(run_dir: Path, scene_list: list[Path], modes: list[str]) -> dict:
    """Cột theo chế độ và biến thể cho cảnh chưa có đáp án: `<cảnh>/<chế độ>/<biến thể>`; bỏ qua chế độ chưa có thư mục."""
    result = {}
    for scene in scene_list:
        for mode in modes:
            if not (run_dir / scene.name / mode).is_dir():
                continue
            values = score_mode(run_dir / scene.name, scene, mode)
            for variant in values["bat_bien"]:
                stats = read_identity_stats(run_dir / scene.name, mode, variant)
                result[f"{scene.name}/{mode}/{variant}"] = describe_mode(values, stats, variant)
    return result


def main() -> None:
    """Chạy mọi lượt song song, in và ghi bảng điểm."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", action="append", default=[], help='ví dụ "people_tracker.max_misses=[5, 10, 20]"')
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--chi-dap-an", action="store_true", help="chỉ chạy các cảnh có đáp án (nhanh hơn)")
    parser.add_argument("--scene", action="append", default=[], help="chỉ chạy cảnh này (tên trong data/canh hoặc đường dẫn); lặp được")
    parser.add_argument("--max-frames", type=int, help="chỉ xử lý bấy nhiêu frame đầu mỗi cảnh (truyền sang chay.py)")
    parser.add_argument("--cameras", help="chỉ chạy các camera này, ví dụ cam_a,cam_b (truyền sang chay.py)")
    parser.add_argument("--chay-them", help='tham số thêm cho chay.py, một chuỗi, ví dụ "--che-do goc"')
    parser.add_argument("--do-ben", action="store_true", help="thêm cột độ bền suy từ CSV (số ID thô, ID mới tối đa mỗi giây, đồng ý với lượt hien_tai)")
    parser.add_argument("--jobs", type=int, default=8, help="số lượt chay.py chạy cùng lúc")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/hieu_chinh" / time.strftime("%Y%m%d_%H%M%S"))
    args = parser.parse_args()
    config = load_config(args.config)
    all_scenes = [scene for scene in pick_scenes(args.scene) if has_answers(scene) or not args.chi_dap_an]
    answered = [scene for scene in all_scenes if has_answers(scene)]
    if not all_scenes:
        raise SystemExit(f"Không có cảnh nào trong {SCENE_ROOT} (xem data/README.md)")
    variants = make_variants(config, args.set)
    jobs = []
    for index, (name, variant_config) in enumerate(variants):
        run_dir = args.out / f"{index:02d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "ten.txt").write_text(name, encoding="utf-8")
        (run_dir / "config.yaml").write_text(yaml.safe_dump(variant_config, allow_unicode=True, sort_keys=False), encoding="utf-8")
        jobs += [(run_dir / "config.yaml", scene, run_dir / scene.name) for scene in all_scenes]
    print(f"{len(variants)} lượt × {len(all_scenes)} cảnh ({len(answered)} cảnh có đáp án), kết quả ở {args.out}", flush=True)
    threads = max(1, (os.cpu_count() or 1) // args.jobs)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(lambda job: run_scene(*job, threads, chay_extra(args)), jobs))
    table = []
    for index, (name, _) in enumerate(variants):
        run_dir = args.out / f"{index:02d}"
        row = {"luot": name, **scored_metrics(run_dir, answered)}
        row.update(no_answer_scores(run_dir, all_scenes))
        unanswered = [scene for scene in all_scenes if not has_answers(scene)]
        row.update(mode_scores(run_dir, unanswered, modes_of(load_config(run_dir / "config.yaml"))))
        if args.do_ben:
            row.update(do_ben_scores(run_dir, all_scenes, args.out / "00"))
        table.append(row)
        print("  ".join(f"{k}={v}" for k, v in row.items()), flush=True)
    with (args.out / "bang_diem.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = list(dict.fromkeys(key for row in table for key in row))  # hợp mọi cột, giữ thứ tự xuất hiện
        writer = csv.DictWriter(stream, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
