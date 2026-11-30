"""Báo cáo cuối lượt chạy: bảng điểm summary.json (khi cảnh có đáp án), số liệu ID chung danh_tinh.json và bản
config đã dùng (thời gian chạy ghi riêng ở thoi_gian.json, src/he_thong/thoi_gian.py).

Lưu config vào cùng thư mục kết quả để sau này biết chắc kết quả đó do bộ tham số nào sinh ra
(khi hiệu chỉnh tham số, mỗi lượt chạy một config khác nhau).
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import yaml

from src.cham_diem.diem_phat_hien import detection_pr
from src.cham_diem.mota_idf1 import mot_metrics
from src.cham_diem.toan_he_thong import evaluate_reid, map_tracks_to_gt, read_pairs


def write_summary(scene_dir: Path, out_dir: Path, results, global_rows) -> None:
    """In và lưu summary.json; chỉ chấm camera có gt_tracking.csv (cảnh chưa có đáp án thì summary rỗng).

    Mỗi camera: precision, recall của bước tìm người, MOTA, IDF1, IDSW trước và sau khi nối tracklet.
    Nhận dạng lại giữa cam_a và cam_b chỉ chấm khi cả hai camera có đáp án và cảnh có gt_reid.csv.
    """
    summary = {}
    mains = {}
    for camera, result in results.items():
        gt_csv = scene_dir / camera / "gt_tracking.csv"
        if not gt_csv.exists():
            continue
        pr = detection_pr(result.detections_csv, gt_csv)
        raw = mot_metrics(result.tracks_csv, gt_csv)
        linked_csv = out_dir / camera / "tracks_linked.csv"
        joined = mot_metrics(linked_csv, gt_csv)
        _, mains[camera] = map_tracks_to_gt(linked_csv, gt_csv)
        summary[camera] = {
            "precision": round(pr["precision"], 3), "recall": round(pr["recall"], 3),
            "truoc_khi_noi": {"MOTA": round(raw["mota"], 3), "IDF1": round(raw["idf1"], 3), "IDSW": raw["idsw"]},
            "sau_khi_noi": {"MOTA": round(joined["mota"], 3), "IDF1": round(joined["idf1"], 3), "IDSW": joined["idsw"]},
        }
    if len(mains) == 2 and (scene_dir / "gt_reid.csv").exists():
        pairs = read_pairs(scene_dir / "gt_reid.csv")
        for variant, rows in global_rows.items():
            summary[f"reid_{variant}"] = evaluate_reid(rows, mains["cam_a"], mains["cam_b"], pairs)["accuracy_str"]
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def write_identity_summary(out_dir: Path, identities: Mapping[str, Mapping[str, Mapping]]) -> Path:
    """Ghi danh_tinh.json = {chế độ: {biến thể: thống kê}} (QĐ-44); tools/hieu_chinh.py đọc file này.

    Thống kê của chế độ truc_tuyen / ngoai_tuyen: src/he_thong/ghi_danh_tinh.write_identity_outputs (+ số lần tách,
    số lần ép ở trực tuyến; số dòng nhường frame ở ngoại tuyến); của chế độ goc: số người của phép ghép một-một.
    KHÔNG có thời gian chạy (để ở thoi_gian.json), để hai lần chạy cùng code, cùng config ra file giống hệt.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "danh_tinh.json"
    path.write_text(json.dumps(identities, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def write_run_config(out_dir: Path, config: Mapping) -> Path:
    """Ghi config đã dùng vào out_dir/config.yaml (UTF-8, giữ nguyên chữ tiếng Việt và thứ tự khóa)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "config.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path
