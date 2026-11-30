"""Kiểm thử thước đo độ bền (src/cham_diem/do_ben.py): chỉ dùng con số, không có ảnh."""
import math

import pytest

from src.cham_diem.do_ben import burst_windows, calm_agreement, calm_frames, new_ids_per_second, per_second


def test_per_second_mean_and_max():
    values = [0.0, 1.0, 0.5, 0.5, 2.0]
    assert per_second(values, 2, "mean") == [0.5, 0.5, 2.0]
    assert per_second(values, 2, "max") == [1.0, 0.5, 2.0]
    assert per_second([], 30) == []


def test_per_second_skips_nan_and_rejects_unknown():
    result = per_second([math.nan, 2.0, math.nan, math.nan], 2)
    assert result[0] == 2.0 and math.isnan(result[1])
    with pytest.raises(ValueError):
        per_second([1.0], 1, "median")


def test_burst_windows():
    assert burst_windows([0.0, 0.5, 0.9, 0.1, 0.3]) == [(1, 2), (4, 4)]
    assert burst_windows([0.2, 0.1]) == []
    assert burst_windows([math.nan, 0.5]) == [(1, 1)]


def test_new_ids_per_second():
    rows = [(0, 1, "tentative"), (3, 1, "confirmed"), (4, 2, "tentative"), (5, 3, "lost"), (9, 3, "confirmed")]
    assert new_ids_per_second(rows, 5) == {0: 2, 1: 1}
    assert new_ids_per_second(rows, 5, confirmed_only=True) == {0: 1, 1: 1}


def test_calm_frames_and_agreement():
    assert calm_frames(10, 1, [(4, 5)], margin_s=1) == [0, 1, 2, 7, 8, 9]
    base = {0: [(0, 0, 10, 10), (50, 50, 10, 10)], 1: [(0, 0, 10, 10)]}
    new = {0: [(1, 0, 10, 10)], 1: []}
    assert calm_agreement(base, new, [0, 1]) == pytest.approx(1 / 3)
    assert calm_agreement(base, new, [5]) == 1.0


def test_so_khop_moc_tat_ca(tmp_path):
    from tools.so_khop_moc import all_files, compare_file
    moc, moi = tmp_path / "moc", tmp_path / "moi"
    for root in (moc, moi):
        (root / "cam_a").mkdir(parents=True)
        (root / "do_ben" / "cam_a").mkdir(parents=True)
        (root / "cam_a" / "tracks.csv").write_text("a\n1\n", encoding="utf-8")
        (root / "summary.json").write_text("{}", encoding="utf-8")
        (root / "config.yaml").write_text("x: 1", encoding="utf-8")
        (root / "log.txt").write_text("l", encoding="utf-8")
        (root / "debug.mp4").write_bytes(b"0")
        (root / "do_ben" / "cam_a" / "do_ben.json").write_text("{}", encoding="utf-8")
    assert all_files(moc) == ["cam_a/tracks.csv", "summary.json"]
    (moi / "cam_a" / "tracks.csv").write_text("a\n2\n", encoding="utf-8")
    assert compare_file(moc, moi, "cam_a/tracks.csv") == "KHAC"
    assert compare_file(moc, moi, "summary.json") == "GIONG"


def test_hieu_chinh_cot_so_nhieu_camera_va_do_ben(tmp_path):
    import argparse
    import json
    from tools.hieu_chinh import chay_extra, do_ben_scores, scored_metrics
    from du_lieu_that import LAB4P, need
    scene = need(LAB4P)
    run = tmp_path / scene.name
    summary = {c: {"sau_khi_noi": {"MOTA": 0.5, "IDF1": 0.7}} for c in ("cam_a", "cam_b", "cam_c")}
    run.mkdir()
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    result = scored_metrics(tmp_path, [scene])
    assert result["MOTA"] == 0.5 and result["IDF1"] == 0.7 and result["DIEM"] == 0.6
    camera = run / "cam_a"
    camera.mkdir()
    rows = ["frame,track_id,state,x,y,w,h,n_points"] + [f"{f},{t},confirmed,0,0,10,10,1" for t in (1, 2) for f in range(t * 30, t * 30 + 5)]
    (camera / "tracks.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    scores = do_ben_scores(tmp_path, [scene], None)
    assert scores[f"{scene.name}/cam_a/so_id_tho"] == 2
    assert scores[f"{scene.name}/cam_a/id_moi_max_giay"] == 1
    args = argparse.Namespace(max_frames=50, cameras="cam_a,cam_c", chay_them="--che-do goc")
    assert chay_extra(args) == ("--max-frames", "50", "--cameras", "cam_a,cam_c", "--che-do", "goc")


def test_cham_khong_dap_an_nhieu_camera(tmp_path):
    """Cảnh nhiều camera không có camera.json (meva): chấm đủ mọi camera của cảnh; không kiểm ghép sàn.

    Danh sách camera đọc từ thư mục cảnh (QĐ-48 đã bỏ cam_c).
    """
    from du_lieu_that import ROOT, need
    from tools.cham_khong_dap_an import find_cameras, score_cross_camera, score_scene
    scene = need(ROOT / "data/canh/meva_truong_hoc")
    cameras = sorted(path.name for path in scene.glob("cam_*"))
    for index, camera in enumerate(cameras):
        folder = tmp_path / camera
        folder.mkdir()
        track_rows = ["frame,track_id,state,x,y,w,h,n_points"] + [f"{f},1,confirmed,{100 + f},50,30,90,5" for f in range(20 + index)]
        det_rows = ["frame,x,y,w,h,area"] + [f"{f},{100 + f},50,30,90,2700" for f in range(20 + index)]
        (folder / "tracks_linked.csv").write_text("\n".join(track_rows) + "\n", encoding="utf-8")
        (folder / "detections.csv").write_text("\n".join(det_rows) + "\n", encoding="utf-8")
    assert find_cameras(tmp_path) == cameras
    result = score_scene(tmp_path, scene)
    assert set(result) == set(cameras)
    assert all(card["so_id"] == 1 and card["phu_nguoi"] == 1.0 and card["track_ma"] == 0.0 for card in result.values())
    assert score_cross_camera(tmp_path, scene) == {}
