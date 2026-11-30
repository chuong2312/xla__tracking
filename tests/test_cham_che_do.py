"""Kiểm thử công cụ chấm theo chế độ (tools/cham_khong_dap_an.py --che-do, tools/hieu_chinh.py), P4e.

Dựng thư mục kết quả bằng các dòng số (tests/dung_che_do.py), không vẽ ảnh. Test cần hiệu chỉnh camera và video
của cảnh thật để biết cỡ ảnh, nên bị bỏ qua khi thiếu dữ liệu.
"""
import argparse
import json

from dung_che_do import write_mode_run
from du_lieu_that import LAB4P, need
from src.cham_diem.khong_dap_an import scorecard
from tools.cham_khong_dap_an import check_invariants, main_mode, mode_variants, score_mode
from tools.hieu_chinh import describe_mode, mode_scores, modes_of, read_identity_stats

VARIANTS = ("ngoai_hinh", "ngoai_hinh_san")


def _rows(track_id, frames, x, state="confirmed"):
    return [(f, track_id, state, x + f, 40, 40, 150, 20) for f in frames]


def _camera_rows():
    """cam_a: track 1 (frame 0-29) rồi track 2 (30-59) là cùng một người; cam_b: track 1 suốt 0-59; track 9 ở cam_a là người khác."""
    a = _rows(1, range(30), 100) + _rows(2, range(30, 60), 100) + _rows(9, range(60), 200) + _rows(3, range(5), 10, "lost")
    b = _rows(1, range(60), 100)
    return {"cam_a": a, "cam_b": b}


def _gid(camera, track_id, frame):
    if (camera, track_id) in {("cam_a", 1), ("cam_a", 2), ("cam_b", 1)}:
        return 5
    return 6 if (camera, track_id) == ("cam_a", 9) else -1


def test_check_invariants_ok_and_failures(tmp_path):
    write_mode_run(tmp_path, "ngoai_tuyen", _camera_rows(), _gid, VARIANTS)
    path = tmp_path / "ngoai_tuyen" / "danh_tinh_ngoai_hinh.csv"
    ok = check_invariants(path, "ngoai_tuyen")
    assert ok["dat"] and ok["so_nguoi"] == 2 and ok["so_track_cuc_bo"] == 4
    assert check_invariants(path, "ngoai_tuyen", max_people=1)["dat"] is False
    write_mode_run(tmp_path, "ngoai_tuyen", _camera_rows(), lambda c, t, f: 5 if c == "cam_a" else -1, VARIANTS)
    bad = check_invariants(path, "ngoai_tuyen")
    assert not bad["dat"] and bad["trung_gid_trong_frame"] > 0


def test_many_gids_per_track_only_an_error_offline(tmp_path):
    write_mode_run(tmp_path, "truc_tuyen", _camera_rows(), lambda c, t, f: 1 + (t % 2) + 2 * (f >= 10), VARIANTS)
    path = tmp_path / "truc_tuyen" / "danh_tinh_ngoai_hinh.csv"
    assert check_invariants(path, "truc_tuyen")["track_nhieu_gid"] > 0
    assert check_invariants(path, "ngoai_tuyen")["dat"] is False


def test_scorecard_reads_explicit_paths(tmp_path):
    write_mode_run(tmp_path, "ngoai_tuyen", _camera_rows(), _gid, VARIANTS)
    tracks = tmp_path / "ngoai_tuyen" / "cam_a" / "tracks_ngoai_hinh.csv"
    card = scorecard(tmp_path / "ngoai_tuyen" / "cam_a", None, 288, detections_path=tmp_path / "cam_a" / "detections.csv", tracks_path=tracks)
    assert card["so_id"] == 2  # gid 5 (hai track gộp) và gid 6; track "lost" không tính
    assert card["nhay"] == 0


def test_score_mode_end_to_end_with_shared_gid(tmp_path):
    scene = need(LAB4P)
    write_mode_run(tmp_path, "ngoai_tuyen", _camera_rows(), _gid, VARIANTS)
    assert mode_variants(tmp_path / "ngoai_tuyen") == list(VARIANTS)
    result = score_mode(tmp_path, scene, "ngoai_tuyen")
    assert set(result["diem"]) == set(VARIANTS) and set(result["diem"]["ngoai_hinh"]) == {"cam_a", "cam_b"}
    assert result["diem"]["ngoai_hinh"]["cam_a"]["so_id"] == 2
    assert result["hai_camera"]["ngoai_hinh"]["ghep"] == 2  # track 1 và 2 của cam_a, mỗi cái cặp với track 1 của cam_b
    assert result["bat_bien"]["ngoai_hinh"]["dat"] is True
    main_mode(argparse.Namespace(run=tmp_path, scene=scene, che_do="ngoai_tuyen", max_nguoi=-1))
    saved = json.loads((tmp_path / "ngoai_tuyen" / "khong_dap_an.json").read_text(encoding="utf-8"))
    assert saved["bat_bien"]["ngoai_hinh_san"]["so_nguoi"] == 2


def test_hieu_chinh_modes_and_columns(tmp_path):
    assert modes_of({"system": {"mode": "ca_hai"}}) == ["truc_tuyen", "ngoai_tuyen"]
    assert modes_of({"system": {"mode": "truc_tuyen"}}) == ["truc_tuyen"]
    assert modes_of({}) == []
    scene = need(LAB4P)
    run = tmp_path / scene.name
    write_mode_run(run, "ngoai_tuyen", _camera_rows(), _gid, VARIANTS)
    (run / "danh_tinh.json").write_text(json.dumps({"ngoai_tuyen": {"ngoai_hinh": {"so_nguoi": 2}}}), encoding="utf-8")
    assert read_identity_stats(run, "ngoai_tuyen", "ngoai_hinh") == {"so_nguoi": 2}
    assert read_identity_stats(run, "truc_tuyen", "ngoai_hinh") == {}
    columns = mode_scores(tmp_path, [scene], ["truc_tuyen", "ngoai_tuyen"])
    assert set(columns) == {f"{scene.name}/ngoai_tuyen/{v}" for v in VARIANTS}
    cell = columns[f"{scene.name}/ngoai_tuyen/ngoai_hinh"]
    assert "2 người" in cell and "bất biến đạt" in cell
    values = score_mode(run, scene, "ngoai_tuyen")
    assert describe_mode(values, {}, "ngoai_hinh_san").startswith("2 người")
