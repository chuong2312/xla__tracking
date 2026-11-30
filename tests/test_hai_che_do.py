"""Hai chế độ gán ID chung nối vào chay.py (--che-do, QĐ-44), chạy trên video thật (tự bỏ qua khi thiếu dữ liệu).

300 frame đầu của cảnh EPFL 4 người (2 camera, có bản đồ sàn) và của cảnh MEVA (3 camera, không có bản đồ sàn):
- mọi chế độ × biến thể giữ các bất biến của bảng danh tính (tools/cham_khong_dap_an.check_invariants), đúng tiêu đề cột,
  số người ≤ số track;
- danh_tinh.json đúng dạng {chế độ: {biến thể: thống kê}}, không có thời gian (thời gian ở thoi_gian.json);
- chạy lại lần hai ra mọi file CSV/JSON giống hệt (trừ config.yaml, thoi_gian.json);
- các file của từng camera (tracks, detections, tracks_linked, height_model) không phụ thuộc chế độ.
"""
import copy
import json

import pytest

from chay import run_scene
from du_lieu_that import CONFIG, LAB4P, ROOT, need
from src.cham_diem.bat_bien import check_header
from src.chung.tep_csv import GLOBAL_ID_HEADER, TRACK_HEADER, read_dict_rows
from src.danh_tinh.chi_phi import APPEARANCE_VARIANT, VARIANTS
from src.he_thong.canh import discover
from tools.cham_khong_dap_an import check_invariants
from tools.so_khop_moc import all_files, compare_file

FRAMES = 300
MEVA = ROOT / "data/canh/meva_truong_hoc"
MODES = ("truc_tuyen", "ngoai_tuyen")
PER_CAMERA = ("tracks.csv", "detections.csv", "tracks_linked.csv", "height_model.json")


def _run(scene_dir, out_dir, mode):
    """chay.py trên FRAMES frame đầu (mô hình chiều cao ước lượng trên chính các frame đó); trả nội dung danh_tinh.json."""
    config = copy.deepcopy(CONFIG)
    config["detection"]["height_model"]["frames"] = FRAMES
    return run_scene(discover(scene_dir), out_dir, config, mode, max_frames=FRAMES)


def _check_mode(run_dir, mode, variants, cameras):
    """Bất biến, tiêu đề cột và số dòng của các file một chế độ."""
    for variant in variants:
        invariants = check_invariants(run_dir / mode / f"danh_tinh_{variant}.csv", mode)
        assert invariants["dat"], invariants["vi_pham"]
        assert check_header(run_dir / mode / f"global_ids_{variant}.csv", GLOBAL_ID_HEADER) == []
        for camera in cameras:
            relabelled = run_dir / mode / camera / f"tracks_{variant}.csv"
            assert check_header(relabelled, TRACK_HEADER) == []
            assert len(read_dict_rows(relabelled)) == len(read_dict_rows(run_dir / camera / "tracks.csv"))


@pytest.fixture(scope="module")
def epfl_runs(tmp_path_factory):
    """Ba lượt trên EPFL: ca_hai, ca_hai lần hai, goc."""
    scene = need(LAB4P)
    base = tmp_path_factory.mktemp("hai_che_do")
    stats = {name: _run(scene, base / name, mode) for name, mode in
             (("ca_hai", "ca_hai"), ("ca_hai_lap2", "ca_hai"), ("goc", "goc"))}
    return base, stats


def test_epfl_both_modes_keep_the_invariants(epfl_runs):
    base, stats = epfl_runs
    run_dir = base / "ca_hai"
    assert list(stats["ca_hai"]) == list(MODES)
    for mode in MODES:
        assert list(stats["ca_hai"][mode]) == list(VARIANTS)
        _check_mode(run_dir, mode, VARIANTS, ("cam_a", "cam_b"))
        for values in stats["ca_hai"][mode].values():
            assert values["so_nguoi"] <= values["so_track_cuc_bo"]
            assert set(values["so_id_moi_camera"]) == {"cam_a", "cam_b"}
    saved = (run_dir / "danh_tinh.json").read_text(encoding="utf-8")
    assert json.loads(saved) == stats["ca_hai"]
    assert "giay" not in saved
    timing = json.loads((run_dir / "thoi_gian.json").read_text(encoding="utf-8"))
    assert timing["so_frame"] == FRAMES and {"bam_nguoi", "truc_tuyen", "ngoai_tuyen"} <= set(timing["giay"])


def test_epfl_second_run_is_identical(epfl_runs):
    base, _ = epfl_runs
    files = all_files(base / "ca_hai")
    assert "danh_tinh.json" in files and "truc_tuyen/danh_tinh_ngoai_hinh_san.csv" in files
    assert [name for name in files if compare_file(base / "ca_hai", base / "ca_hai_lap2", name) != "GIONG"] == []


def test_epfl_per_camera_files_do_not_depend_on_the_mode(epfl_runs):
    base, stats = epfl_runs
    for camera in ("cam_a", "cam_b"):
        for name in PER_CAMERA:
            assert compare_file(base / "goc", base / "ca_hai", f"{camera}/{name}") == "GIONG", f"{camera}/{name}"
    assert list(stats["goc"]) == ["goc"]
    assert check_header(base / "goc" / "global_ids_ngoai_hinh.csv", GLOBAL_ID_HEADER) == []
    assert not (base / "goc" / "truc_tuyen").exists() and not (base / "goc" / "ngoai_tuyen").exists()


def test_meva_all_cameras_without_floor_map(tmp_path):
    """MEVA không có camera.json: chỉ biến thể ngoại hình, nhưng mọi camera của cảnh đều vào bước ID chung.

    Danh sách camera đọc từ thư mục cảnh (QĐ-48 đã bỏ cam_c; thêm lại camera thì test vẫn đúng).
    """
    scene = need(MEVA)
    stats = _run(scene, tmp_path, "ca_hai")
    cameras = tuple(sorted(path.name for path in scene.glob("cam_*")))
    for mode in MODES:
        assert list(stats[mode]) == [APPEARANCE_VARIANT]
        assert set(stats[mode][APPEARANCE_VARIANT]["so_id_moi_camera"]) == set(cameras)
        _check_mode(tmp_path, mode, [APPEARANCE_VARIANT], cameras)
