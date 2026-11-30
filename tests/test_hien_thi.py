"""Kiểm tra phần hiển thị: bảng màu ID và cỡ ảnh ghép bằng số thuần; ghép ảnh thật khác cỡ (không vẽ ảnh nhân tạo)."""
from src.hien_thi.ban_do_tren import bounds_from_points, fit_scale
from src.hien_thi.mau_id import PALETTE, UNKNOWN_COLOR, color_for, label_for, text_color
from du_lieu_that import ROOT, need, read_frame
from src.hien_thi.video_ghep import grid_shape, same_height_sizes, tile, tiled_size


def test_cung_gid_cung_mau_va_gid_am_la_xam():
    assert color_for(3) == color_for(3)
    assert color_for(-1) == UNKNOWN_COLOR
    assert color_for(-5) == UNKNOWN_COLOR
    assert label_for(-1) == "?"
    assert label_for(7) == "ID 7"


def test_bang_mau_khac_nhau_va_quay_vong():
    assert len(set(PALETTE)) == len(PALETTE)
    assert UNKNOWN_COLOR not in PALETTE
    assert color_for(1) == color_for(1 + len(PALETTE))
    assert color_for(1) != color_for(2)


def test_mau_chu_tuong_phan():
    assert text_color((0, 0, 0)) == (255, 255, 255)
    assert text_color((255, 255, 255)) == (0, 0, 0)


def test_luoi_ghep_camera():
    assert grid_shape(1) == (1, 1)
    assert grid_shape(2) == (1, 2)
    assert grid_shape(3) == (2, 2)
    assert grid_shape(4) == (2, 2)
    assert tiled_size([(720, 576)] * 2) == (1440, 576)
    assert tiled_size([(720, 576)] * 4) == (1440, 1152)


def test_camera_khac_co_duoc_co_ve_cung_chieu_cao():
    assert same_height_sizes([(1280, 720), (640, 368)]) == [(654, 368), (640, 368)]
    assert tiled_size([(1280, 720), (640, 368)]) == (1294, 368)
    assert tiled_size([(640, 358)] * 3) == (1280, 716)  # 3 camera: lưới 2×2, ô thứ tư đen


def test_ghep_hai_camera_that_khac_co():
    """Frame đầu thật của cảnh hành lang (cam_a 1280×720, cam_b 640×368): ghép được, đúng cỡ tính bằng số."""
    scene = need(ROOT / "data/canh/hanh_lang_tu_quay")
    images = [read_frame(scene, camera, 0) for camera in ("cam_a", "cam_b")]
    picture = tile(images)
    sizes = [(image.shape[1], image.shape[0]) for image in images]
    assert (picture.shape[1], picture.shape[0]) == tiled_size(sizes)


def test_pham_vi_ban_do():
    bounds = bounds_from_points([(1.0, 2.0), (3.0, 4.0)], margin_m=0.5, trim_percent=0.0)
    assert bounds == (0.5, 3.5, 1.5, 4.5)
    assert bounds_from_points([]) == (0.0, 4.0, 0.0, 4.0)
    assert fit_scale(bounds, (300, 600)) == 100.0
