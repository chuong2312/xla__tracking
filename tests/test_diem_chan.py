"""Test chọn điểm chân đáng tin: chỉ dùng con số (hộp dạng tuple, mô hình chiều cao dựng từ số)."""
from src.san.diem_chan import reliable_foot
from src.tim_nguoi.chieu_cao import HeightModel

CFG = {"foot_border_px": 2, "min_height_ratio": 0.7, "max_height_ratio": 1.4}
SIZE = (360, 288)
# Chiều cao mong đợi luôn bằng 100 pixel (a = 0, b = 100).
HEIGHTS = HeightModel(a=0.0, b=100.0, points=[])
GOOD = (100, 50, 40, 100)


def test_chap_nhan_hop_tot():
    assert reliable_foot(GOOD, "confirmed", SIZE, HEIGHTS, CFG) == (120.0, 150.0)
    assert reliable_foot(GOOD, "static", SIZE, HEIGHTS, CFG) == (120.0, 150.0)


def test_bo_trang_thai_khong_tin_cay():
    for state in ("tentative", "merged", "lost"):
        assert reliable_foot(GOOD, state, SIZE, HEIGHTS, CFG) is None


def test_bo_hop_cat_o_mep_duoi_trai_phai():
    assert reliable_foot((100, 188, 40, 100), "confirmed", SIZE, None, CFG) is None
    assert reliable_foot((2, 50, 40, 100), "confirmed", SIZE, None, CFG) is None
    assert reliable_foot((320, 50, 40, 100), "confirmed", SIZE, None, CFG) is None


def test_mep_tren_khong_anh_huong():
    assert reliable_foot((100, 0, 40, 100), "confirmed", SIZE, None, CFG) == (120.0, 100.0)


def test_bo_hop_qua_thap_hoac_qua_cao():
    assert reliable_foot((100, 80, 40, 69), "confirmed", SIZE, HEIGHTS, CFG) is None
    assert reliable_foot((100, 10, 40, 141), "confirmed", SIZE, HEIGHTS, CFG) is None
    assert reliable_foot((100, 80, 40, 70), "confirmed", SIZE, HEIGHTS, CFG) is not None


def test_khong_co_mo_hinh_chieu_cao_thi_bo_qua_luat_cao():
    assert reliable_foot((100, 80, 40, 20), "confirmed", SIZE, None, CFG) == (120.0, 100.0)
