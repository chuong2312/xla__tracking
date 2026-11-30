"""Test logic lượt chuyển camera (chỉ con số, dòng dựng tay) và đọc đúng frame trên video thật."""
import pytest

from src.cham_diem.chuyen_camera import (build_segments, find_transfers, normalize_rating, pick_even,
                                         summarize_ratings, transfer_rows)
from src.chung.doc_frame import FrameReader
from tests.du_lieu_that import LAB4P
from src.chung.video import camera_video

FPS = 10.0


def sights(cam, gid, a, b, track=1):
    return [(f, cam, track, gid) for f in range(a, b + 1)]


def test_noi_tiep_co_khoang_trong():
    data = sights("cam_a", 1, 0, 50, track=3) + sights("cam_b", 1, 80, 120, track=7)
    transfers = find_transfers(build_segments(data, FPS), FPS)
    assert len(transfers) == 1
    t = transfers[0]
    assert (t.cam_from, t.track_from, t.last_frame, t.cam_to, t.track_to, t.first_frame) == ("cam_a", 3, 50, "cam_b", 7, 80)
    assert t.gap_s == pytest.approx(3.0)
    assert t.kind == "noi_tiep"


def test_khoang_trong_qua_dai_khong_tinh():
    data = sights("cam_a", 1, 0, 50) + sights("cam_b", 1, 500, 520)
    assert find_transfers(build_segments(data, FPS), FPS, max_gap_s=10.0) == []


def test_cung_camera_khong_tinh_va_mat_dau_ngan_duoc_gop():
    data = sights("cam_a", 1, 0, 20) + sights("cam_a", 1, 25, 50)   # cách 0,5 giây: một đoạn
    segments = build_segments(data, FPS)
    assert len(segments) == 1
    assert find_transfers(segments, FPS) == []


def test_chong_chi_khi_bat_co():
    data = sights("cam_a", 1, 0, 60) + sights("cam_b", 1, 40, 100)
    segments = build_segments(data, FPS)
    assert find_transfers(segments, FPS) == []
    kinds = [t.kind for t in find_transfers(segments, FPS, include_overlap=True)]
    assert kinds == ["chong"]


def test_gid_am_bi_bo_va_qua_lai_nhieu_lan():
    data = (sights("cam_a", -1, 0, 50) + sights("cam_a", 2, 0, 30) + sights("cam_b", 2, 50, 80)
            + sights("cam_a", 2, 100, 130))
    transfers = find_transfers(build_segments(data, FPS), FPS)
    assert [(t.cam_from, t.cam_to) for t in transfers] == [("cam_a", "cam_b"), ("cam_b", "cam_a")]


def test_pick_even_xac_dinh_va_gom_hai_dau():
    assert pick_even(list(range(10)), 4) == [0, 3, 6, 9]
    assert pick_even(list(range(3)), 10) == [0, 1, 2]
    assert pick_even(list(range(10)), 4) == pick_even(list(range(10)), 4)


def test_doc_danh_gia():
    rows = [{"che_do": "ngoai_tuyen", "bien_the": "ngoai_hinh", "danh_gia": v}
            for v in ("dung", "Đúng".lower().replace("đ", "d"), "sai", "khong_ro", "")]
    entry = summarize_ratings(rows)[("ngoai_tuyen", "ngoai_hinh")]
    assert (entry["dung"], entry["sai"], entry["khong_ro"], entry["chua_danh_gia"]) == (2, 1, 1, 1)
    assert entry["phan_tram_dung"] == pytest.approx(200 / 3)


def test_danh_gia_la_bao_loi_va_chua_co_thi_none():
    with pytest.raises(ValueError):
        normalize_rating("co le")
    assert summarize_ratings([{"che_do": "a", "bien_the": "b", "danh_gia": ""}])[("a", "b")]["phan_tram_dung"] is None


def test_dong_csv_co_cot_danh_gia_trong():
    data = sights("cam_a", 1, 0, 50) + sights("cam_b", 1, 80, 120)
    rows = transfer_rows(find_transfers(build_segments(data, FPS), FPS), "ngoai_tuyen", "ngoai_hinh")
    assert rows[0][-1] == "" and rows[0][0] == 1


def test_digit_buffer():
    from tools.khoanh_dap_an import DigitBuffer
    b = DigitBuffer()
    for ch in "123":
        b.push(ch)
    b.backspace()
    b.push("x")
    assert b.take() == 12 and b.take() is None


def test_frame_reader_tuan_tu_bang_nhay():
    import numpy as np
    video = camera_video(LAB4P / "cam_a")
    if video is None:
        pytest.skip("thiếu data/canh/epfl_lab4p_c0_c1")
    seq = FrameReader(video)
    jump = FrameReader(video)
    frames = {i: seq.read(i) for i in range(0, 121)}
    for i in (100, 3, 120, 0, 57):
        assert np.array_equal(jump.read(i), frames[i])
    assert jump.reopen_count >= 3
