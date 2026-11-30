"""Test bù phơi sáng / cân bằng trắng (QĐ-41, src/tim_nguoi/bu_phoi_sang.py).

Hai loại test:
- Hàm toán thuần (trung vị tỉ số, lọc mẫu, làm mượt, vùng chết, bảng tra) với vài bộ số B, G, R viết tay: không dựng ảnh.
- Video thật của nhóm (`hanh_lang_tu_quay`, tự bỏ qua nếu máy thiếu dữ liệu): cam_a đổi cân bằng trắng ở giây 26–37,
  cam_b tự tăng phơi sáng ở giây 44–45.
"""
import cv2
import numpy as np
import pytest

from du_lieu_that import CONFIG, ROOT, need, read_frame
from src.chung.video import camera_video
from src.tim_nguoi.bu_phoi_sang import (ExposureCompensator, channel_gains, check_config, gain_table, in_dead_band,
                                        inverse_curve_column, make_compensator, sample_mask, smooth_gains, tone_curve,
                                        uniform_darkening)
from src.tim_nguoi.mo_hinh_nen import Mog2Background

EXPOSURE = dict(CONFIG["detection"]["exposure"], mode="gain")   # các test dưới đây kiểm chế độ gain
EXPOSURE_LUT = dict(EXPOSURE, mode="lut")
HANH_LANG = ROOT / "data/canh/hanh_lang_tu_quay"


# ---------- hàm toán thuần ----------

def test_channel_gains_is_the_median_ratio_and_ignores_a_minority_of_outliers():
    """7 mẫu nền đổi đúng ×(0,9; 1,0; 1,1), 3 mẫu là người đi qua (tỉ số lung tung): trung vị vẫn ra đúng hệ số."""
    back = np.array([[40, 60, 80], [100, 100, 100], [120, 90, 60], [200, 180, 160], [50, 50, 50], [90, 140, 70], [160, 120, 200],
                     [100, 100, 100], [100, 100, 100], [100, 100, 100]], float)
    frame = back * np.array([0.9, 1.0, 1.1])
    frame[7:] = [[20, 30, 40], [240, 10, 5], [5, 5, 230]]
    assert np.allclose(channel_gains(frame, back), [0.9, 1.0, 1.1])


def test_sample_mask_drops_dark_background_and_burnt_pixels():
    """Nền tối (min kênh < dark_min) và pixel cháy (nền hoặc frame > bright_max) không dùng để đo."""
    back = np.array([[100, 100, 100], [20, 100, 100], [100, 252, 100], [100, 100, 100]], float)
    frame = np.array([[110, 110, 110], [30, 110, 110], [110, 250, 110], [255, 120, 120]], float)
    assert sample_mask(frame, back, dark_min=30, bright_max=250).tolist() == [True, False, False, False]


def test_smooth_gains_clips_then_blends():
    """α = 1: lấy ngay hệ số đo (đã kẹp); α = 0,5: nửa cũ nửa mới."""
    previous = np.array([1.0, 1.0, 1.0])
    assert np.allclose(smooth_gains(previous, np.array([3.0, 0.9, 0.1]), 1.0, 0.5, 2.0), [2.0, 0.9, 0.5])
    assert np.allclose(smooth_gains(previous, np.array([1.2, 0.8, 1.0]), 0.5, 0.5, 2.0), [1.1, 0.9, 1.0])


def test_dead_band():
    """Mọi kênh lệch 1 dưới dead_band thì coi như không đổi."""
    assert in_dead_band(np.array([1.01, 0.99, 1.019]), 0.02)
    assert not in_dead_band(np.array([1.0, 1.0, 1.02]), 0.02)
    assert not in_dead_band(np.array([0.95, 1.0, 1.0]), 0.02)


def test_uniform_darkening_is_left_to_the_shadow_detector():
    """Mọi kênh tối đi gần như bằng nhau thì là "bóng lớn" (để nguyên frame); sáng lên hoặc lệch màu thì không."""
    assert uniform_darkening(np.array([0.969, 0.961, 0.962]), 0.02)
    assert uniform_darkening(np.array([0.83, 0.88, 0.92]), 1.0)   # spread lớn: mọi trường hợp cả 3 kênh < 1
    assert not uniform_darkening(np.array([0.95, 0.995, 1.055]), 0.02)
    assert not uniform_darkening(np.array([1.10, 1.10, 1.10]), 0.02)
    assert not uniform_darkening(np.array([0.77, 0.79, 0.82]), 0.02)


def test_gain_table_divides_each_channel_and_clips():
    """T_c(v) = clip(round(v / ĝ_c), 0, 255); bảng đơn điệu không giảm."""
    table = gain_table(np.array([1.25, 1.0, 0.8])).reshape(256, 3)
    assert table[200].tolist() == [160, 200, 250]
    assert table[255].tolist() == [204, 255, 255]
    assert np.all(np.diff(table.astype(int), axis=0) >= 0)


def test_tone_curve_points_are_bin_medians_and_never_decrease():
    """Mẫu nền 100–103 → frame 150–153 (một khoảng 16 mức), nền 200–203 → frame 140 (lỗi đo, thấp hơn): điểm thứ hai bị
    ép lên bằng điểm thứ nhất để đường cong không giảm. Khoảng ít mẫu hơn min_count bị bỏ."""
    back = [100, 101, 102, 103, 200, 201, 202, 203, 50]
    frame = [150, 151, 152, 153, 140, 140, 140, 140, 60]
    xs, ys = tone_curve(back, frame, bin_px=16, min_count=3)
    assert xs.tolist() == [101.5, 201.5]
    assert ys.tolist() == [151.5, 151.5]


def test_inverse_curve_undoes_a_brightening_that_lifts_dark_tones_more():
    """Camera nâng tông: frame = 0,76·nền + 78 (vùng tối ×1,8, vùng sáng ×1,1, như cam_b frame 1350).
    Nghịch đảo đưa 135 → 75, 181 → 136, 226 → 195; quá ít điểm thì quay về chia hệ số."""
    xs = np.array([60.0, 100.0, 140.0, 180.0, 220.0])
    column = inverse_curve_column(xs, 0.76 * xs + 78, gain=1.25)
    assert [int(column[v]) for v in (135, 181, 226)] == [75, 136, 195]
    assert int(inverse_curve_column(np.array([100.0]), np.array([125.0]), gain=1.25)[200]) == 160


def test_config_must_have_every_key_and_can_be_switched_off():
    """Thiếu khóa hoặc chế độ lạ thì báo lỗi tiếng Việt; enabled: false thì không có bộ bù."""
    with pytest.raises(KeyError, match="thiếu khóa"):
        check_config({key: value for key, value in EXPOSURE.items() if key != "dead_band"})
    with pytest.raises(ValueError, match="phải là một trong"):
        check_config(dict(EXPOSURE, mode="hdr"))
    assert make_compensator({"exposure": dict(EXPOSURE, enabled=False)}) is None
    assert isinstance(make_compensator({"exposure": dict(EXPOSURE, enabled=True)}), ExposureCompensator)


# ---------- video thật ----------

def test_phone_white_balance_shift_is_measured_and_undone():
    """hanh_lang cam_a: frame 700 (trước) làm nền, frame 840 (giữa đợt đổi cân bằng trắng).
    Đo được kênh xanh dương < 1, đỏ > 1 (đo: 0,950 / 0,995 / 1,055); frame đã bù gần nền hơn
    (độ lệch trung vị mỗi pixel 9 → 3 mức xám)."""
    need(HANH_LANG)
    background, frame = read_frame(HANH_LANG, "cam_a", 700), read_frame(HANH_LANG, "cam_a", 840)
    compensator = ExposureCompensator(EXPOSURE)
    out = compensator.compensate(frame, background, None)
    blue, _, red = compensator.gains
    assert blue < 0.98 and red > 1.02
    before = np.median(np.abs(frame.astype(float) - background))
    after = np.median(np.abs(out.astype(float) - background))
    assert after < 0.6 * before


def test_phone_auto_exposure_jump_is_measured():
    """hanh_lang cam_b: frame 1350 sáng hơn frame 1300 khoảng 28% ở cả ba kênh (đo: 1,285 / 1,282 / 1,280)."""
    need(HANH_LANG)
    compensator = ExposureCompensator(EXPOSURE)
    compensator.compensate(read_frame(HANH_LANG, "cam_b", 1350), read_frame(HANH_LANG, "cam_b", 1300), None)
    assert np.all(compensator.gains > 1.15)


def test_mog2_with_compensation_does_not_flood_during_the_exposure_jump():
    """hanh_lang cam_b frame 1200–1360 (khởi động MOG2 ở 50 frame đầu). Frame 1330–1340 (phơi sáng +8%):
    không bù ~94% ảnh là foreground, có bù ~6%. Frame 1342–1352 (đỉnh +28%): không bù ~98%, có bù ~25%."""
    need(HANH_LANG)
    capture = cv2.VideoCapture(str(camera_video(HANH_LANG / "cam_b")))
    capture.set(cv2.CAP_PROP_POS_FRAMES, 1200)
    # local_light tắt: test này đo riêng bù phơi sáng (QĐ-46 bật mặc định sẽ lọc thêm: không bù 0,94 → 0,09)
    no_local = dict(CONFIG["detection"], local_light=dict(CONFIG["detection"]["local_light"], enabled=False))
    with_comp = Mog2Background(dict(no_local, exposure=EXPOSURE))
    without = Mog2Background(dict(no_local, exposure=dict(EXPOSURE, enabled=False)))
    shares = {"ramp": ([], []), "peak": ([], [])}
    for index in range(1200, 1353):
        ok, frame = capture.read()
        assert ok
        a, b = with_comp.apply(frame), without.apply(frame)
        part = "ramp" if 1330 <= index <= 1340 else "peak" if index >= 1342 else None
        if part:
            shares[part][0].append((a > 0).mean())
            shares[part][1].append((b > 0).mean())
    capture.release()
    assert np.mean(shares["ramp"][0]) <= 0.15 and np.mean(shares["ramp"][1]) >= 0.8
    assert np.mean(shares["peak"][0]) <= 0.5 * np.mean(shares["peak"][1])


def test_lut_mode_brings_the_exposure_jump_closer_to_the_background():
    """hanh_lang cam_b: frame 1350 (sáng +28%) so với nền là frame 1300: đường cong tông làm độ lệch trung vị nhỏ đi."""
    need(HANH_LANG)
    background, frame = read_frame(HANH_LANG, "cam_b", 1300), read_frame(HANH_LANG, "cam_b", 1350)
    out = ExposureCompensator(EXPOSURE_LUT).compensate(frame, background, None)
    before = np.median(np.abs(frame.astype(float) - background))
    after = np.median(np.abs(out.astype(float) - background))
    assert after < 0.5 * before
