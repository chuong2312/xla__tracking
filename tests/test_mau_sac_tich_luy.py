"""Màu cộng dồn cho chế độ trực tuyến (src/dac_trung/mau_sac_tich_luy.py) và Kalman trên sàn (from_noise)."""
import numpy as np
import pytest

from du_lieu_that import FEATURES_CFG, MAN_BLACK_WHITE_700, read_frame
from src.chung.loc_kalman import ConstantVelocityKalman
from src.dac_trung.diem_dac_trung import normalize_crop
from src.dac_trung.mau_sac import apply_gains, body_histograms, gray_world_gains, mean_histograms
from src.dac_trung.mau_sac_tich_luy import ColorAccumulator, sample_colors


def _hist(values):
    array = np.asarray(values, dtype=np.float32).reshape(-1, 1)
    return array / array.sum()


def test_accumulator_equals_mean_histograms():
    samples = [{"upper": _hist([1, 2, 3]), "lower": _hist([3, 2, 1])},
               {"upper": _hist([0, 1, 0]), "lower": _hist([1, 1, 1])}]
    accumulator = ColorAccumulator()
    for sample in samples:
        accumulator.add(sample)
    accumulator.add(None)
    expected = mean_histograms(samples)
    assert accumulator.count == 2
    for part in ("upper", "lower"):
        np.testing.assert_allclose(accumulator.mean()[part], expected[part], rtol=1e-6)


def test_empty_accumulator_and_merge():
    empty = ColorAccumulator()
    assert empty.mean() is None
    full = ColorAccumulator()
    full.add({"upper": _hist([1, 0]), "lower": _hist([0, 1])})
    empty.merge(full)
    assert empty.count == 1
    np.testing.assert_allclose(empty.mean()["upper"], _hist([1, 0]))


def test_from_noise_follows_constant_velocity():
    kalman = ConstantVelocityKalman.from_noise(0.0, 0.0, 0.02, 0.15, 0.1)
    for step in range(1, 6):
        kalman.predict()
        kalman.correct(0.1 * step, 0.0)
    assert kalman.velocity[0] == pytest.approx(0.1, abs=0.03)


def test_sample_colors_matches_full_frame_crop(lab4p):
    """Lấy mẫu trên ảnh thật: cân màu riêng vùng quanh box cho đúng kết quả như cân màu cả ảnh rồi cắt."""
    frame = read_frame(lab4p, "cam_a", 700)
    gains = gray_world_gains(frame)
    crop, mask = normalize_crop(apply_gains(frame, gains), MAN_BLACK_WHITE_700, FEATURES_CFG["crop_size"])
    expected = body_histograms(crop, mask, FEATURES_CFG)
    sampled = sample_colors(frame, MAN_BLACK_WHITE_700, gains, FEATURES_CFG)
    for part in ("upper", "lower"):
        np.testing.assert_allclose(sampled[part], expected[part], atol=1e-7)
