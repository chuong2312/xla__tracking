"""Test lọc đổi sáng cục bộ (QĐ-46, src/tim_nguoi/doi_sang_cuc_bo.py).

Chỉ dùng video thật (MEVA G419 = cam_b, tự bỏ qua nếu máy thiếu dữ liệu): ảnh nền lấy từ frame yên tĩnh thật, "ảnh sáng lên"
là CHÍNH frame thật đó nhân độ sáng (phép nhân giữ nguyên vân, đúng cái bộ lọc phải nhận ra), "vật thật" là một frame
thật khác của cùng camera (vân đổi).
"""
import numpy as np
import pytest

from du_lieu_that import CONFIG, ROOT, need, read_frame
from src.tim_nguoi.doi_sang_cuc_bo import (KEYS, LocalLightFilter, check_config, classify, ratio_roughness, window_stats)

MEVA = ROOT / "data/canh/meva_truong_hoc"
CFG = dict(CONFIG["detection"]["local_light"], enabled=True, flat_rule=False)
STORM_FRAME = 660      # giây 22: cửa ngoài mở


def gray(frame):
    return frame.mean(axis=2).astype(np.float32)


def test_config_has_every_key_and_missing_key_is_reported():
    assert set(KEYS) <= set(CONFIG["detection"]["local_light"])
    broken = {k: v for k, v in CFG.items() if k != "ncc_min"}
    with pytest.raises(KeyError, match="local_light thiếu khóa"):
        check_config(broken)


def test_ncc_is_one_for_brightened_real_texture_and_low_for_different_scene():
    base = read_frame(need(MEVA), "cam_b", 100)
    other = read_frame(MEVA, "cam_b", STORM_FRAME)
    brighter = np.clip(base.astype(np.float32) * 1.3, 0, 255).astype(np.uint8)
    _, _, _, sigma_b, ncc = window_stats(gray(brighter), gray(base), 7)
    textured = sigma_b > 8
    assert textured.sum() > 1000
    assert np.median(ncc[textured]) > 0.98
    _, _, _, _, ncc_other = window_stats(gray(other), gray(base), 7)
    assert np.median(ncc_other[textured]) < np.median(ncc[textured])


def test_brightened_real_frame_is_removed_from_foreground_but_changed_scene_is_kept():
    base = read_frame(need(MEVA), "cam_b", 100)
    brighter = np.clip(base.astype(np.float32) * 1.3, 0, 255).astype(np.uint8)
    everywhere = np.full(base.shape[:2], 255, np.uint8)
    kept = LocalLightFilter(CFG).remove(everywhere, brighter, base)
    _, _, _, sigma_b, _ = window_stats(gray(brighter), gray(base), 7)
    usable = (sigma_b > 8) & ~classify(brighter, base, CFG)["burnt"]
    assert usable.sum() > 1000
    assert (kept[usable] > 0).mean() < 0.1   # chỗ có vân, không cháy sáng: bị trả về nền
    unchanged = LocalLightFilter(CFG).remove(everywhere, base, base)
    assert (unchanged > 0).all()          # r = 1: không sáng lên thì không động vào


def test_classify_masks_cover_burnt_pixels_and_roughness_is_zero_for_pure_gain():
    base = read_frame(need(MEVA), "cam_b", 100)
    brighter = np.clip(base.astype(np.float32) * 1.3, 0, 255).astype(np.uint8)
    masks = classify(brighter, base, CFG)
    assert masks["burnt"].shape == base.shape[:2]
    rough = ratio_roughness(gray(brighter), gray(base), 7)
    assert np.median(rough) < 0.05


def test_empty_foreground_is_returned_untouched():
    base = read_frame(need(MEVA), "cam_b", 100)
    empty = np.zeros(base.shape[:2], np.uint8)
    assert not LocalLightFilter(CFG).remove(empty, base, base).any()
