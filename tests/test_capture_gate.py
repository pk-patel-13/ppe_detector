"""Tests for the clean-data gate in src/capture.py (synthetic frames, no camera, no OpenCV)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

import capture
from capture import (GateConfig, blur_score, calibrate_threshold, calibrate_thresholds, check_frame, dhash,
                     exposure_stats, hamming, laplacian_variance, to_gray)

CFG = GateConfig(calibrate_seconds=10.0, calibrate_fps=5.0, median_ratio=0.5, blur_floor=5.0, min_region_px=64,
                 min_mean=40.0, max_mean=215.0, clip_low=5, clip_high=250, max_clipped_share=0.25, hash_size=8,
                 max_hamming_bits=5)
THR = {"person": 100.0, "frame": 100.0}  # fixed thresholds for the non-blur tests


def textured(seed: int = 0, low: int = 60, high: int = 190) -> np.ndarray:
    """A sharp, mid-exposed BGR frame: coarse random blocks plus fine noise."""
    rng = np.random.default_rng(seed)
    blocks = rng.integers(low, high, size=(12, 16, 3)).repeat(40, axis=0).repeat(40, axis=1)
    noise = rng.integers(-20, 20, size=blocks.shape)
    return np.clip(blocks + noise, 0, 255).astype(np.uint8)


def plain_wall(seed: int = 0, noise: int = 4) -> np.ndarray:
    """A sharp but low-texture frame: a flat wall with only fine sensor noise."""
    rng = np.random.default_rng(seed)
    return np.clip(150 + rng.integers(-noise, noise + 1, size=(480, 640, 3)), 0, 255).astype(np.uint8)


def box_blur(frame: np.ndarray, k: int = 9) -> np.ndarray:
    """Blur by averaging k shifted copies along each axis."""
    out = frame.astype(np.float32)
    for axis in (0, 1):
        out = sum(np.roll(out, s, axis=axis) for s in range(-(k // 2), k // 2 + 1)) / k
    return out.astype(np.uint8)


def test_sharp_frame_is_kept():
    result = check_frame(textured(), None, CFG, THR)
    assert result.keep and result.reason == capture.REASON_KEPT
    assert result.hamming_bits is None and result.blur_region == "frame" and result.blur_threshold == 100.0


def test_blurred_frame_is_rejected():
    sharp = textured()
    blurred = box_blur(sharp)
    assert laplacian_variance(to_gray(blurred)) < laplacian_variance(to_gray(sharp))
    assert check_frame(blurred, None, CFG, THR).reason == capture.REASON_BLUR


def test_flat_frame_has_zero_laplacian_variance():
    assert laplacian_variance(np.full((50, 60), 128.0)) == 0.0


def test_calibrate_threshold_is_share_of_median_with_floor():
    assert calibrate_threshold([10.0, 20.0, 30.0, 1000.0], 0.5, 5.0) == 12.5  # median 25, outlier ignored
    assert calibrate_threshold([4.0, 6.0], 0.5, 5.0) == 5.0                   # 2.5 is below the floor
    assert calibrate_threshold([], 0.5, 5.0) == 5.0                           # nothing sampled


def test_calibrate_thresholds_per_region_and_borrowing():
    both = calibrate_thresholds({"person": [200.0, 220.0], "frame": [20.0, 24.0]}, 0.5, 5.0)
    assert both == {"person": 105.0, "frame": 11.0}
    only_frame = calibrate_thresholds({"person": [], "frame": [20.0, 24.0]}, 0.5, 5.0)
    assert only_frame == {"person": 11.0, "frame": 11.0}  # unseen kind borrows, not the bare floor
    assert calibrate_thresholds({"person": [], "frame": []}, 0.5, 5.0) == {"person": 5.0, "frame": 5.0}


def test_low_texture_sharp_scene_passes_after_calibration():
    """The bug: a sharp plain wall was rejected as blur by a fixed threshold of 100."""
    walls = [plain_wall(seed) for seed in range(10)]
    scores = [blur_score(to_gray(w), None, CFG.min_region_px)[0] for w in walls]
    assert max(scores) < 100.0  # a fixed 100 rejects every one of them
    thresholds = calibrate_thresholds({"person": [], "frame": scores}, CFG.median_ratio, CFG.blur_floor)
    assert thresholds["frame"] > CFG.blur_floor  # the calibration, not the floor, sets it

    sharp = check_frame(plain_wall(seed=42), None, CFG, thresholds)
    assert sharp.reason != capture.REASON_BLUR and sharp.keep
    assert check_frame(box_blur(plain_wall(seed=42)), None, CFG, thresholds).reason == capture.REASON_BLUR


def test_blur_is_measured_on_the_person_region():
    frame = plain_wall(seed=1, noise=1)                 # nearly flat background
    frame[100:400, 200:400] = textured(seed=2)[100:400, 200:400]  # textured "person"
    gray = to_gray(frame)
    whole, kind_whole = blur_score(gray, None, CFG.min_region_px)
    person, kind_person = blur_score(gray, (200, 100, 400, 400), CFG.min_region_px)
    assert (kind_whole, kind_person) == ("frame", "person")
    assert person > whole
    assert person == pytest.approx(laplacian_variance(gray[100:400, 200:400]))

    result = check_frame(frame, None, CFG, {"person": 10.0, "frame": 1e9}, region=(200, 100, 400, 400))
    assert result.blur_region == "person" and result.blur_threshold == 10.0 and result.reason != capture.REASON_BLUR


def test_small_or_offscreen_region_falls_back_to_whole_frame():
    gray = to_gray(textured())
    assert blur_score(gray, (10, 10, 40, 300), CFG.min_region_px)[1] == "frame"       # 30 px wide
    assert blur_score(gray, (-500, -500, -100, -100), CFG.min_region_px)[1] == "frame"  # outside the frame
    assert blur_score(gray, (-50, -50, 200, 200), CFG.min_region_px)[1] == "person"     # clipped to the frame


def test_dark_frame_is_rejected():
    assert check_frame(textured(low=5, high=40), None, CFG, THR).reason == capture.REASON_DARK


def test_bright_frame_is_rejected():
    assert check_frame(textured(low=225, high=250), None, CFG, THR).reason == capture.REASON_BRIGHT


def test_clipped_frame_is_rejected():
    frame = textured()
    frame[:, : frame.shape[1] * 2 // 5] = 255  # 40% blown out, mean still in range
    result = check_frame(frame, None, CFG, THR)
    assert result.reason == capture.REASON_CLIPPED
    assert result.clipped_share == pytest.approx(0.4, abs=0.02)


def test_exposure_stats_counts_both_ends():
    gray = np.array([[0, 5, 100, 250, 255, 128, 128, 128]], dtype=np.float32)
    mean, clipped = exposure_stats(gray, clip_low=5, clip_high=250)
    assert clipped == pytest.approx(4 / 8)
    assert mean == pytest.approx(gray.mean())


def test_same_frame_is_a_duplicate_and_different_frame_is_not():
    first = check_frame(textured(seed=1), None, CFG, THR)
    again = check_frame(textured(seed=1), first.frame_hash, CFG, THR)
    other = check_frame(textured(seed=2), first.frame_hash, CFG, THR)
    assert again.reason == capture.REASON_DUPLICATE and again.hamming_bits == 0
    assert other.keep and other.hamming_bits > CFG.max_hamming_bits


def test_small_noise_is_still_a_duplicate():
    base = textured(seed=3)
    rng = np.random.default_rng(99)
    noisy = np.clip(base.astype(int) + rng.integers(-2, 3, size=base.shape), 0, 255).astype(np.uint8)
    first = check_frame(base, None, CFG, THR)
    assert check_frame(noisy, first.frame_hash, CFG, THR).reason == capture.REASON_DUPLICATE


def test_dhash_bits_and_hamming():
    gray = np.tile(np.arange(90, dtype=np.float32), (80, 1))  # brightness rises to the right
    assert dhash(gray, 8) == (1 << 64) - 1
    assert dhash(gray[:, ::-1], 8) == 0
    assert hamming(0b1011, 0b0010) == 2
    with pytest.raises(ValueError):
        dhash(np.zeros((4, 4), dtype=np.float32), 8)


def test_to_gray_uses_bgr_order():
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    frame[..., 1] = 255  # pure green
    assert to_gray(frame)[0, 0] == pytest.approx(0.587 * 255, abs=0.01)


def test_config_file_matches_gate_config():
    path = Path(__file__).resolve().parents[1] / "configs" / "capture.yaml"
    cfg = GateConfig.from_dict(yaml.safe_load(path.read_text(encoding="utf-8"))["gate"])
    assert cfg.min_mean < cfg.max_mean and cfg.clip_low < cfg.clip_high
    assert 0 < cfg.max_hamming_bits < cfg.hash_size ** 2
    assert 0 < cfg.median_ratio < 1 and cfg.blur_floor > 0 and cfg.calibrate_seconds > 0
