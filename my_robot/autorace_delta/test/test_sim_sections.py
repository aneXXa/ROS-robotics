"""Straight-trial gates for the sim section checks."""

from __future__ import annotations

import numpy as np

from autorace_delta.vision import DeltaVision


PARAMS = {
    'crop_top_frac': 0.46,
    'crop_bottom_frac': 0.70,
    'crop_open_frac': 0.58,
    'crop_left_frac': 0.00,
    'crop_far_left_frac': 0.27,
    'crop_right_frac': 1.00,
    'crop_far_right_frac': 0.74,
    'roi_top_frac': 0.46,
    'roi_bottom_frac': 0.70,
    'lane_rows': 48,
    'near_row_frac': 0.62,
    'max_line_width_px': 36,
    'min_line_width_px': 3,
    'road_dark_v': 130,
    'min_fit_points': 3,
    'ref_white_x0': -281.4,
    'ref_white_slope': 3.039,
    'ref_yellow_x0': 941.0,
    'ref_yellow_slope': -3.139,
    'straight_slope_tol': 0.85,
    'heading_gain': 0.55,
    'lateral_gain': 0.90,
    'slope_norm': 1.20,
    'lateral_norm_px': 80.0,
    'center_heading_norm_px': 40.0,
    'white_h_low': 0, 'white_h_high': 179, 'white_s_low': 0, 'white_s_high': 55,
    'white_v_low': 210, 'white_v_high': 255,
    'yellow_h_low': 15, 'yellow_h_high': 40, 'yellow_s_low': 80, 'yellow_s_high': 255,
    'yellow_v_low': 140, 'yellow_v_high': 255,
    'horiz_bar_width_frac': 0.28,
    'horiz_close_px': 11,
    'horiz_bar_max_height_px': 26,
    'horiz_bar_aspect': 3.0,
    'horiz_run_min_px': 32,
    'horiz_bar_dilate_px': 3,
    'curve_travel_px': 18.0,
    'vision_profile': 'sim',
}


def _curve() -> np.ndarray:
    img = np.zeros((480, 640, 3), np.uint8)
    img[:] = (40, 40, 40)
    for y in range(230, 330):
        shift = 0 if y >= 278 else int(0.9 * (278 - y))
        wx = int(3.039 * y - 281.4) - shift
        yx = int(-3.139 * y + 941.0) - shift
        img[y, max(0, wx - 3):min(640, wx + 4)] = (240, 240, 240)
        img[y, max(0, yx - 3):min(640, yx + 4)] = (0, 220, 255)
    return img


def test_straight_trial_does_not_enter_curve_mode():
    vision = DeltaVision(PARAMS)
    frame = _curve()
    for section in (1, 2, 4, 10):
        out = vision.process(frame, section=section)
        assert not out.curve_mode


def test_straight_trial_corrects_gently_when_one_tape_is_missing():
    from types import SimpleNamespace

    from autorace_delta.lane_steer import LaneSteer

    white = np.zeros((480, 640), np.uint8)
    yellow = np.zeros((480, 640), np.uint8)
    # One near tape well off the centered half-lane position.
    white[280:330, 556:564] = 255
    vision = SimpleNamespace(
        white_clean=white,
        yellow_clean=yellow,
        crop_open=278,
        near_y=290,
    )
    steer = LaneSteer({'lane_min_pixels': 30, 'lane_half_frac': 0.28, 'vision_profile': 'sim'})
    held = steer.step(vision, straight_only=True)
    full = steer.step(vision, straight_only=False)
    assert held.error != 0.0
    assert abs(held.error) < abs(full.error)
    assert abs(held.error) <= 0.12
    assert 'one tape' in held.reason or 'yellow missing' in held.reason
