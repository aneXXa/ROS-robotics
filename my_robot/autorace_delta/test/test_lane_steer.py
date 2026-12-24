"""Offline checks for the adapted lane-centroid steering."""

from __future__ import annotations

import numpy as np

from autorace_delta.lane_steer import STRAIGHT, TURN, LaneSteer, keeper_error
from autorace_delta.vision import LineFit, VisionDebug


PARAMS = {
    'lane_min_pixels': 30,
    'lane_half_frac': 0.28,
    'turn_near_slope': 0.45,
    'turn_near_straight': 0.22,
    'turn_enter_frames': 3,
    'turn_exit_frames': 4,
}


def _blank_debug(white: np.ndarray, yellow: np.ndarray, points, slope: float) -> VisionDebug:
    ref = LineFit(-281.4, 3.039, [], True)
    fit = LineFit(0.0, slope, points, True)
    empty = np.zeros_like(white)
    return VisionDebug(
        white_mask=white,
        yellow_mask=yellow,
        white_clean=white,
        yellow_clean=yellow,
        horiz_mask=empty,
        white_fit=fit,
        yellow_fit=LineFit(0.0, -3.139, [], False),
        ref_white=ref,
        ref_yellow=LineFit(941.0, -3.139, [], True),
        near_y=290,
        heading_term=0.0,
        lateral_term=0.0,
        raw_error=0.0,
        going_straight=True,
        used_white=True,
        used_yellow=True,
        yellow_agrees=True,
        marker_cx=None,
        bay_blue_left=0.0,
        bay_blue_bottom=0.0,
        bay_blue_center=0.0,
        bay_blue_cx=None,
        reason='',
        crop_top=221,
        crop_bottom=336,
        crop_open=278,
    )


def _symmetric(shift: float = 0.0):
    white = np.zeros((480, 640), np.uint8)
    yellow = np.zeros((480, 640), np.uint8)
    points = []
    for y in range(230, 321, 3):
        wx = 500.0 + shift
        yx = 140.0 + shift
        white[y, int(wx) - 2:int(wx) + 3] = 255
        yellow[y, int(yx) - 2:int(yx) + 3] = 255
        points.append((3.039 * y - 281.4, float(y)))
    return _blank_debug(white, yellow, points, 3.039)


def _sloped(near_slope: float, far_bend: float = 0.0):
    white = np.zeros((480, 640), np.uint8)
    yellow = np.zeros((480, 640), np.uint8)
    points = []
    for y in range(230, 321, 3):
        wx = 3.039 * y - 281.4
        if y >= 278:
            wx += (near_slope - 3.039) * (y - 278)
        else:
            wx += far_bend
        yx = -3.139 * y + 941.0
        white[y, max(0, int(wx) - 2):min(640, int(wx) + 3)] = 255
        yellow[y, max(0, int(yx) - 2):min(640, int(yx) + 3)] = 255
        points.append((wx, float(y)))
    return _blank_debug(white, yellow, points, near_slope)


def test_centered_straight_error_is_near_zero():
    steer = LaneSteer(PARAMS)
    out = steer.step(_symmetric())
    assert out.mode == STRAIGHT
    assert abs(out.error) < 0.08
    assert not out.white_only


def test_lane_center_to_the_right_commands_a_right_turn():
    # Delta positive error means turn left. A lane shifted right must be negative.
    steer = LaneSteer(PARAMS)
    out = steer.step(_symmetric(shift=40.0))
    assert out.mode == STRAIGHT
    assert out.error < -0.05


def test_far_white_bend_does_not_start_the_turn():
    steer = LaneSteer(PARAMS)
    vision = _sloped(near_slope=3.039, far_bend=-40.0)
    out = None
    for _ in range(5):
        out = steer.step(vision)
    assert out.mode == STRAIGHT
    assert not out.white_only


def test_near_white_curve_starts_a_white_only_turn():
    steer = LaneSteer(PARAMS)
    vision = _sloped(near_slope=3.70, far_bend=-30.0)
    out = None
    for _ in range(3):
        out = steer.step(vision)
    assert out.mode == TURN
    assert out.white_only
    assert 'not a fixed arc' in out.reason
    shifted = _sloped(near_slope=3.70, far_bend=-30.0)
    shifted.yellow_clean[:] = 0
    shifted.yellow_clean[250:300, 10:40] = 255
    held = steer.step(shifted)
    assert held.mode == TURN
    assert abs(held.error - out.error) < 0.08
    lost = _sloped(near_slope=3.70, far_bend=-30.0)
    lost.white_clean[:] = 0
    lost.white_fit = LineFit(0.0, 0.0, [], False)
    kept = steer.step(lost)
    assert kept.mode == TURN
    assert kept.white_only
    if abs(held.error) >= 0.18:
        assert abs(kept.error - held.error) < 1e-6
    else:
        assert abs(kept.error) >= 0.18


def test_missing_yellow_uses_the_white_half_lane_offset():
    error = keeper_error(None, 500.0, 640, 0.28)
    assert error is not None
    lane_x = 500.0 - 0.28 * 640
    assert abs(error - (lane_x - 320.0) / 320.0) < 1e-6
