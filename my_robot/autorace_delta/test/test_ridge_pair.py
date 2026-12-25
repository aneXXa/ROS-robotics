"""Pair center and one-edge recovery. Positive error turns left."""

from autorace_delta.lane_ridge import pair_half_width, ridge_steer
from autorace_delta.lane_steer import LaneSteer
from autorace_delta.vision import LineFit, VisionDebug
import numpy as np


def _track(x_near, x_far, y0=230, y1=326, n=40):
    track = {}
    for i in range(n):
        t = i / max(n - 1, 1)
        y = int(round(y1 - 1 - t * (y1 - 1 - y0)))
        x = x_near + t * (x_far - x_near)
        track[y] = (float(x), int(x) - 2, int(x) + 2)
    return track


def test_valid_pair_holds_near_midpoint():
    yellow = _track(40.0, 160.0)
    white = _track(600.0, 480.0)
    assert pair_half_width(yellow, white, 230, 326, 640) is not None
    error, reason = ridge_steer(yellow, white, 230, 326, 640)
    assert 'ridge pair' in reason
    assert abs(error) < 0.08


def test_pair_shifted_right_commands_right():
    yellow = _track(80.0, 200.0)
    white = _track(630.0, 520.0)
    error, _reason = ridge_steer(yellow, white, 230, 326, 640)
    assert error < -0.05


def test_center_white_is_not_a_pair():
    yellow = _track(120.0, 160.0)
    white = _track(328.0, 330.0)
    assert pair_half_width(yellow, white, 230, 326, 640) is None
    error, reason = ridge_steer(yellow, white, 230, 326, 640)
    assert error == 0.0
    assert 'pair rejected' in reason


def test_white_only_recovers_left_without_a_large_jump():
    white = _track(620.0, 500.0)
    error, reason = ridge_steer({}, white, 230, 326, 640)
    assert error > 0.0
    assert error <= 0.28
    assert 'white only' in reason


def test_yellow_only_recovers_right_without_a_large_jump():
    yellow = _track(150.0, 260.0)
    error, reason = ridge_steer(yellow, {}, 230, 326, 640)
    assert error < 0.0
    assert error >= -0.28
    assert 'yellow only' in reason


def _debug(yellow, white):
    empty = np.zeros((480, 640), np.uint8)
    ref = LineFit(0.0, 0.0, [], True)
    return VisionDebug(
        white_mask=empty,
        yellow_mask=empty,
        white_clean=white,
        yellow_clean=yellow,
        horiz_mask=empty,
        white_fit=ref,
        yellow_fit=ref,
        ref_white=ref,
        ref_yellow=ref,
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
        crop_top=230,
        crop_bottom=326,
        crop_open=278,
    )


def test_lost_pair_holds_last_small_error():
    steer = LaneSteer({'vision_profile': 'real', 'lost_hold_frames': 4})
    yellow = np.zeros((480, 640), np.uint8)
    white = np.zeros((480, 640), np.uint8)
    for y in range(230, 326):
        yellow[y, 38:46] = 255
        white[y, 596:604] = 255
    first = steer.step(_debug(yellow, white))
    empty = np.zeros((480, 640), np.uint8)
    held = steer.step(_debug(empty, empty))
    assert abs(held.error) <= 0.12
    assert 'hold last small error' in held.reason
    _ = first
