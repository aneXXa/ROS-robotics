"""Offline checks for white-only turn hold and zigzag handling."""

from __future__ import annotations

import math
from types import SimpleNamespace

from autorace_delta.turn import LINE, TURN, ZIGZAG, TurnController
from autorace_delta.vision import LineFit


PARAMS = {
    'slope_norm': 1.20,
    'lateral_norm_px': 80.0,
    'heading_gain': 0.55,
    'lateral_gain': 0.90,
    'zigzag_bend_gain': 0.55,
    'turn_bend_norm_px': 40.0,
    'turn_enter_px': 16.0,
    'turn_straight_px': 10.0,
    'turn_enter_frames': 3,
    'turn_exit_frames': 4,
    'turn_hold_error': 0.42,
    'turn_white_gain': 0.55,
    'zigzag_abort_deg': 55.0,
}


def _vision(bend_left: bool = False, bend_right: bool = False, yellow_shift: float = 0.0):
    ref_white = LineFit(-281.4, 3.039, [], True)
    # Straight samples: near y=300, far y=240.
    near_y = 300.0
    far_y = 240.0
    white_near = ref_white.x_at(near_y)
    white_far = ref_white.x_at(far_y)
    if bend_left:
        white_far -= 36.0
    if bend_right:
        white_far += 36.0
    points = []
    for y in range(230, 311, 4):
        x = ref_white.x_at(float(y))
        if bend_left and y <= 260:
            x -= 36.0
        if bend_right and y <= 260:
            x += 36.0
        points.append((x, float(y)))
    white_fit = LineFit(white_near - 3.039 * near_y, 3.039, points, True)
    return SimpleNamespace(
        used_white=True,
        white_fit=white_fit,
        white_near_x=white_near,
        white_far_x=white_far,
        ref_white=ref_white,
        near_y=int(near_y),
        crop_top=221,
        crop_bottom=336,
        crop_open=278,
        used_yellow=True,
        yellow_shift=yellow_shift,
    )


def _enter(ctrl: TurnController, vision, yaw: float = 0.0):
    out = None
    for _ in range(3):
        out = ctrl.step(vision, yaw, 3, 0.01)
    return out


def test_left_turn_uses_white_and_holds_until_ninety_degrees():
    ctrl = TurnController(PARAMS)
    vision = _vision(bend_left=True)
    started = _enter(ctrl, vision, 0.0)
    assert started.state == TURN
    assert started.white_only
    assert started.direction == 1
    assert started.error > 0.25
    # A yellow shift must not change the held turn. The controller never reads yellow.
    shifted = _vision(bend_left=True, yellow_shift=80.0)
    held = ctrl.step(shifted, math.radians(40.0), 3, -0.8)
    assert held.state == TURN
    assert held.white_only
    assert abs(held.error - started.error) < 0.05
    done = ctrl.step(_vision(), math.radians(92.0), 3, 0.02)
    assert done.state == LINE
    assert 'turn done' in done.reason


def test_right_turn_holds_negative_error():
    ctrl = TurnController(PARAMS)
    started = _enter(ctrl, _vision(bend_right=True), 0.0)
    assert started.state == TURN
    assert started.direction == -1
    assert started.error < -0.25


def test_zigzag_reverse_does_not_hold_one_arc():
    ctrl = TurnController(PARAMS)
    _enter(ctrl, _vision(bend_left=True), 0.0)
    # The white edge reverses after only 20 deg, as on the zigzag.
    reversed_out = ctrl.step(_vision(bend_right=True), math.radians(20.0), 5, 0.0)
    assert reversed_out.state == ZIGZAG
    assert reversed_out.white_only
    assert 'not a fixed arc' in reversed_out.reason
    # It stays in white following instead of waiting for 90 deg.
    still = ctrl.step(_vision(bend_right=True), math.radians(80.0), 5, 0.0)
    assert still.state == ZIGZAG


def test_zigzag_ends_when_the_white_edge_disappears():
    ctrl = TurnController(PARAMS)
    _enter(ctrl, _vision(bend_left=True), 0.0)
    reversed_out = ctrl.step(_vision(bend_right=True), math.radians(20.0), 5, 0.0)
    assert reversed_out.state == ZIGZAG
    missing = _vision()
    missing.used_white = False
    missing.white_fit = LineFit(-281.4, 3.039, [], False)
    out = reversed_out
    for _ in range(4):
        out = ctrl.step(missing, math.radians(40.0), 5, 0.04)
    assert out.state == LINE


def test_finished_corner_does_not_start_another_hold_while_still_bent():
    ctrl = TurnController(PARAMS)
    _enter(ctrl, _vision(bend_left=True), 0.0)
    done = ctrl.step(_vision(bend_left=True), math.radians(92.0), 3, 0.02)
    assert done.state == LINE
    # The exit still looks bent, but the heading is already on the next road.
    again = ctrl.step(_vision(bend_left=True), math.radians(92.0), 3, 0.02)
    assert again.state == LINE
    assert 'settle' in again.reason


def test_begin_left_holds_a_positive_corner_command():
    ctrl = TurnController(PARAMS)
    ctrl.begin_left(math.pi / 2.0)
    held = ctrl.step(_vision(bend_right=True), math.pi / 2.0, 5, 0.0)
    assert held.state == TURN
    assert held.direction == 1
    assert held.error > 0.0
    still = ctrl.step(_vision(bend_right=True), math.pi / 2.0 + 0.2, 5, 0.0)
    assert still.state == TURN
    assert still.direction == 1


def test_north_approach_ignores_a_left_bend_until_heading_leaves_north():
    params = dict(PARAMS)
    params['north_approach_right_only'] = True
    ctrl = TurnController(params)
    left = _vision(bend_left=True)
    out = None
    for _ in range(4):
        out = ctrl.step(left, math.pi / 2.0, 5, 0.01)
    assert out.state == LINE
    right = None
    for _ in range(3):
        right = ctrl.step(_vision(bend_right=True), math.pi / 2.0, 5, 0.01)
    assert right.state == TURN
    assert right.direction == -1


def test_closing_corner_extends_to_one_eighty_while_white_still_bends():
    ctrl = TurnController(PARAMS)
    _enter(ctrl, _vision(bend_left=True), 0.0)
    mid = ctrl.step(_vision(bend_left=True), math.radians(110.0), 11, 0.0)
    assert mid.state == TURN
    assert mid.target_deg == 180.0
    done = ctrl.step(_vision(), math.radians(178.0), 11, 0.0)
    assert done.state == LINE
