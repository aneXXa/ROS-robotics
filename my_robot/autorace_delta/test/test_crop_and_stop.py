"""Offline checks for the lane crop and horizontal stop marks.

These frames are drawn, not captured from Gazebo. They check that the crop
keeps the current lane edges, drops a neighboring yellow and a bright border,
and that a horizontal stop bar does not change the white-edge slope.
"""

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
    'stop_bar_open_px': 28,
    'horiz_close_px': 11,
    'horiz_bar_max_height_px': 26,
    'horiz_bar_aspect': 3.0,
    'horiz_run_min_px': 32,
    'horiz_bar_dilate_px': 3,
    'edge_track_jump_px': 22.0,
    'curve_travel_px': 18.0,
    'curve_turn_norm_px': 46.0,
    'curve_turn_gain': 0.85,
    'curve_hold_gain': 0.40,
}


def _road(stop: bool = False, neighbor: bool = False, surround: bool = False) -> np.ndarray:
    img = np.zeros((480, 640, 3), np.uint8)
    img[:] = (40, 40, 40)
    if surround:
        img[:200, :] = (230, 230, 230)
        # Far side clutter. The near white edge sits on the right border, so the
        # right clutter stays in the upper part of the crop only.
        img[200:250, :40] = (210, 210, 210)
        img[200:250, 600:] = (210, 210, 210)
    for y in range(480):
        wx = int(round(-281.4 + 3.039 * y))
        yx = int(round(941.0 - 3.139 * y))
        if 0 <= wx < 640:
            img[y, max(0, wx - 4):min(640, wx + 5)] = (245, 245, 245)
        if 0 <= yx < 640:
            img[y, max(0, yx - 4):min(640, yx + 5)] = (0, 220, 255)
        if neighbor:
            nx = yx - 90
            if 0 <= nx < 640:
                img[y, max(0, nx - 4):min(640, nx + 5)] = (0, 220, 255)
    if stop:
        img[274:287, 180:460] = (250, 250, 250)
    return img


def test_plain_lane_is_found_inside_the_crop():
    vis = DeltaVision(PARAMS).process(_road())
    assert vis.used_white and vis.white_fit.ok
    assert vis.used_yellow and vis.yellow_fit.ok
    assert abs(vis.white_fit.slope - 3.039) < 0.2
    assert abs(vis.yellow_fit.slope + 3.139) < 0.2
    assert vis.crop_top == int(round(480 * 0.46))
    assert vis.crop_far_left == int(round(640 * 0.27))
    assert vis.crop_open == int(round(480 * 0.58))
    white_ys = [p[1] for p in vis.white_fit.points]
    yellow_ys = [p[1] for p in vis.yellow_fit.points]
    assert min(white_ys) <= vis.crop_top + 8
    assert max(white_ys) >= vis.crop_open
    assert min(yellow_ys) <= vis.crop_top + 8
    assert max(yellow_ys) >= vis.crop_open - 4
    assert vis.going_straight
    # Paint outside the crop is cleared before the line search.
    assert int(np.count_nonzero(vis.white_clean[:vis.crop_top])) == 0
    assert int(np.count_nonzero(vis.yellow_clean[vis.crop_bottom:])) == 0


def test_stop_bar_does_not_replace_the_white_edge():
    vision = DeltaVision(PARAMS)
    plain = vision.process(_road())
    stopped = vision.process(_road(stop=True))
    assert stopped.used_white and stopped.white_fit.ok
    assert abs(stopped.white_fit.slope - plain.white_fit.slope) < 0.15
    assert abs(stopped.raw_error - plain.raw_error) < 0.08
    assert int(np.count_nonzero(stopped.horiz_mask)) > 0


def test_neighbor_yellow_outside_the_crop_is_ignored():
    vision = DeltaVision(PARAMS)
    plain = vision.process(_road())
    neighbor = vision.process(_road(neighbor=True))
    assert neighbor.used_yellow and neighbor.yellow_fit.ok
    assert abs(neighbor.yellow_fit.slope - plain.yellow_fit.slope) < 0.2
    assert abs(neighbor.raw_error - plain.raw_error) < 0.08


def test_neighbor_white_outside_the_crop_is_ignored():
    vision = DeltaVision(PARAMS)
    plain = vision.process(_road())
    img = _road()
    for y in range(480):
        wx = int(round(-281.4 + 3.039 * y)) + 90
        if 0 <= wx < 640:
            img[y, max(0, wx - 4):min(640, wx + 5)] = (245, 245, 245)
    neighbor = vision.process(img)
    assert neighbor.used_white and neighbor.white_fit.ok
    assert abs(neighbor.white_fit.slope - plain.white_fit.slope) < 0.2
    assert abs(neighbor.raw_error - plain.raw_error) < 0.08


def _yellow_stack() -> np.ndarray:
    img = _road()
    # Several near-horizontal yellow stripes, the pattern left on the mask
    # when a stop or cross bar breaks into stacked fragments.
    for y in range(248, 292, 7):
        img[y:y + 4, 190:455] = (0, 220, 255)
    return img


def _curve(left: bool) -> np.ndarray:
    img = np.zeros((480, 640, 3), np.uint8)
    img[:] = (40, 40, 40)
    shift = -70.0 if left else 70.0
    for y in range(480):
        # Near the bottom the edges match the straight reference. Farther up
        # both edges travel sideways, as they do through a bend.
        t = min(1.0, max(0.0, (320.0 - float(y)) / 90.0))
        wx = int(round(-281.4 + 3.039 * y + shift * t))
        yx = int(round(941.0 - 3.139 * y + shift * t))
        if 0 <= wx < 640:
            img[y, max(0, wx - 6):min(640, wx + 7)] = (245, 245, 245)
        if 0 <= yx < 640:
            img[y, max(0, yx - 6):min(640, yx + 7)] = (0, 220, 255)
    return img


def test_stacked_yellow_bars_do_not_steer():
    vision = DeltaVision(PARAMS)
    plain = vision.process(_road(), section=3)
    stacked = vision.process(_yellow_stack(), section=3)
    band = stacked.yellow_clean[248:292, 190:455]
    assert int(np.count_nonzero(band)) < 40
    assert stacked.used_yellow and stacked.yellow_fit.ok
    assert abs(stacked.yellow_fit.slope - plain.yellow_fit.slope) < 0.25
    assert abs(stacked.raw_error - plain.raw_error) < 0.12


def test_white_stop_bar_is_kept_on_parking_and_door_but_does_not_steer():
    vision = DeltaVision(PARAMS)
    plain = vision.process(_road())
    parked = vision.process(_road(stop=True), section=8)
    door = vision.process(_road(stop=True), section=10)
    ignored = vision.process(_road(stop=True), section=3)
    bar = (slice(274, 287), slice(180, 460))
    assert int(np.count_nonzero(parked.white_clean[bar])) > 200
    assert int(np.count_nonzero(door.white_clean[bar])) > 200
    assert int(np.count_nonzero(ignored.white_clean[bar])) < 40
    assert parked.kept_white_marks and door.kept_white_marks
    assert not ignored.kept_white_marks
    assert abs(parked.raw_error - plain.raw_error) < 0.10
    assert abs(ignored.raw_error - plain.raw_error) < 0.10


def test_left_curve_on_free_move_turns_left():
    vision = DeltaVision(PARAMS)
    bent = vision.process(_curve(left=True), section=3)
    straight = vision.process(_road(), section=3)
    assert bent.curve_mode
    assert bent.used_white and bent.used_yellow
    assert bent.raw_error > 0.18
    assert bent.raw_error > straight.raw_error + 0.15
    assert 'curve ribbon' in bent.reason


def test_right_curve_on_free_move_turns_right():
    vision = DeltaVision(PARAMS)
    bent = vision.process(_curve(left=False), section=5)
    assert bent.curve_mode
    assert bent.raw_error < -0.18
    assert 'curve ribbon' in bent.reason


def test_bright_surroundings_do_not_become_the_white_edge():
    vision = DeltaVision(PARAMS)
    plain = vision.process(_road())
    surrounded = vision.process(_road(surround=True))
    assert surrounded.used_white and surrounded.white_fit.ok
    assert abs(surrounded.white_fit.slope - plain.white_fit.slope) < 0.2
    assert abs(surrounded.raw_error - plain.raw_error) < 0.08
