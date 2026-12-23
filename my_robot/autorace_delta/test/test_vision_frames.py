"""Offline checks on saved simulation frames. Not a Gazebo pass."""

from pathlib import Path

import cv2

from autorace_delta.vision import DeltaVision

FRAMES = Path('/cursor/stores/bc-8ff4bacb-eff6-4392-8fe6-22fe7f9bd21b/media/autorace-lane-frames')

PARAMS = {
    'roi_top_frac': 0.46,
    'roi_bottom_frac': 0.70,
    'lane_rows': 10,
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
    'center_heading_gain': 0.42,
    'center_lateral_gain': 1.20,
    'center_lateral_norm_px': 70.0,
    'center_heading_norm_px': 40.0,
    'center_straight_px': 14.0,
    'lane_half_width_px': 100.0,
    'curve_norm_px': 36.0,
    'slope_norm': 1.20,
    'lateral_norm_px': 80.0,
    'white_h_low': 0, 'white_h_high': 179, 'white_s_low': 0, 'white_s_high': 55,
    'white_v_low': 210, 'white_v_high': 255,
    'yellow_h_low': 15, 'yellow_h_high': 40, 'yellow_s_low': 80, 'yellow_s_high': 255,
    'yellow_v_low': 140, 'yellow_v_high': 255,
    'horiz_bar_width_frac': 0.28,
    'stop_bar_open_px': 28,
    'crop_left_frac': 0.00,
    'crop_far_left_frac': 0.00,
    'crop_right_frac': 1.00,
    'crop_top_frac': 0.48,
    'crop_bottom_frac': 0.68,
    'zigzag_crop_top_frac': 0.46,
    'zigzag_crop_bottom_frac': 0.70,
    'zigzag_crop_far_left_frac': 0.00,
}


def _load(name: str):
    path = FRAMES / name
    img = cv2.imread(str(path))
    assert img is not None, path
    return img


def test_start_finds_white_edge():
    vis = DeltaVision(PARAMS).process(_load('default-start.jpg'))
    assert vis.used_white
    assert vis.white_fit.ok
    assert vis.used_center
    assert vis.going_straight
    assert abs(vis.raw_error) < 0.25


def test_stop_and_brake_marks_do_not_replace_the_white_edge():
    vision = DeltaVision(PARAMS)
    start = vision.process(_load('default-start.jpg'))
    brake = vision.process(_load('default-brake.jpg'))
    barrier = vision.process(_load('default-barrier.jpg'))
    assert brake.used_white
    assert barrier.used_white
    assert abs(brake.white_fit.slope - start.white_fit.slope) < 0.8
    assert brake.used_center
    assert barrier.used_center


def test_zigzag_frame_reports_a_bend_from_the_road_center():
    vis = DeltaVision(PARAMS).process(_load('default-zigzag.jpg'))
    assert vis.used_center
    assert vis.center_points
    assert not vis.going_straight


def test_turn_frame_keeps_the_current_yellow_and_drops_the_neighbor():
    path = Path(
        '/cursor/stores/bc-8ff4bacb-eff6-4392-8fe6-22fe7f9bd21b/media/'
        'autorace-center-steer/straight-end-camera.jpg'
    )
    img = cv2.imread(str(path))
    assert img is not None, path
    vis = DeltaVision(PARAMS).process(img, 3)
    assert vis.used_yellow
    assert vis.yellow_fit.ok
    # The neighboring yellow sits further left. The current yellow is nearer
    # the white edge, around x=160 on the mid rows of this frame.
    near = [pt[0] for pt in vis.yellow_fit.points if 250 <= pt[1] <= 270]
    assert near
    assert min(near) > 120.0
    assert 'rejected second yellow' in vis.reason
