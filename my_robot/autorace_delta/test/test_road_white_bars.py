"""Road-level white parking marks stay, and glare does not."""

from __future__ import annotations

import cv2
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
}


def _glare_frame() -> np.ndarray:
    img = np.zeros((480, 640, 3), np.uint8)
    img[:] = (40, 40, 40)
    img[:180, :] = (235, 235, 235)
    img[400:, :] = (220, 220, 220)
    img[70:110, 420:620] = (255, 255, 255)
    # Road-level parking bar, below the lane crop.
    img[340:356, 40:180] = (250, 250, 250)
    return img


def test_parking_keeps_the_road_bar_and_drops_glare():
    vision = DeltaVision(PARAMS)
    parked = vision.process(_glare_frame(), section=8)
    hsv = cv2.cvtColor(_glare_frame(), cv2.COLOR_BGR2HSV)
    bars = vision._road_white_bars(hsv)
    assert int(np.count_nonzero(bars[340:356, 40:180])) > 400
    assert int(np.count_nonzero(bars[:180])) == 0
    assert int(np.count_nonzero(bars[400:])) == 0
    assert int(np.count_nonzero(bars[70:110, 420:620])) == 0
    # The near bar is below the lane crop, and parking still reports it.
    assert int(np.count_nonzero(parked.horiz_mask[340:356, 40:180])) > 400
    assert int(np.count_nonzero(parked.horiz_mask[:180])) == 0
    assert int(np.count_nonzero(parked.horiz_mask[400:])) == 0


def test_lane_section_does_not_switch_to_the_parking_bar_mask():
    vision = DeltaVision(PARAMS)
    plain = vision.process(_glare_frame(), section=7)
    # Lane steering still uses the crop. The near parking bar stays outside it.
    assert int(np.count_nonzero(plain.horiz_mask[340:356, 40:180])) == 0
