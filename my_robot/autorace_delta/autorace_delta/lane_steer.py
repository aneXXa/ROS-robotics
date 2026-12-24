"""Straight and turn steering adapted from robocar_lane baseline.

The other package finds the yellow and white tape centroids in the camera
ROI and steers toward their midpoint. One missing tape is replaced by a
half-lane offset. Delta keeps its own crop and cleaned masks, and publishes
the same kind of error on /delta/angular_error.

A turn does not start when only the far white edge leaves the straight
reference. It starts after the near white edge itself has turned. During
that turn the error comes from the white line only. The path is followed
continuously, so a zigzag is not one fixed arc.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from autorace_delta.vision import VisionDebug

STRAIGHT = 'STRAIGHT'
TURN = 'TURN'


@dataclass
class LaneOut:
    error: float
    mode: str
    white_only: bool
    reason: str


def mask_centroid_x(mask: np.ndarray, min_pixels: int) -> Optional[float]:
    if mask is None or int(np.count_nonzero(mask)) < min_pixels:
        return None
    moments = cv2.moments((mask > 0).astype(np.uint8))
    if moments['m00'] <= 1e-6:
        return None
    return float(moments['m10'] / moments['m00'])


def keeper_error(
    yellow_x: Optional[float],
    white_x: Optional[float],
    width: int,
    half_lane_frac: float,
) -> Optional[float]:
    """Lane-keeper error. Positive means the lane center is right of mid-image."""
    lane_x: Optional[float] = None
    if yellow_x is not None and white_x is not None:
        lane_x = 0.5 * (yellow_x + white_x)
    elif yellow_x is not None:
        lane_x = yellow_x + half_lane_frac * width
    elif white_x is not None:
        lane_x = white_x - half_lane_frac * width
    if lane_x is None:
        return None
    return float((lane_x - (width * 0.5)) / (width * 0.5))


def far_white_residual(vision: VisionDebug) -> Optional[float]:
    """How far the far white samples sit off the straight near white line."""
    points = list(vision.white_fit.points) if vision.white_fit.points else []
    split = float(vision.crop_open or vision.near_y)
    near = [pt for pt in points if pt[1] >= split]
    far = [pt for pt in points if pt[1] < split - 8.0]
    if len(near) < 3 or len(far) < 2:
        return None
    ys = np.array([pt[1] for pt in near], dtype=float)
    xs = np.array([pt[0] for pt in near], dtype=float)
    if float(ys.max() - ys.min()) < 4.0:
        return None
    slope, x0 = np.polyfit(ys, xs, 1)
    residuals = [pt[0] - (x0 + slope * pt[1]) for pt in far]
    return float(np.median(residuals))


def near_white_slope(vision: VisionDebug) -> Optional[float]:
    points = list(vision.white_fit.points) if vision.white_fit.points else []
    split = float(vision.crop_open or vision.near_y)
    near = [pt for pt in points if pt[1] >= split]
    if len(near) < 3:
        return None
    ys = np.array([pt[1] for pt in near], dtype=float)
    xs = np.array([pt[0] for pt in near], dtype=float)
    if float(ys.max() - ys.min()) < 4.0:
        return None
    slope, _x0 = np.polyfit(ys, xs, 1)
    return float(slope)


class LaneSteer:
    def __init__(self, p: dict) -> None:
        self.p = p
        self.reset()

    def reset(self) -> None:
        self.mode = STRAIGHT
        self.enter_votes = 0
        self.exit_votes = 0
        self.last_turn_error = 0.0
        self.straight_slope: Optional[float] = None

    def _delta_error(self, keeper: Optional[float]) -> float:
        # Lane keeper turns right when its error is positive. Delta publishes
        # a positive error when the later drive block should turn left.
        if keeper is None:
            return 0.0
        return float(-keeper)

    def step(self, vision: VisionDebug) -> LaneOut:
        height, width = vision.white_clean.shape[:2]
        _ = height
        min_pixels = int(self.p.get('lane_min_pixels', 30))
        # 0.28 is the other package's half-lane fraction. This camera and crop
        # put the straight white centroid farther from the image center, so the
        # default follows the measured straight offset.
        half = float(self.p.get('lane_half_frac', 0.37))
        yellow_x = mask_centroid_x(vision.yellow_clean, min_pixels)
        white_x = mask_centroid_x(vision.white_clean, min_pixels)

        slope = near_white_slope(vision)
        far_residual = far_white_residual(vision)
        ref_slope = float(vision.ref_white.slope)
        if self.straight_slope is None:
            self.straight_slope = ref_slope
        baseline = self.straight_slope
        enter_delta = float(self.p.get('turn_near_slope', 0.75))
        exit_delta = float(self.p.get('turn_near_straight', 0.22))
        far_straight_px = float(self.p.get('turn_straight_px', 10.0))
        near_turned = slope is not None and abs(slope - baseline) >= enter_delta
        near_straight = slope is not None and abs(slope - baseline) <= exit_delta
        far_straight = far_residual is not None and abs(far_residual) <= far_straight_px

        if self.mode == STRAIGHT:
            if near_turned:
                self.enter_votes += 1
            else:
                self.enter_votes = 0
            if self.enter_votes >= int(self.p.get('turn_enter_frames', 3)):
                self.mode = TURN
                self.enter_votes = 0
                self.exit_votes = 0
        else:
            # A near slope that briefly looks straight is not the exit. The far
            # white edge must also lie on the near straight line again.
            if near_straight and far_straight:
                self.exit_votes += 1
            else:
                self.exit_votes = 0
            if self.exit_votes >= int(self.p.get('turn_exit_frames', 4)):
                self.mode = STRAIGHT
                self.exit_votes = 0
                self.enter_votes = 0

        if self.mode == TURN:
            # White line only. A missing yellow tape must not pull the turn.
            keeper = keeper_error(None, white_x, width, half)
            if keeper is None:
                # White left the crop. Keep the last white-line error instead of
                # dropping to zero or switching to the yellow line.
                error = self.last_turn_error
                if abs(error) < 0.18:
                    error = 0.28 if self.last_turn_error >= 0.0 else -0.28
            else:
                error = self._delta_error(keeper)
                self.last_turn_error = error
            side = 'left' if error >= 0.0 else 'right'
            slope_txt = 'none' if slope is None else f'{slope:.3f}'
            return LaneOut(
                error,
                TURN,
                True,
                (
                    f'turn TURN {side} white-only near_slope={slope_txt} '
                    f'ref={ref_slope:.3f}; not a fixed arc'
                ),
            )

        keeper = keeper_error(yellow_x, white_x, width, half)
        error = self._delta_error(keeper)
        if yellow_x is not None and white_x is not None:
            how = 'both tape centroids'
        elif white_x is not None:
            how = 'white centroid, yellow missing'
        elif yellow_x is not None:
            how = 'yellow centroid, white missing'
        else:
            how = 'no tape centroid'
        slope_txt = 'none' if slope is None else f'{slope:.3f}'
        return LaneOut(
            error,
            STRAIGHT,
            False,
            f'straight lane center from {how}; near white slope={slope_txt}',
        )
