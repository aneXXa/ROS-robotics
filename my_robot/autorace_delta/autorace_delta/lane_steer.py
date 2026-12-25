"""Lane error adapted from robocar_lane baseline.

The other package finds the left and right tape centroids and steers toward
their midpoint. One missing tape is replaced by a half-lane offset of 0.28
of the image width. The same error is used on a straight and on a turn.
Delta keeps its own crop and cleaned masks, flips the sign, and publishes
/delta/angular_error.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from autorace_delta.lane_ridge import mask_track, ridge_steer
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

    def step(self, vision: VisionDebug, straight_only: bool = False) -> LaneOut:
        height, width = vision.white_clean.shape[:2]
        if str(self.p.get('vision_profile', 'sim')) == 'real':
            y0 = int(vision.crop_top or 0)
            y1 = int(vision.crop_bottom or height)
            yellow = mask_track(vision.yellow_clean, y0, y1, True)
            white = mask_track(vision.white_clean, y0, y1, False, yellow)
            error, reason = ridge_steer(yellow, white, y0, y1, width)
            self.mode = STRAIGHT
            return LaneOut(error, STRAIGHT, False, reason)
        _ = height
        min_pixels = int(self.p.get('lane_min_pixels', 30))
        # robocar_lane uses 0.28 of the image width when one tape is missing.
        half = float(self.p.get('lane_half_frac', 0.28))
        yellow_mask = vision.yellow_clean
        white_mask = vision.white_clean
        if straight_only:
            # The next corner sits in the far crop. A straight trial follows
            # only the near tape, until the passed flag allows a turn.
            near = int(vision.crop_open or vision.near_y or 0)
            yellow_mask = yellow_mask.copy()
            white_mask = white_mask.copy()
            yellow_mask[:near, :] = 0
            white_mask[:near, :] = 0
        yellow_x = mask_centroid_x(yellow_mask, min_pixels)
        white_x = mask_centroid_x(white_mask, min_pixels)
        # One law for the straight and the turn: no separate white-only mode.
        self.mode = STRAIGHT
        if straight_only and yellow_x is None and white_x is None:
            # No near tape. Heading hold in delta keeps the straight trial
            # from starting the next corner.
            return LaneOut(0.0, STRAIGHT, False, 'straight trial waits for both tapes')
        keeper = keeper_error(yellow_x, white_x, width, half)
        error = self._delta_error(keeper)
        if straight_only and (yellow_x is None or white_x is None):
            # The bumpy straight often loses one near tape. A full half-lane
            # guess turned the car during BREAK, so the correction stays small.
            # Delta still clamps the straight trial and holds the road heading.
            error *= 0.45
        if yellow_x is not None and white_x is not None:
            how = 'both tape centroids'
        elif white_x is not None:
            how = 'white centroid, yellow missing'
        elif yellow_x is not None:
            how = 'yellow centroid, white missing'
        else:
            how = 'no tape centroid'
        if straight_only:
            how = 'near ' + how
            if yellow_x is None or white_x is None:
                how += '; one tape'
        return LaneOut(
            error,
            STRAIGHT,
            False,
            f'lane center from {how}',
        )
