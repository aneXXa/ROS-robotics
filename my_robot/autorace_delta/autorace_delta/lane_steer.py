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

from autorace_delta.lane_ridge import mask_track, pair_half_width, ridge_steer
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
        self.last_half: Optional[float] = None
        self.last_error = 0.0
        self.lost_frames = 0
        self.turn_sign = 0
        self.turn_frames = 0
        self.exit_votes_turn = 0

    def _hold_and_limit(
        self,
        error: float,
        reason: str,
        pair_ok: bool,
        width: int,
    ) -> tuple[float, str]:
        """Keep a turn sign, hold a lost lane briefly, and limit one-frame jumps."""
        _ = width
        if 'both edges lost' in reason:
            self.lost_frames += 1
            hold_n = int(self.p.get('lost_hold_frames', 4))
            if self.lost_frames <= hold_n:
                held = max(-0.12, min(0.12, self.last_error))
                error = held
                reason += '; hold last small error'
            else:
                error = 0.0
                reason += '; lost lane, error cleared'
        else:
            self.lost_frames = 0

        if pair_ok and abs(error) < 0.08:
            self.exit_votes_turn += 1
            need = 6 if self.turn_frames > 18 else 3
            if self.exit_votes_turn >= need:
                self.turn_sign = 0
                self.turn_frames = 0
        else:
            self.exit_votes_turn = 0

        if not pair_ok and abs(error) >= 0.08:
            sign = 1 if error > 0.0 else -1
            if self.turn_sign == 0:
                self.turn_sign = sign
                self.turn_frames = 1
            elif sign != self.turn_sign:
                # Outer arc still governs the turn. Do not flip on one bend.
                error = abs(error) * float(self.turn_sign)
                reason += '; keep turn sign'
                self.turn_frames += 1
            else:
                self.turn_frames += 1
        elif self.turn_sign != 0:
            self.turn_frames += 1
            if error * self.turn_sign < 0.0 and not pair_ok:
                error = abs(error) * float(self.turn_sign)
                reason += '; keep turn sign'

        self.last_error = float(error)
        return float(error), reason

    def _delta_error(self, keeper: Optional[float]) -> float:
        # Lane keeper turns right when its error is positive. Delta publishes
        # a positive error when the later drive block should turn left.
        if keeper is None:
            return 0.0
        return float(-keeper)

    def step(self, vision: VisionDebug) -> LaneOut:
        height, width = vision.white_clean.shape[:2]
        if str(self.p.get('vision_profile', 'sim')) == 'real':
            y0 = int(vision.crop_top or 0)
            y1 = int(vision.crop_bottom or height)
            yellow = mask_track(vision.yellow_clean, y0, y1, True)
            white = mask_track(vision.white_clean, y0, y1, False, yellow)
            width_px = int(vision.white_clean.shape[1])
            half = pair_half_width(yellow, white, y0, y1, width_px)
            if half is not None:
                self.last_half = half
            error, reason = ridge_steer(
                yellow, white, y0, y1, width_px, last_half=self.last_half
            )
            error, reason = self._hold_and_limit(error, reason, half is not None, width_px)
            self.mode = STRAIGHT
            _ = width
            return LaneOut(error, STRAIGHT, 'white only' in reason, reason)
        _ = height
        min_pixels = int(self.p.get('lane_min_pixels', 30))
        # robocar_lane uses 0.28 of the image width when one tape is missing.
        half = float(self.p.get('lane_half_frac', 0.28))
        yellow_x = mask_centroid_x(vision.yellow_clean, min_pixels)
        white_x = mask_centroid_x(vision.white_clean, min_pixels)
        # One law for the straight and the turn: no separate white-only mode.
        self.mode = STRAIGHT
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
        return LaneOut(
            error,
            STRAIGHT,
            False,
            f'lane center from {how}',
        )
