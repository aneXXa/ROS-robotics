"""Lidar helpers: construction blocks and parking marker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import math

from lane_follower.geom import scan_xy


@dataclass
class LidarOut:
    front_min: float
    left_clear: float
    right_clear: float
    block_side: Optional[str]   # 'left'|'right'|None — side to AVOID toward (free side opposite)
    free_side: Optional[str]    # side with more clearance ahead
    marker_side: Optional[str]  # parking occupied side
    marker_range: float


def analyze_scan(
    ranges,
    angle_min: float,
    angle_inc: float,
    *,
    front_half_angle: float = 0.55,
    side_angle: float = 1.20,
    block_trigger: float = 0.85,
    marker_max: float = 1.60,
) -> LidarOut:
    front: List[Tuple[float, float]] = []  # (y_left, r)
    left_rs: List[float] = []
    right_rs: List[float] = []
    # Marker search: forward-left / forward-right sectors slightly elevated in y
    left_mark: List[float] = []
    right_mark: List[float] = []

    for r, a, xf, yl in scan_xy(ranges, angle_min, angle_inc, max_r=3.5):
        if abs(a) <= front_half_angle and xf > 0.08:
            front.append((yl, r))
        if 0.35 < a < side_angle:
            left_rs.append(r)
        if -side_angle < a < -0.35:
            right_rs.append(r)
        # Parking marker sits in bay off to the side of westbound lane
        if 0.15 < a < 1.4 and 0.25 < r < marker_max:
            left_mark.append(r)
        if -1.4 < a < -0.15 and 0.25 < r < marker_max:
            right_mark.append(r)

    front_min = min((r for _y, r in front), default=99.0)
    left_clear = min(left_rs, default=99.0)
    right_clear = min(right_rs, default=99.0)

    free_side = None
    block_side = None
    if front_min < block_trigger and front:
        # Which half of front sector is more blocked?
        left_hit = [r for y, r in front if y > 0.02]
        right_hit = [r for y, r in front if y < -0.02]
        left_m = min(left_hit, default=99.0)
        right_m = min(right_hit, default=99.0)
        if left_m < right_m - 0.05:
            block_side = 'left'
            free_side = 'right'
        elif right_m < left_m - 0.05:
            block_side = 'right'
            free_side = 'left'
        else:
            # Tie-break by side clearance
            if left_clear >= right_clear:
                free_side = 'left'
                block_side = 'right'
            else:
                free_side = 'right'
                block_side = 'left'

    marker_side = None
    marker_range = 99.0
    lm = min(left_mark, default=99.0)
    rm = min(right_mark, default=99.0)
    # Prefer closer compact hit as marker (green parking obstacle)
    if lm < 1.4 or rm < 1.4:
        if lm + 0.08 < rm:
            marker_side = 'left'
            marker_range = lm
        elif rm + 0.08 < lm:
            marker_side = 'right'
            marker_range = rm
        elif lm < 1.4 and rm < 1.4:
            # both — pick nearer
            if lm <= rm:
                marker_side = 'left'
                marker_range = lm
            else:
                marker_side = 'right'
                marker_range = rm

    return LidarOut(
        front_min=float(front_min),
        left_clear=float(left_clear),
        right_clear=float(right_clear),
        block_side=block_side,
        free_side=free_side,
        marker_side=marker_side,
        marker_range=float(marker_range),
    )
