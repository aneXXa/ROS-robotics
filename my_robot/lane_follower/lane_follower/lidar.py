"""Lidar helpers. Scan angles are in laser_frame, which is yawed pi from base_link."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

from lane_follower.geom import scan_xy, wrap_pi


@dataclass
class LidarOut:
    front_min: float
    left_min: float
    right_min: float
    block_side: Optional[str]
    free_side: Optional[str]
    marker_side: Optional[str]
    marker_range: float


def _robot_angle(laser_angle: float) -> float:
    # laser_frame is yawed pi from base_link, so scan angle 0 points backward.
    return wrap_pi(laser_angle + math.pi)


def analyze_scan(
    ranges,
    angle_min: float,
    angle_increment: float,
    *,
    front_half_angle: float = 0.55,
    block_trigger: float = 0.90,
    marker_max: float = 1.70,
) -> LidarOut:
    front: List[Tuple[float, float]] = []
    left_rs: List[float] = []
    right_rs: List[float] = []
    left_mark: List[float] = []
    right_mark: List[float] = []

    for r, a, _xf, _yl in scan_xy(ranges, angle_min, angle_increment, max_r=3.5):
        ar = _robot_angle(a)
        xf = r * math.cos(ar)
        yl = r * math.sin(ar)
        if abs(ar) <= front_half_angle and xf > 0.05:
            front.append((yl, r))
        if 0.40 < ar < 1.30:
            left_rs.append(r)
        if -1.30 < ar < -0.40:
            right_rs.append(r)
        # Parking marker sits beside the westbound lane, ahead and to one side.
        if 0.20 < ar < 1.45 and 0.20 < r < marker_max and xf > -0.05:
            left_mark.append(r)
        if -1.45 < ar < -0.20 and 0.20 < r < marker_max and xf > -0.05:
            right_mark.append(r)

    front_min = min((r for _y, r in front), default=99.0)
    left_min = min(left_rs, default=99.0)
    right_min = min(right_rs, default=99.0)

    free_side = None
    block_side = None
    if front_min < block_trigger and front:
        left_hit = [r for y, r in front if y > 0.02]
        right_hit = [r for y, r in front if y < -0.02]
        left_m = min(left_hit, default=99.0)
        right_m = min(right_hit, default=99.0)
        if left_m + 0.04 < right_m:
            block_side = 'left'
            free_side = 'right'
        elif right_m + 0.04 < left_m:
            block_side = 'right'
            free_side = 'left'
        elif left_min >= right_min:
            free_side = 'left'
            block_side = 'right'
        else:
            free_side = 'right'
            block_side = 'left'

    marker_side = None
    marker_range = 99.0
    lm = min(left_mark, default=99.0)
    rm = min(right_mark, default=99.0)
    if lm < marker_max or rm < marker_max:
        if lm + 0.08 < rm:
            marker_side = 'left'
            marker_range = lm
        elif rm + 0.08 < lm:
            marker_side = 'right'
            marker_range = rm

    return LidarOut(
        front_min=float(front_min),
        left_min=float(left_min),
        right_min=float(right_min),
        block_side=block_side,
        free_side=free_side,
        marker_side=marker_side,
        marker_range=float(marker_range),
    )
