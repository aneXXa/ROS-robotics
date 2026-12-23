"""Lidar helpers. laser_frame is yawed pi from base_link."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple


def wrap_pi(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


@dataclass
class LidarSituation:
    front_min: float
    left_min: float
    right_min: float
    rear_min: float
    block_side: Optional[str]
    free_side: Optional[str]
    marker_fwd: Optional[float]
    marker_left: Optional[float]
    points: List[Tuple[float, float]]
    left_lat: float = 99.0
    right_lat: float = 99.0


def analyze_scan(
    ranges,
    angle_min: float,
    angle_increment: float,
    *,
    front_half_angle: float = 0.55,
    block_trigger: float = 0.90,
) -> LidarSituation:
    front: List[Tuple[float, float]] = []
    left_rs: List[float] = []
    right_rs: List[float] = []
    rear_rs: List[float] = []
    points: List[Tuple[float, float]] = []
    marker_hits: List[Tuple[float, float]] = []
    left_lats: List[float] = []
    right_lats: List[float] = []

    n = len(ranges)
    for i in range(n):
        r = ranges[i]
        if r is None or not math.isfinite(r) or r <= 0.05 or r > 3.5:
            continue
        laser_a = angle_min + i * angle_increment
        ar = wrap_pi(laser_a + math.pi)
        xf = r * math.cos(ar)
        yl = r * math.sin(ar)
        points.append((xf, yl))
        if abs(ar) <= front_half_angle and xf > 0.05:
            front.append((yl, r))
        if 0.40 < ar < 1.30:
            left_rs.append(r)
        if -1.30 < ar < -0.40:
            right_rs.append(r)
        if abs(ar) > 2.40:
            rear_rs.append(r)
        # Lateral gap beside the chassis. A block stays visible here after the
        # front cone has already passed it.
        if -0.22 < xf < 0.42:
            if yl > 0.03:
                left_lats.append(yl)
            elif yl < -0.03:
                right_lats.append(-yl)
        # Occupied-bay marker sits left of a westbound car, beyond the near
        # block or curb. Near left hits are not the marker.
        if 0.45 < ar < 1.40 and 0.55 < yl < 1.20 and -0.50 < xf < 1.20:
            marker_hits.append((xf, yl))

    front_min = min((r for _y, r in front), default=99.0)
    left_min = min(left_rs, default=99.0)
    right_min = min(right_rs, default=99.0)
    rear_min = min(rear_rs, default=99.0)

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

    marker_fwd = None
    marker_left = None
    if len(marker_hits) >= 3:
        marker_fwd = float(sorted(p[0] for p in marker_hits)[len(marker_hits) // 2])
        marker_left = float(sorted(p[1] for p in marker_hits)[len(marker_hits) // 2])

    return LidarSituation(
        front_min=float(front_min),
        left_min=float(left_min),
        right_min=float(right_min),
        rear_min=float(rear_min),
        block_side=block_side,
        free_side=free_side,
        marker_fwd=marker_fwd,
        marker_left=marker_left,
        points=points,
        left_lat=float(min(left_lats, default=99.0)),
        right_lat=float(min(right_lats, default=99.0)),
    )
