"""Pose helpers and AutoRace 2026 map constants (odom frame from spawn)."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

Pose = Tuple[float, float, float]  # x, y, yaw
Cmd = Tuple[float, float]  # v, w

# Spawn in world: (-1.42, -1.74, yaw=0). Odometry origin = spawn.
# Brake paint world X [1.12, 1.48] → odom X [2.54, 2.90], length 0.36 m.
# First timing gate is 0.16 m after start; gate→brake entry = 2.38 m.
GATE1_X = 0.16
BRAKE_ENTRY_X = 2.54
BRAKE_EXIT_X = 2.90
# Full body on zone: axle ∈ [entry+0.213, exit-0.066] = [2.753, 2.834]
BRAKE_STOP_X = 2.794

# East straight (bumps), world x=2.10 → odom x=3.52; bumps at odom y 1.27 / 1.95
EAST_X = 3.52
BUMP1_Y = 1.27
BUMP2_Y = 1.95

# Robot footprint relative to axle
FRONT_X = 0.066
REAR_X = -0.213
HALF_WIDTH = 0.11025


def wrap_pi(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def yaw_from_quat(z: float, w: float) -> float:
    return float(math.atan2(2.0 * w * z, 1.0 - 2.0 * z * z))


def relative_pose(start: Pose, now: Pose) -> Tuple[float, float, float]:
    """(forward, left, d_yaw) in start body frame."""
    x0, y0, yaw0 = start
    x, y, yaw = now
    dx, dy = x - x0, y - y0
    c, s = math.cos(yaw0), math.sin(yaw0)
    return float(c * dx + s * dy), float(-s * dx + c * dy), wrap_pi(yaw - yaw0)


def clamp(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v)))


def quat_roll(x: float, y: float, z: float, w: float) -> float:
    return float(math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))


def scan_xy(ranges, angle_min: float, angle_inc: float, max_r: float = 3.0):
    """Yield (range, angle, x_fwd, y_left) for valid beams."""
    for i, r in enumerate(ranges):
        if r is None or not math.isfinite(r) or r <= 0.05 or r > max_r:
            continue
        a = angle_min + i * angle_inc
        yield float(r), float(a), float(r * math.cos(a)), float(r * math.sin(a))
