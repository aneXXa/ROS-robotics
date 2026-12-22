"""Pure-pursuit follower for the known AutoRace centerline."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from lane_follower.geom import clamp, wrap_pi

Point = Tuple[float, float]


class PathFollower:
    def __init__(self, waypoints: Sequence[Point], lookahead: float = 0.28) -> None:
        self.pts: List[Point] = [(float(x), float(y)) for x, y in waypoints]
        self.lookahead = lookahead
        self.i = 0

    def reset_near(self, x: float, y: float) -> None:
        self.i = self._closest(x, y, 0, len(self.pts) - 1)

    def set_progress(self, index: int) -> None:
        self.i = max(0, min(int(index), len(self.pts) - 1))

    def progress(self) -> int:
        return self.i

    def _closest(self, x: float, y: float, lo: int, hi: int) -> int:
        best = lo
        best_d = 1e9
        for k in range(lo, hi + 1):
            px, py = self.pts[k]
            d = (px - x) ** 2 + (py - y) ** 2
            if d < best_d:
                best_d = d
                best = k
        return best

    def update(self, x: float, y: float) -> None:
        lo = max(0, self.i - 2)
        hi = min(len(self.pts) - 1, self.i + 18)
        cand = self._closest(x, y, lo, hi)
        px, py = self.pts[cand]
        # Ignore a closer point on a parallel stretch of the track.
        if math.hypot(px - x, py - y) <= 0.40 or cand <= self.i:
            self.i = cand

    def target(self, x: float, y: float) -> Point:
        self.update(x, y)
        dist = 0.0
        j = self.i
        while j + 1 < len(self.pts) and dist < self.lookahead:
            x0, y0 = self.pts[j]
            x1, y1 = self.pts[j + 1]
            dist += math.hypot(x1 - x0, y1 - y0)
            j += 1
        return self.pts[j]

    def command(self, x: float, y: float, yaw: float, speed: float, max_w: float = 1.05) -> Tuple[float, float]:
        tx, ty = self.target(x, y)
        dx, dy = tx - x, ty - y
        target_yaw = math.atan2(dy, dx)
        err = wrap_pi(target_yaw - yaw)
        # Differential robot: slow down when the heading error is large.
        v = speed * max(0.25, 1.0 - abs(err) / 1.2)
        w = clamp(2.2 * err, -max_w, max_w)
        if abs(err) > 0.9:
            v = min(v, 0.05)
        return float(v), float(w)

    def distance_to_path(self, x: float, y: float) -> float:
        self.update(x, y)
        px, py = self.pts[self.i]
        return math.hypot(px - x, py - y)
