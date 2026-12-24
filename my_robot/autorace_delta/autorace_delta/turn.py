"""Turn hold from the white edge and a known yaw change.

Ordinary corners on this track keep one direction until a fixed angle.
The zigzag reverses before that angle, so it is followed from the white
line instead of one held arc. Yellow is not used while a turn is active.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

LINE = 'LINE'
TURN = 'TURN'
ZIGZAG = 'ZIGZAG'

# Measured on the known centerline. Corners are about 90 deg, radius about
# 0.45-0.75 m. The closing corner back to the start straight is about 180 deg.
TURN_ANGLE_RAD = math.radians(90.0)
UTURN_ANGLE_RAD = math.radians(180.0)
TURN_RADIUS_M = 0.55


def wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


@dataclass
class TurnOut:
    error: float
    state: str
    direction: int
    progress_deg: float
    target_deg: float
    white_only: bool
    reason: str


class TurnController:
    def __init__(self, p: dict) -> None:
        self.p = p
        self.reset()

    def reset(self) -> None:
        self.state = LINE
        self.direction = 0
        self.yaw0: Optional[float] = None
        self.target = TURN_ANGLE_RAD
        self.enter_votes = 0
        self.straight_votes = 0
        self.last_bend = 0.0

    def white_bend(self, vision) -> float:
        """Far white edge versus the straight reference. Negative means a left bend."""
        points = list(vision.white_fit.points) if vision.white_fit.points else []
        if len(points) < 4 and (vision.white_near_x is None or vision.white_far_x is None):
            return 0.0
        if len(points) >= 4:
            ordered = sorted(points, key=lambda pt: pt[1])
            cut = max(1, len(ordered) // 3)
            far = ordered[:cut]
            near = ordered[-cut:]
            far_x = float(sum(pt[0] for pt in far) / len(far))
            near_x = float(sum(pt[0] for pt in near) / len(near))
            far_y = float(sum(pt[1] for pt in far) / len(far))
            near_y = float(sum(pt[1] for pt in near) / len(near))
        else:
            near_x = float(vision.white_near_x)
            far_x = float(vision.white_far_x)
            near_y = 0.5 * (float(vision.crop_open) + float(vision.crop_bottom))
            far_y = 0.5 * (float(vision.crop_top) + float(vision.crop_open))
        measured = far_x - near_x
        expected = vision.ref_white.x_at(far_y) - vision.ref_white.x_at(near_y)
        return measured - expected

    def _white_error(self, vision, bend: float) -> float:
        if not vision.used_white or not vision.white_fit.ok:
            return 0.0
        slope_norm = float(self.p.get('slope_norm', 1.20))
        lat_norm = float(self.p.get('lateral_norm_px', 80.0))
        heading = (vision.ref_white.slope - vision.white_fit.slope) / max(slope_norm, 1e-3)
        near_y = float(vision.near_y)
        lateral = (
            vision.ref_white.x_at(near_y) - vision.white_fit.x_at(near_y)
        ) / max(lat_norm, 1.0)
        # A left bend moves the far white edge left, so the bend term is positive.
        bend_norm = float(self.p.get('turn_bend_norm_px', 40.0))
        bend_term = -bend / max(bend_norm, 1.0)
        return (
            float(self.p.get('heading_gain', 0.55)) * heading
            + float(self.p.get('lateral_gain', 0.90)) * lateral
            + float(self.p.get('zigzag_bend_gain', 0.55)) * bend_term
        )

    def _white_lateral(self, vision) -> float:
        if not vision.used_white or not vision.white_fit.ok:
            return 0.0
        lat_norm = float(self.p.get('lateral_norm_px', 80.0))
        near_y = float(vision.near_y)
        return (
            vision.ref_white.x_at(near_y) - vision.white_fit.x_at(near_y)
        ) / max(lat_norm, 1.0)

    def step(self, vision, yaw: Optional[float], section: int, line_error: float) -> TurnOut:
        # Parking owns the steering while the maneuver is active.
        if int(section) == 8:
            self.reset()
            return TurnOut(line_error, LINE, 0, 0.0, 0.0, False, 'turn idle: parking')

        bend = self.white_bend(vision)
        enter = float(self.p.get('turn_enter_px', 16.0))
        straight_px = float(self.p.get('turn_straight_px', 10.0))
        white_ok = bool(vision.used_white and vision.white_fit.ok)

        if self.state == LINE:
            if white_ok and abs(bend) >= enter:
                self.enter_votes += 1
            else:
                self.enter_votes = 0
            need = int(self.p.get('turn_enter_frames', 3))
            if self.enter_votes >= need and yaw is not None:
                self.direction = 1 if bend < 0.0 else -1
                self.yaw0 = float(yaw)
                self.target = TURN_ANGLE_RAD
                self.state = TURN
                self.straight_votes = 0
                self.enter_votes = 0
            elif self.enter_votes >= need:
                # No yaw yet: follow the white line through the bend.
                self.state = ZIGZAG
                self.direction = 1 if bend < 0.0 else -1
            else:
                self.last_bend = bend
                return TurnOut(
                    line_error, LINE, 0, 0.0, 0.0, False,
                    f'turn LINE white_bend={bend:+.1f}px',
                )

        if self.state == TURN:
            progress = 0.0
            if yaw is not None and self.yaw0 is not None:
                progress = self.direction * wrap_pi(float(yaw) - self.yaw0)
            progress_deg = math.degrees(progress)
            target_deg = math.degrees(self.target)
            reverse_before = math.radians(float(self.p.get('zigzag_abort_deg', 55.0)))
            reversed_bend = white_ok and bend * self.direction > enter
            if reversed_bend and progress < reverse_before:
                self.state = ZIGZAG
                self.straight_votes = 0
            else:
                # The closing corner keeps bending past 90 deg. Extend the hold
                # only while the white edge is still turning the same way.
                if (
                    self.target < UTURN_ANGLE_RAD - 0.1
                    and progress > math.radians(100.0)
                    and white_ok
                    and bend * self.direction < -enter
                ):
                    self.target = UTURN_ANGLE_RAD
                    target_deg = 180.0
                hold = float(self.p.get('turn_hold_error', 0.42))
                white_gain = float(self.p.get('turn_white_gain', 0.55))
                error = self.direction * hold + white_gain * self._white_lateral(vision)
                done_angle = progress >= (self.target - math.radians(8.0))
                white_straight = white_ok and abs(bend) <= straight_px
                if white_straight:
                    self.straight_votes += 1
                else:
                    self.straight_votes = 0
                if done_angle and (white_straight or progress >= self.target):
                    self.reset()
                    return TurnOut(
                        line_error, LINE, 0, progress_deg, target_deg, False,
                        f'turn done yaw={progress_deg:.0f}/{target_deg:.0f}; back to white line',
                    )
                side = 'left' if self.direction > 0 else 'right'
                return TurnOut(
                    error, TURN, self.direction, progress_deg, target_deg, True,
                    f'turn TURN {side} white-only yaw={progress_deg:.0f}/{target_deg:.0f} '
                    f'R={TURN_RADIUS_M:.2f} bend={bend:+.1f}px',
                )

        # ZIGZAG, or a turn that just became a zigzag.
        error = self._white_error(vision, bend)
        if white_ok and abs(bend) <= straight_px:
            self.straight_votes += 1
        else:
            self.straight_votes = 0
        if self.straight_votes >= int(self.p.get('turn_exit_frames', 4)):
            self.reset()
            return TurnOut(
                line_error, LINE, 0, 0.0, 0.0, False,
                'zigzag done; back to white line',
            )
        self.last_bend = bend
        return TurnOut(
            error, ZIGZAG, self.direction, 0.0, 0.0, True,
            f'turn ZIGZAG white-only bend={bend:+.1f}px; not a fixed arc',
        )
