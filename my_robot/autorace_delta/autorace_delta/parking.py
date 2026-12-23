"""Parking maneuver that outputs angular error and a status for the speed block.

Delta does not command speed. The later speed block should:
- stop while status is LOOK, BAY_CHOSEN, ALIGNED, TURN_IN, HOLD, or REJOIN
- drive forward while status is SEEK, APPROACH, or ENTER
- reverse while status is EXIT
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from autorace_delta.lidar import LidarSituation
from autorace_delta.vision import VisionDebug

# Status values published on /delta/parking_status.
NOT_PARKING = 0
SEEK = 1
LOOK = 2
BAY_CHOSEN = 3
APPROACH = 4
ALIGNED = 5
TURN_IN = 6
ENTER = 7
HOLD = 8
EXIT = 9
REJOIN = 10
DONE = 11

STATUS_NAME = {
    NOT_PARKING: 'NOT_PARKING',
    SEEK: 'SEEK',
    LOOK: 'LOOK',
    BAY_CHOSEN: 'BAY_CHOSEN',
    APPROACH: 'APPROACH',
    ALIGNED: 'ALIGNED',
    TURN_IN: 'TURN_IN',
    ENTER: 'ENTER',
    HOLD: 'HOLD',
    EXIT: 'EXIT',
    REJOIN: 'REJOIN',
    DONE: 'DONE',
}


@dataclass
class ParkOut:
    error: float
    status: int
    free_bay: Optional[str]
    reason: str


class ParkingManeuver:
    def __init__(self, p: dict) -> None:
        self.p = p
        self.reset()

    def reset(self) -> None:
        self.status = SEEK
        self.free_bay: Optional[str] = None
        self.marker_votes: list[str] = []
        self.align_hits = 0
        self.hold_count = 0
        self.seen_mouth = False
        self.exit_clear = 0
        self.rejoin_ok = 0

    def _occupied_side(self, vision: VisionDebug) -> Optional[str]:
        # Facing the bays, the marker sits to the right of the blue paint when
        # the left bay is occupied, and to the left of it when the right bay is.
        if vision.marker_cx is None or vision.bay_blue_cx is None:
            return None
        if vision.used_white and vision.used_yellow:
            return None
        if vision.marker_cx > vision.bay_blue_cx:
            return 'left'
        return 'right'

    def step(self, vision: VisionDebug, lidar: Optional[LidarSituation]) -> ParkOut:
        look_gain = float(self.p.get('park_look_yaw_gain', 0.85))
        need = int(self.p.get('park_hold_frames', 6))
        enter_gain = float(self.p.get('park_enter_gain', 0.70))

        if self.status == SEEK:
            bay_visible = vision.bay_blue_left > 0.04 or vision.marker_cx is not None
            side_close = lidar is not None and lidar.left_min < float(self.p.get('park_side_m', 1.15))
            if bay_visible or side_close:
                self.status = LOOK
                self.marker_votes = []
                return ParkOut(look_gain, LOOK, self.free_bay, 'bays seen; turn left to look')
            return ParkOut(vision.raw_error, SEEK, self.free_bay, 'seek free bay along the lane')

        if self.status == LOOK:
            occupied = self._occupied_side(vision)
            if occupied is not None:
                self.marker_votes.append(occupied)
            if len(self.marker_votes) >= need:
                left_votes = sum(1 for side in self.marker_votes if side == 'left')
                occupied = 'left' if left_votes >= (len(self.marker_votes) - left_votes) else 'right'
                self.free_bay = 'right' if occupied == 'left' else 'left'
                self.status = BAY_CHOSEN
                marker_txt = 'none' if vision.marker_cx is None else f'{vision.marker_cx:.0f}'
                blue_txt = 'none' if vision.bay_blue_cx is None else f'{vision.bay_blue_cx:.0f}'
                return ParkOut(
                    -look_gain,
                    BAY_CHOSEN,
                    self.free_bay,
                    f'free_bay={self.free_bay} occupied={occupied} '
                    f'marker_cx={marker_txt} blue_cx={blue_txt}',
                )
            seen = 'none' if vision.marker_cx is None else f'{vision.marker_cx:.0f}'
            blue = 'none' if vision.bay_blue_cx is None else f'{vision.bay_blue_cx:.0f}'
            return ParkOut(
                look_gain,
                LOOK,
                self.free_bay,
                f'looking into the bays marker_cx={seen} blue_cx={blue}',
            )

        if self.status == BAY_CHOSEN:
            if vision.used_white and vision.used_yellow and abs(vision.raw_error) < 0.20:
                self.status = APPROACH
                self.align_hits = 0
                return ParkOut(
                    0.0,
                    APPROACH,
                    self.free_bay,
                    f'road heading restored free_bay={self.free_bay}',
                )
            if vision.used_white and vision.used_yellow:
                return ParkOut(vision.raw_error, BAY_CHOSEN, self.free_bay, 'settle on the road heading')
            return ParkOut(-look_gain, BAY_CHOSEN, self.free_bay, 'return toward the road heading')

        if self.status == APPROACH:
            target_fwd = 0.64 if self.free_bay == 'right' else 0.14
            marker_txt = 'marker=none'
            hit = False
            if lidar is not None and lidar.marker_fwd is not None and lidar.marker_left is not None:
                marker_txt = f'marker_fwd={lidar.marker_fwd:.2f} marker_left={lidar.marker_left:.2f}'
                left_ok = (
                    float(self.p.get('park_marker_left_min', 0.55))
                    < lidar.marker_left
                    < float(self.p.get('park_marker_left_max', 1.10))
                )
                hit = left_ok and abs(lidar.marker_fwd - target_fwd) < 0.10
            if hit:
                self.align_hits += 1
            else:
                self.align_hits = 0
            if self.align_hits >= 3:
                self.status = ALIGNED
                return ParkOut(0.0, ALIGNED, self.free_bay, f'beside the free bay {marker_txt}')
            err = 0.0
            if vision.used_white and vision.used_yellow and abs(vision.raw_error) < 0.20:
                err = vision.raw_error
            return ParkOut(
                err,
                APPROACH,
                self.free_bay,
                f'approach free_bay={self.free_bay} {marker_txt}',
            )

        if self.status == ALIGNED:
            self.status = TURN_IN
            return ParkOut(enter_gain, TURN_IN, self.free_bay, 'turn into the free bay')

        if self.status == TURN_IN:
            # From the road the bay paint is ahead, not yet under the camera.
            # Measured center-blue is about 0.12 when facing the free bay and
            # near 0 while still facing along the lane.
            if vision.bay_blue_center > 0.06:
                self.status = ENTER
                return ParkOut(0.0, ENTER, self.free_bay, 'bay opening ahead')
            return ParkOut(enter_gain, TURN_IN, self.free_bay, 'turning into the bay')

        if self.status == ENTER:
            blocked = vision.marker_cx is not None and lidar is not None and lidar.front_min < 0.40
            inside = (
                vision.bay_blue_bottom > 0.70
                and vision.used_yellow
                and vision.marker_cx is None
                and not blocked
            )
            if inside:
                self.status = HOLD
                self.hold_count = 0
                return ParkOut(0.0, HOLD, self.free_bay, 'in the bay; speed block should stop')
            err = 0.0
            if vision.bay_blue_cx is not None:
                err = max(-0.35, min(0.35, (320.0 - vision.bay_blue_cx) / 180.0))
            return ParkOut(err, ENTER, self.free_bay, 'enter the bay')

        if self.status == HOLD:
            self.hold_count += 1
            need_hold = int(self.p.get('park_exit_after_frames', 36))
            if self.hold_count >= need_hold:
                self.status = EXIT
                self.seen_mouth = False
                self.exit_clear = 0
                return ParkOut(0.0, EXIT, self.free_bay, 'leave the bay; speed block should reverse')
            return ParkOut(0.0, HOLD, self.free_bay, 'hold in the bay')

        if self.status == EXIT:
            if vision.bay_blue_bottom > 0.40:
                self.seen_mouth = True
            # Facing the bay, center blue is about 0.34 at y=1.44 and about
            # 0.15 at y=1.60. The westbound edges are not both usable until
            # the car is back near y=1.60. Rear clearance there is about 0.18.
            on_lane = self.seen_mouth and vision.bay_blue_bottom < 0.20 and vision.bay_blue_center < 0.16
            rear_close = lidar is not None and lidar.rear_min < 0.16
            if on_lane or (self.seen_mouth and rear_close):
                self.exit_clear += 1
            else:
                self.exit_clear = 0
            if self.exit_clear >= 3:
                self.status = REJOIN
                self.rejoin_ok = 0
                return ParkOut(-0.55, REJOIN, self.free_bay, 'back on the road; turn to the lane heading')
            return ParkOut(0.0, EXIT, self.free_bay, 'reverse out of the bay')

        if self.status == REJOIN:
            # Facing the bay, a white slope can match the westbound reference
            # while the bay paint still fills the frame. That view is not the lane.
            # At the reverse stop, facing west, both edges are visible and the
            # bay paint has left the center of the frame.
            slope_tol = 1.80
            lane_ready = (
                vision.used_white
                and vision.used_yellow
                and vision.white_fit.ok
                and abs(vision.white_fit.slope - vision.ref_white.slope) <= slope_tol
                and vision.bay_blue_bottom < 0.20
                and vision.bay_blue_center < 0.08
            )
            if lane_ready:
                self.rejoin_ok += 1
            else:
                self.rejoin_ok = 0
            if self.rejoin_ok >= 4:
                self.status = DONE
                return ParkOut(vision.raw_error, DONE, self.free_bay, 'parking done')
            # After reverse the car still faces the bay. A fitted pair of edges
            # can report a near-zero error while the heading is still off the lane.
            # Keep turning right until the white slope matches the westbound reference.
            return ParkOut(-0.55, REJOIN, self.free_bay, 'rejoin the lane')

        return ParkOut(vision.raw_error, DONE, self.free_bay, 'parking already done')
