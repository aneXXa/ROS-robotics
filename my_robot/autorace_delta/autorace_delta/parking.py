"""Parking maneuver that outputs angular error and a status for the speed block.

Delta does not command speed. The later speed block should:
- stop while status is LOOK, ALIGNED, or HOLD
- drive forward while status is SEEK, APPROACH, TURN_IN, ENTER, or REJOIN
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
        self.marker_votes: list[float] = []
        self.hold_count = 0
        self.look_frames = 0
        self.seen_mouth = False
        self.exit_clear = 0
        self.rejoin_ok = 0

    def step(self, vision: VisionDebug, lidar: Optional[LidarSituation]) -> ParkOut:
        split = float(self.p.get('park_look_split_px', 320.0))
        look_gain = float(self.p.get('park_look_yaw_gain', 0.85))
        need = int(self.p.get('park_hold_frames', 6))

        if self.status == BAY_CHOSEN:
            # After the look, face the road again before approaching the free bay.
            self.status = APPROACH
            return ParkOut(-look_gain, APPROACH, self.free_bay, 'return toward the road heading')

        if self.status == SEEK:
            bay_visible = vision.bay_blue_left > 0.04 or vision.marker_cx is not None
            side_close = lidar is not None and lidar.left_min < float(self.p.get('park_side_m', 1.15))
            if bay_visible or side_close:
                self.status = LOOK
                self.marker_votes = []
                return ParkOut(look_gain, LOOK, self.free_bay, 'bays seen; turn left to look')
            return ParkOut(vision.raw_error, SEEK, self.free_bay, 'seek free bay along the lane')

        if self.status == LOOK:
            # Positive error turns left, toward the bays on a westbound north road.
            if vision.marker_cx is not None:
                self.marker_votes.append(float(vision.marker_cx))
            if len(self.marker_votes) >= need:
                votes = sorted(self.marker_votes)
                marker_cx = votes[len(votes) // 2]
                occupied = 'left' if marker_cx >= split else 'right'
                self.free_bay = 'right' if occupied == 'left' else 'left'
                self.status = BAY_CHOSEN
                return ParkOut(
                    -look_gain,
                    BAY_CHOSEN,
                    self.free_bay,
                    f'free_bay={self.free_bay} marker_cx={marker_cx:.0f} occupied={occupied}',
                )
            # Keep turning toward the bays until the marker is read.
            err = look_gain if vision.marker_cx is None else 0.15
            return ParkOut(err, LOOK, self.free_bay, 'looking into the bays')

        if self.status == APPROACH:
            # Measured on the Gazebo north road, westbound, beside each bay.
            target_fwd = 0.64 if self.free_bay == 'right' else 0.14
            aligned = False
            if lidar is not None and lidar.marker_fwd is not None and lidar.marker_left is not None:
                left_ok = (
                    float(self.p.get('park_marker_left_min', 0.55))
                    < lidar.marker_left
                    < float(self.p.get('park_marker_left_max', 1.10))
                )
                if left_ok and abs(lidar.marker_fwd - target_fwd) < 0.12:
                    aligned = True
            if aligned:
                self.status = ALIGNED
                return ParkOut(0.0, ALIGNED, self.free_bay, 'beside the free bay')
            # Face back along the lane while closing on the free bay.
            err = vision.raw_error
            if vision.raw_error == 0.0 and not vision.used_white:
                err = -0.35
            return ParkOut(err, APPROACH, self.free_bay, 'approach the free bay on the road')

        if self.status == ALIGNED:
            self.status = TURN_IN
            return ParkOut(-0.80, TURN_IN, self.free_bay, 'turn into the free bay')

        if self.status == TURN_IN:
            # Bay is south of the westbound road, so a right turn enters it.
            # A close front return on the road is usually a block, not the bay.
            # Enter only after the bay paint is in front of the camera.
            if vision.bay_blue_left > 0.08:
                self.status = ENTER
                return ParkOut(0.0, ENTER, self.free_bay, 'bay opening ahead')
            return ParkOut(-0.80, TURN_IN, self.free_bay, 'turning into the bay')

        if self.status == ENTER:
            stop_front = lidar is not None and lidar.front_min < float(self.p.get('park_front_stop_m', 0.28))
            deep = vision.bay_blue_left > 0.12 and not vision.used_white
            if stop_front or deep:
                self.status = HOLD
                self.hold_count = 0
                return ParkOut(0.0, HOLD, self.free_bay, 'in the bay; speed block should stop')
            err = 0.0
            if vision.used_white or vision.used_yellow:
                err = 0.4 * vision.raw_error
            return ParkOut(err, ENTER, self.free_bay, 'enter the bay')

        if self.status == HOLD:
            self.hold_count += 1
            # The speed block stops the car on HOLD. Delta only waits long enough
            # for that stop, then asks to leave. It does not command speed.
            need_hold = int(self.p.get('park_exit_after_frames', 36))
            if self.hold_count >= need_hold:
                self.status = EXIT
                self.seen_mouth = False
                self.exit_clear = 0
                return ParkOut(0.0, EXIT, self.free_bay, 'leave the bay; speed block should reverse')
            return ParkOut(0.0, HOLD, self.free_bay, 'hold in the bay')

        if self.status == EXIT:
            mouth = vision.horiz_mask.mean() > 8.0 or vision.used_white
            if mouth:
                self.seen_mouth = True
            rear_close = lidar is not None and lidar.rear_min < float(self.p.get('park_rear_stop_m', 0.18))
            on_road = vision.used_white and vision.used_yellow and self.seen_mouth
            if on_road or rear_close:
                self.exit_clear += 1
            else:
                self.exit_clear = 0
            if self.exit_clear >= 3:
                self.status = REJOIN
                return ParkOut(0.55, REJOIN, self.free_bay, 'back on the road; turn to the lane heading')
            return ParkOut(0.0, EXIT, self.free_bay, 'reverse out of the bay')

        if self.status == REJOIN:
            if vision.going_straight and vision.used_white:
                self.rejoin_ok += 1
            else:
                self.rejoin_ok = 0
            if self.rejoin_ok >= 4:
                self.status = DONE
                return ParkOut(vision.raw_error, DONE, self.free_bay, 'parking done')
            err = vision.raw_error if vision.used_white else 0.45
            return ParkOut(err, REJOIN, self.free_bay, 'rejoin the lane')

        return ParkOut(vision.raw_error, DONE, self.free_bay, 'parking already done')
