"""Exclusive station handlers. Only one may own cmd_vel while active."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum, auto
from typing import Optional, Tuple

from lane_follower.geom import (
    BRAKE_ENTRY_X,
    BRAKE_EXIT_X,
    BRAKE_STOP_X,
    Cmd,
    Pose,
    clamp,
    relative_pose,
    wrap_pi,
)
from lane_follower.lidar import LidarOut
from lane_follower.vision import VisionOut


class Status(Enum):
    RUNNING = auto()
    DONE = auto()


class Ctx:
    __slots__ = (
        'now', 'pose', 'vision', 'lidar', 'roll', 'lane_cmd',
    )

    def __init__(
        self,
        now: float,
        pose: Optional[Pose],
        vision: VisionOut,
        lidar: LidarOut,
        roll: float,
        lane_cmd: Cmd,
    ) -> None:
        self.now = now
        self.pose = pose
        self.vision = vision
        self.lidar = lidar
        self.roll = roll
        self.lane_cmd = lane_cmd


class Station(ABC):
    name: str = 'station'

    def __init__(self) -> None:
        self._t0: Optional[float] = None
        self._pose0: Optional[Pose] = None

    def start(self, ctx: Ctx) -> None:
        self._t0 = ctx.now
        self._pose0 = ctx.pose
        self.on_start(ctx)

    def on_start(self, ctx: Ctx) -> None:
        return

    def age(self, ctx: Ctx) -> float:
        return 0.0 if self._t0 is None else ctx.now - self._t0

    @abstractmethod
    def tick(self, ctx: Ctx) -> Tuple[Cmd, Status]:
        ...


class TrafficLight(Station):
    """Stand still until green after red/yellow. Auto-start timeout for sim."""

    name = 'traffic_light'

    def __init__(self, votes: int = 3, auto_s: float = 8.0) -> None:
        super().__init__()
        self._need = votes
        self._auto = auto_s
        self._votes = 0
        self._saw_ry = False

    def on_start(self, ctx: Ctx) -> None:
        self._votes = 0
        self._saw_ry = False

    def tick(self, ctx: Ctx) -> Tuple[Cmd, Status]:
        light = ctx.vision.traffic_light
        if light in ('red', 'yellow'):
            self._saw_ry = True
            self._votes = 0
        elif light == 'green' and self._saw_ry:
            self._votes += 1
        else:
            self._votes = max(0, self._votes - 1)
        if self._votes >= self._need or (self._auto > 0 and self.age(ctx) >= self._auto):
            return (0.0, 0.0), Status.DONE
        return (0.0, 0.0), Status.RUNNING


class AccelBrake(Station):
    """Accelerate then full stop with body on yellow brake zone ≥1 s."""

    name = 'accel_brake'

    def __init__(
        self,
        accel_v: float = 0.30,
        creep_v: float = 0.08,
        stop_x: float = BRAKE_STOP_X,
        hold_s: float = 1.05,
    ) -> None:
        super().__init__()
        self._va = accel_v
        self._vc = creep_v
        self._stop_x = stop_x
        self._hold = hold_s
        self._phase = 'drive'
        self._hold_t0: Optional[float] = None

    def on_start(self, ctx: Ctx) -> None:
        self._phase = 'drive'
        self._hold_t0 = None

    def tick(self, ctx: Ctx) -> Tuple[Cmd, Status]:
        if self._phase == 'hold':
            if self._hold_t0 is None:
                self._hold_t0 = ctx.now
            if ctx.now - self._hold_t0 >= self._hold:
                return (0.0, 0.0), Status.DONE
            return (0.0, 0.0), Status.RUNNING

        x = 0.0 if ctx.pose is None else ctx.pose[0]
        # Hard stop if we reached / passed target (full body on paint).
        if x >= self._stop_x or x >= BRAKE_EXIT_X - 0.03:
            self._phase = 'hold'
            self._hold_t0 = ctx.now
            return (0.0, 0.0), Status.RUNNING

        v = self._vc if (x >= BRAKE_ENTRY_X - 0.08) else self._va
        # Straight only — paint must not pull steering.
        return (v, 0.0), Status.RUNNING


class BumpsZigzag(Station):
    """Cross both speed bumps centred, then lane-follow the zigzag narrowing."""

    name = 'bumps_zigzag'

    def __init__(
        self,
        bump_v: float = 0.08,
        zig_v: float = 0.11,
        end_y: float = 2.35,
        tip_roll: float = 0.60,
    ) -> None:
        super().__init__()
        self._vb = bump_v
        self._vz = zig_v
        self._end_y = end_y
        self._tip = tip_roll
        self._phase = 'to_east'  # to_east | turn | bumps | zigzag
        self._bumps_done = 0
        self._passed_y = set()

    def on_start(self, ctx: Ctx) -> None:
        self._phase = 'to_east'
        self._bumps_done = 0
        self._passed_y = set()

    def tick(self, ctx: Ctx) -> Tuple[Cmd, Status]:
        if ctx.pose is None:
            return (0.06, 0.0), Status.RUNNING
        if abs(ctx.roll) > self._tip:
            return (0.0, 0.0), Status.RUNNING

        x, y, yaw = ctx.pose
        from lane_follower.geom import EAST_X, BUMP1_Y, BUMP2_Y

        if self._phase == 'to_east':
            if x >= EAST_X - 0.04:
                self._phase = 'turn'
                return (0.0, 0.0), Status.RUNNING
            # Slight lane assist while finishing SE approach
            v, w = ctx.lane_cmd
            return (min(v, 0.14), w * 0.5), Status.RUNNING

        if self._phase == 'turn':
            err = wrap_pi(1.5708 - yaw)
            if abs(err) < 0.07:
                self._phase = 'bumps'
                return (0.0, 0.0), Status.RUNNING
            return (0.04, 0.75 if err > 0 else -0.75), Status.RUNNING

        if self._phase == 'bumps':
            for by, key in ((BUMP1_Y, 1), (BUMP2_Y, 2)):
                if key not in self._passed_y and y >= by:
                    self._passed_y.add(key)
                    self._bumps_done = len(self._passed_y)
            # Lateral hold on east lane center
            ex = EAST_X - x
            w = clamp(-1.6 * ex, -0.45, 0.45)
            # After both bumps + margin → zigzag via lane follow
            if self._bumps_done >= 2 and y >= BUMP2_Y + 0.25:
                self._phase = 'zigzag'
            return (self._vb, w), Status.RUNNING

        # zigzag: trust center-lane PD at reduced speed through NE→north chicane
        v, w = ctx.lane_cmd
        # Done once heading mostly west on north straight and past east corridor
        if yaw < -0.2 or yaw > 2.4:  # ~π or wrapped
            if x < 1.5 and y > 1.3:
                return (0.0, 0.0), Status.DONE
        if self.age(ctx) > 55.0 and x < 1.2:
            return (0.0, 0.0), Status.DONE
        return (min(max(v, 0.0), self._vz), clamp(w, -1.0, 1.0)), Status.RUNNING


class Construction(Station):
    """Pass three alternating blocks using lidar only (LRL or RLR)."""

    name = 'construction'

    def __init__(self, cruise: float = 0.12, pass_v: float = 0.10) -> None:
        super().__init__()
        self._vc = cruise
        self._vp = pass_v
        self._passed = 0
        self._phase = 'cruise'  # cruise | flare | pass | recover
        self._side: Optional[str] = None
        self._phase_t0: Optional[float] = None
        self._pose_phase: Optional[Pose] = None

    def on_start(self, ctx: Ctx) -> None:
        self._passed = 0
        self._phase = 'cruise'
        self._side = None

    def _begin(self, ctx: Ctx, phase: str, side: Optional[str] = None) -> None:
        self._phase = phase
        self._side = side
        self._phase_t0 = ctx.now
        self._pose_phase = ctx.pose

    def tick(self, ctx: Ctx) -> Tuple[Cmd, Status]:
        # Finished north straight toward parking when x is west enough
        if ctx.pose is not None and ctx.pose[0] < -0.15 and self._passed >= 3:
            return (0.0, 0.0), Status.DONE
        if ctx.pose is not None and ctx.pose[0] < -0.35 and self._passed >= 2:
            # safety: if one miss still exit station toward parking
            return (0.0, 0.0), Status.DONE

        lid = ctx.lidar
        v_lane, w_lane = ctx.lane_cmd

        if self._phase == 'cruise':
            if lid.front_min < 0.75 and lid.free_side is not None:
                self._begin(ctx, 'flare', lid.free_side)
                return (0.06, 0.0), Status.RUNNING
            return (min(v_lane, self._vc), w_lane), Status.RUNNING

        sign = 1.0 if self._side == 'left' else -1.0
        assert self._pose_phase is not None

        if self._phase == 'flare':
            fwd, left, dyaw = relative_pose(self._pose_phase, ctx.pose) if ctx.pose else (0, 0, 0)
            if abs(dyaw) >= 0.45 or (ctx.now - (self._phase_t0 or ctx.now)) > 3.0:
                self._begin(ctx, 'pass', self._side)
                return (self._vp, 0.0), Status.RUNNING
            return (0.08, sign * 0.85), Status.RUNNING

        if self._phase == 'pass':
            fwd, left, dyaw = relative_pose(self._pose_phase, ctx.pose) if ctx.pose else (0, 0, 0)
            clear = lid.front_min > 1.0
            if fwd >= 0.55 or (clear and fwd >= 0.35) or (ctx.now - (self._phase_t0 or ctx.now)) > 5.0:
                self._begin(ctx, 'recover', self._side)
                return (0.08, 0.0), Status.RUNNING
            return (self._vp, 0.0), Status.RUNNING

        # recover
        fwd, left, dyaw = relative_pose(self._pose_phase, ctx.pose) if ctx.pose else (0, 0, 0)
        if abs(dyaw) >= 0.45 or (ctx.now - (self._phase_t0 or ctx.now)) > 3.0:
            self._passed += 1
            self._begin(ctx, 'cruise', None)
            return (min(v_lane, self._vc), w_lane), Status.RUNNING
        return (0.08, -sign * 0.85), Status.RUNNING


class Parking(Station):
    """Detect free bay via lidar marker, park forward ≥2 s, reverse out."""

    name = 'parking'

    def __init__(self, hold_s: float = 2.05) -> None:
        super().__init__()
        self._hold = hold_s
        self._phase = 'seek'  # seek | enter | hold | exit | done_wait
        self._free: Optional[str] = None
        self._hold_t0: Optional[float] = None
        self._pose_phase: Optional[Pose] = None
        self._phase_t0: Optional[float] = None

    def on_start(self, ctx: Ctx) -> None:
        self._phase = 'seek'
        self._free = None
        self._hold_t0 = None

    def tick(self, ctx: Ctx) -> Tuple[Cmd, Status]:
        v_lane, w_lane = ctx.lane_cmd

        if self._phase == 'seek':
            # Occupied marker side → free is the other bay
            if ctx.lidar.marker_side is not None:
                self._free = 'right' if ctx.lidar.marker_side == 'left' else 'left'
            # Approach bay mouth: when marker seen or x/y in parking region
            if ctx.pose is not None and ctx.pose[0] < 0.2 and ctx.pose[1] < 1.35:
                if self._free is None:
                    # default: prefer right bay if unknown
                    self._free = 'right'
                self._phase = 'enter'
                self._pose_phase = ctx.pose
                self._phase_t0 = ctx.now
                return (0.06, 0.0), Status.RUNNING
            return (min(v_lane, 0.11), w_lane), Status.RUNNING

        sign = 1.0 if self._free == 'left' else -1.0

        if self._phase == 'enter':
            assert self._pose_phase is not None
            fwd, left, dyaw = relative_pose(self._pose_phase, ctx.pose) if ctx.pose else (0, 0, 0)
            age = ctx.now - (self._phase_t0 or ctx.now)
            # Turn into bay then drive in
            if age < 1.2:
                return (0.08, sign * 0.9), Status.RUNNING
            if fwd < 0.85 and age < 8.0:
                return (0.10, clamp(sign * 0.15, -0.3, 0.3)), Status.RUNNING
            self._phase = 'hold'
            self._hold_t0 = ctx.now
            return (0.0, 0.0), Status.RUNNING

        if self._phase == 'hold':
            if self._hold_t0 is None:
                self._hold_t0 = ctx.now
            if ctx.now - self._hold_t0 >= self._hold:
                self._phase = 'exit'
                self._pose_phase = ctx.pose
                self._phase_t0 = ctx.now
            return (0.0, 0.0), Status.RUNNING

        if self._phase == 'exit':
            age = ctx.now - (self._phase_t0 or ctx.now)
            # Reverse out
            if age < 3.5:
                return (-0.10, -sign * 0.35), Status.RUNNING
            # Straighten on lane
            if age < 5.5:
                return (0.08, -sign * 0.5), Status.RUNNING
            return (0.0, 0.0), Status.DONE

        return (0.0, 0.0), Status.DONE


class Barrier(Station):
    """Stop before white stop-line while boom closed; go when open."""

    name = 'barrier'

    def __init__(self, approach_v: float = 0.09) -> None:
        super().__init__()
        self._va = approach_v
        self._phase = 'approach'  # approach | wait | go
        self._open_votes = 0
        self._wait_t0: Optional[float] = None

    def on_start(self, ctx: Ctx) -> None:
        self._phase = 'approach'
        self._open_votes = 0
        self._wait_t0 = None

    def tick(self, ctx: Ctx) -> Tuple[Cmd, Status]:
        v_lane, w_lane = ctx.lane_cmd
        closed = ctx.vision.gate_closed
        stop = ctx.vision.stop_line

        if self._phase == 'approach':
            if stop or (closed and ctx.lidar.front_min < 0.55):
                self._phase = 'wait'
                self._wait_t0 = ctx.now
                return (0.0, 0.0), Status.RUNNING
            # Creep if boom visible ahead
            v = self._va if closed else min(v_lane, 0.12)
            return (v, w_lane), Status.RUNNING

        if self._phase == 'wait':
            if not closed:
                self._open_votes += 1
            else:
                self._open_votes = 0
            if self._open_votes >= 4:
                self._phase = 'go'
                self._pose0 = ctx.pose
                self._t0 = ctx.now
                return (0.0, 0.0), Status.RUNNING
            return (0.0, 0.0), Status.RUNNING

        # go under open boom, then done once past
        if ctx.pose is not None and self._pose0 is not None:
            fwd, _, _ = relative_pose(self._pose0, ctx.pose)
            if fwd > 0.70:
                return (0.0, 0.0), Status.DONE
        if self.age(ctx) > 8.0:
            return (0.0, 0.0), Status.DONE
        return (min(v_lane, 0.12), w_lane), Status.RUNNING


class Finish(Station):
    """Last hairpin + cross finish gate + stop in lane."""

    name = 'finish'

    def __init__(self) -> None:
        super().__init__()
        self._phase = 'drive'
        self._crossed = False
        self._stop_t0: Optional[float] = None
        self._best_x: Optional[float] = None

    def on_start(self, ctx: Ctx) -> None:
        self._phase = 'drive'
        self._crossed = False
        self._stop_t0 = None
        self._best_x = None if ctx.pose is None else ctx.pose[0]

    def tick(self, ctx: Ctx) -> Tuple[Cmd, Status]:
        v_lane, w_lane = ctx.lane_cmd
        if ctx.pose is not None:
            x, y, yaw = ctx.pose
            # Finish corridor is southbound near start; axle crosses finish ~ odom near 0
            if y < -1.2 and abs(x) < 0.8:
                self._crossed = True
            if self._crossed and y < -1.45:
                if self._phase != 'stop':
                    self._phase = 'stop'
                    self._stop_t0 = ctx.now
        if self._phase == 'stop':
            if self._stop_t0 and ctx.now - self._stop_t0 >= 1.0:
                return (0.0, 0.0), Status.DONE
            return (0.0, 0.0), Status.RUNNING
        # Timeout: long follow then stop
        if self.age(ctx) > 70.0:
            self._phase = 'stop'
            self._stop_t0 = ctx.now
            return (0.0, 0.0), Status.RUNNING
        return (min(v_lane, 0.13), w_lane), Status.RUNNING
