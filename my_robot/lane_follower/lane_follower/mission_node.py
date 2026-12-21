#!/usr/bin/env python3
"""AutoRace 2026 mission: known centerline travel plus the seven track trials."""

from __future__ import annotations

import math
from typing import Optional

import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu, LaserScan

from lane_follower.centerline import WAYPOINTS
from lane_follower.geom import Pose, clamp, wrap_pi, yaw_from_quat
from lane_follower.lidar import LidarOut, analyze_scan
from lane_follower.path_follow import PathFollower
from lane_follower.vision import Vision, VisionOut

# Odometry frame: spawn (-1.42, -1.74) maps to (0, 0), yaw 0, +x east.
BRAKE_STOP_X = 2.794
BRAKE_ZONE = (2.54, 2.90)
BUMP_YS = (1.27, 1.95)
EAST_X = 3.52
# Construction blocks sit on the north straight, travel west.
CONSTRUCT_X = (1.23, 0.74, 0.25)  # world x -0.19, -0.68, -1.17
PARK_ROAD_Y = 3.46
PARK_BAY_Y = 2.61
PARK_BAY_X = {'left': 0.20, 'right': 0.74}  # left/right looking from the road toward the bays
# Stop line is 38 cm before the boom at world x=-1.02, so world x=-0.64, odom x=0.78.
# Drive axle is base_link; the front bumper ends 0.066 m ahead of it.
# Stop with the front edge just short of the line, and within 40 cm of it.
BARRIER_STOP_AXLE_X = 0.90
FINISH_STOP_X = 0.26


class MissionNode(Node):
    def __init__(self) -> None:
        super().__init__('lane_follower')
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('publish_rate_hz', 20.0)
        self.declare_parameter('cruise_speed', 0.16)
        self.declare_parameter('green_votes', 3)

        self._bridge = CvBridge()
        self._vision = Vision(_vision_defaults())
        self._path = PathFollower(WAYPOINTS, lookahead=0.22)
        self._pose: Optional[Pose] = None
        self._raw_odom: Optional[Pose] = None
        self._imu_yaw: Optional[float] = None
        self._scan: Optional[LaserScan] = None
        self._lidar = LidarOut(99.0, 99.0, 99.0, None, None, None, 99.0)
        self._image: Optional[object] = None
        self._vout = VisionOut(0.0, False, 0.0, 0.0, False, None, False, None)

        self._phase = 'wait_light'
        self._light_votes = 0
        self._saw_stop_light = False
        self._brake_hold_t: Optional[float] = None
        self._brake_done = False
        self._bumps = set()
        self._construct_passed = 0
        self._construct_side: Optional[str] = None
        self._construct_free: Optional[str] = None
        self._park_phase = 'seek'
        self._park_free: Optional[str] = None
        self._park_seen = 0
        self._park_mark: Optional[tuple[float, float]] = None
        self._park_recenter_t: Optional[float] = None
        self._park_hold_t: Optional[float] = None
        self._park_done = False
        self._barrier_phase = 'approach'
        self._barrier_open_votes = 0
        self._barrier_done = False
        self._finish_crossed = False
        self._finish_hold_t: Optional[float] = None
        self._lap_progress = 0

        cmd_t = str(self.get_parameter('cmd_vel_topic').value)
        img_t = str(self.get_parameter('image_topic').value)
        self._pub = self.create_publisher(TwistStamped, cmd_t, 10)
        self.create_subscription(Image, img_t, self._on_image, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self._on_odom, 10)
        self.create_subscription(Imu, '/imu', self._on_imu, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self._on_scan, qos_profile_sensor_data)
        rate = float(self.get_parameter('publish_rate_hz').value)
        self.create_timer(1.0 / max(rate, 1.0), self._on_timer)
        self.get_logger().info(
            'mission: wait for green, then centerline travel with brake, bumps, '
            'construction, parking, barrier, and finish'
        )

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_imu(self, msg: Imu) -> None:
        q = msg.orientation
        # Planar yaw from the IMU quaternion. Spawn heading is yaw 0.
        siny = 2.0 * (float(q.w) * float(q.z) + float(q.x) * float(q.y))
        cosy = 1.0 - 2.0 * (float(q.y) * float(q.y) + float(q.z) * float(q.z))
        self._imu_yaw = math.atan2(siny, cosy)
        if self._pose is not None:
            self._pose = (self._pose[0], self._pose[1], self._imu_yaw)

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        raw = (float(p.x), float(p.y), yaw_from_quat(float(q.z), float(q.w)))
        # Wheel odometry yaw drifts on the bumps. Integrate wheel travel with IMU yaw.
        if self._raw_odom is None or self._pose is None or self._imu_yaw is None:
            self._raw_odom = raw
            yaw = raw[2] if self._imu_yaw is None else self._imu_yaw
            self._pose = (raw[0], raw[1], yaw)
            return
        dx = raw[0] - self._raw_odom[0]
        dy = raw[1] - self._raw_odom[1]
        prev_yaw = self._raw_odom[2]
        fwd = math.cos(prev_yaw) * dx + math.sin(prev_yaw) * dy
        left = -math.sin(prev_yaw) * dx + math.cos(prev_yaw) * dy
        yaw = self._imu_yaw
        x = self._pose[0] + math.cos(yaw) * fwd - math.sin(yaw) * left
        y = self._pose[1] + math.sin(yaw) * fwd + math.cos(yaw) * left
        self._pose = (x, y, yaw)
        self._raw_odom = raw

    def _on_scan(self, msg: LaserScan) -> None:
        self._scan = msg
        self._lidar = analyze_scan(msg.ranges, float(msg.angle_min), float(msg.angle_increment))

    def _on_image(self, msg: Image) -> None:
        try:
            bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning(f'cv_bridge: {exc}')
            return
        self._image = bgr
        self._vout = self._vision.process(bgr)
        light = _traffic_light(bgr)
        self._light = light

    def _pub_cmd(self, v: float, w: float) -> None:
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x = float(clamp(v, -0.22, 0.32))
        msg.twist.angular.z = float(clamp(w, -1.15, 1.15))
        self._pub.publish(msg)

    def _follow(self, speed: float) -> tuple[float, float]:
        assert self._pose is not None
        x, y, yaw = self._pose
        return self._path.command(x, y, yaw, speed)

    def _on_timer(self) -> None:
        if self._image is None or self._pose is None:
            return
        light = getattr(self, '_light', None)
        if self._phase == 'wait_light':
            if light in ('red', 'yellow'):
                self._saw_stop_light = True
                self._light_votes = 0
            elif light == 'green' and self._saw_stop_light:
                self._light_votes += 1
            else:
                self._light_votes = max(0, self._light_votes - 1)
            need = int(self.get_parameter('green_votes').value)
            if self._light_votes >= need:
                self._phase = 'run'
                self.get_logger().info('TRIAL traffic_light DONE')
            self._pub_cmd(0.0, 0.0)
            return

        if self._phase == 'done':
            self._pub_cmd(0.0, 0.0)
            return

        v, w = self._drive()
        self._pub_cmd(v, w)

    def _drive(self) -> tuple[float, float]:
        assert self._pose is not None
        x, y, yaw = self._pose
        self._path.update(x, y)
        self._lap_progress = max(self._lap_progress, self._path.progress())
        cruise = float(self.get_parameter('cruise_speed').value)

        if not self._brake_done:
            return self._brake(x)
        # Remember the free bay while passing the construction straight.
        if not self._park_done and y > 3.05 and x < 1.40 and self._construct_passed < 3:
            seen = self._choose_bay()
            if seen is not None:
                if seen == self._park_free:
                    self._park_seen += 1
                else:
                    self._park_free = seen
                    self._park_seen = 1
        if not self._park_done and (self._park_phase != 'seek' or self._near_parking(x, y)):
            return self._parking(x, y, yaw)
        if not self._barrier_done and self._near_barrier(x, y):
            return self._barrier(x, y, yaw)
        if (
            self._barrier_done
            and self._lap_progress > len(WAYPOINTS) - 40
            and y < 0.25
            and x > -0.20
        ):
            return self._finish(x, y)

        speed = cruise
        # Slow on the narrow bump straight, zigzag, and barrier lane.
        if x > 3.05 and y > 0.25:
            speed = min(speed, 0.10)
        if 0.15 < x < 2.20 and y > 1.05 and self._lap_progress < 220:
            speed = min(speed, 0.09)
        if y < -0.45 and self._lap_progress > 250:
            speed = min(speed, 0.09)
        # Slow into the corner that leaves the east straight.
        if x > 3.20 and y > 2.40:
            speed = min(speed, 0.08)

        # Record bump crossings while the axle is on the east straight.
        if abs(x - EAST_X) < 0.22:
            for i, by in enumerate(BUMP_YS, start=1):
                if y >= by and i not in self._bumps:
                    self._bumps.add(i)
                    self.get_logger().info(f'TRIAL bump_{i} crossed')
        if len(self._bumps) >= 2 and x < 1.70 and y > 3.20 and 'zigzag' not in self._bumps:
            self._bumps.add('zigzag')
            self.get_logger().info('TRIAL bumps_zigzag DONE')

        v, w = self._follow(speed)
        # After parking the car re-enters the construction straight. The last block
        # is still ahead, and a fresh side reading there has pointed the wrong way.
        if self._park_done and self._construct_free and x > CONSTRUCT_X[-1] - 0.28 and y > 3.05:
            # The first pass cleared block 3 near world y=1.78. A 0.12 m shift
            # after the short parking exit stayed too close and the body met the block.
            v, w = self._construction(
                x, y, yaw, v, w, force_side=self._construct_free, shift=0.24
            )
        elif self._in_construction(x, y):
            v, w = self._construction(x, y, yaw, v, w)
        return v, w

    def _brake(self, x: float) -> tuple[float, float]:
        if self._brake_hold_t is not None:
            if self._now() - self._brake_hold_t >= 1.80:
                self._brake_done = True
                self.get_logger().info(f'TRIAL accel_brake DONE axle_x={x:.3f}')
                return 0.0, 0.0
            return 0.0, 0.0
        if x >= BRAKE_STOP_X:
            self._brake_hold_t = self._now()
            self.get_logger().info(f'TRIAL accel_brake STOP axle_x={x:.3f} zone={BRAKE_ZONE}')
            return 0.0, 0.0
        speed = 0.09 if x >= BRAKE_ZONE[0] - 0.12 else 0.28
        return self._follow(speed)

    def _in_construction(self, x: float, y: float) -> bool:
        # Blocks stay on the road after the construction trial, including block 3
        # west of the parking bays. Keep the lidar offset while any block is ahead.
        return y > 3.15 and -0.20 < x < 1.55 and self._lap_progress > 140

    def _construction(
        self,
        x: float,
        y: float,
        yaw: float,
        v: float,
        w: float,
        force_side: Optional[str] = None,
        shift: float = 0.12,
    ) -> tuple[float, float]:
        lid = self._lidar
        if force_side is not None:
            self._construct_side = force_side
        elif lid.front_min < 0.85 and lid.free_side is not None:
            if self._construct_side != lid.free_side:
                self.get_logger().info(
                    f'TRIAL construction offset free={lid.free_side} '
                    f'front={lid.front_min:.2f} block={lid.block_side}'
                )
            self._construct_side = lid.free_side
            self._construct_free = lid.free_side
        # Count a block as passed once the axle is west of it and the front is clear.
        passed = sum(1 for bx in CONSTRUCT_X if x < bx - 0.18)
        if passed > self._construct_passed and (lid.front_min > 0.50 or passed >= 3):
            self._construct_passed = passed
            self.get_logger().info(f'TRIAL construction block {passed} passed')
            self._construct_side = None
            if passed >= 3:
                self.get_logger().info('TRIAL construction DONE')

        if self._construct_side is None:
            return min(v, 0.11), w

        # Facing west, free left is south (-y) and free right is north (+y).
        # Command the follower from a pose shifted opposite the desired offset.
        y_shift = -shift if self._construct_side == 'left' else shift
        v2, w2 = self._path.command(x, y - y_shift, yaw, 0.09)
        return min(v2, 0.09), clamp(w2, -0.8, 0.8)

    def _near_parking(self, x: float, y: float) -> bool:
        # Bays sit beside the construction straight, so parking starts only after all three blocks.
        return (
            (not self._park_done)
            and self._construct_passed >= 3
            and y > 2.90
            and self._lap_progress > 170
        )

    def _parking(self, x: float, y: float, yaw: float) -> tuple[float, float]:
        if self._park_phase == 'seek':
            free = self._choose_bay()
            if free is not None:
                if free == self._park_free:
                    self._park_seen += 1
                else:
                    self._park_free = free
                    self._park_seen = 1
            if self._park_free is not None and self._park_seen >= 2:
                self._park_phase = 'recenter'
                self._park_recenter_t = self._now()
                self.get_logger().info(f'TRIAL parking free_bay={self._park_free}')
                return 0.0, 0.0
            if x <= -0.15:
                return 0.0, 0.0
            return self._follow(0.08)

        assert self._park_free is not None

        if self._park_phase == 'recenter':
            # Return to the road center so a reverse does not scrape a construction block.
            # Drive past the last block before reversing back to the free bay.
            if self._park_recenter_t is not None and self._now() - self._park_recenter_t < 3.2:
                return self._follow(0.08)
            self._park_phase = 'align'
            self._park_mark = (x, y)
            return 0.0, 0.0

        if self._park_phase == 'align':
            # Line up with the free bay from the occupied marker in the robot frame.
            # Facing west beside the free bay, the marker is about 0.85 m to the left.
            target_fwd = 0.64 if self._park_free == 'right' else -0.42
            obs = self._marker_obs()
            yaw_err = wrap_pi(math.pi - yaw)
            backed = 0.0 if self._park_mark is None else math.hypot(x - self._park_mark[0], y - self._park_mark[1])
            # Block 3 is on the south side, block 2 on the north side. Clear them on opposite sides.
            bias = 0.12 if backed < 0.30 else -0.12
            if obs is None:
                return -0.05, clamp(1.8 * yaw_err + bias, -0.45, 0.45)
            fwd, left = obs
            if abs(yaw_err) > 0.18:
                return 0.0, clamp(1.5 * yaw_err, -0.55, 0.55)
            if abs(fwd - target_fwd) > 0.06 or backed < 0.30:
                # Marker ahead of the target means the free bay is still farther west.
                speed = 0.06 if fwd > target_fwd and backed >= 0.30 else -0.05
                return speed, clamp(1.6 * yaw_err + (bias if speed < 0.0 else 0.0), -0.45, 0.45)
            self._park_phase = 'turn'
            self.get_logger().info(
                f'TRIAL parking aligned free={self._park_free} marker_fwd={fwd:.2f} left={left:.2f}'
            )
            return 0.0, 0.0

        if self._park_phase == 'turn':
            err = wrap_pi(-math.pi / 2.0 - yaw)
            if abs(err) < 0.06:
                self._park_phase = 'enter'
                self._park_mark = (x, y)
                return 0.0, 0.0
            return 0.0, clamp(1.4 * err, -0.60, 0.60)

        if self._park_phase == 'enter':
            traveled = 0.0 if self._park_mark is None else math.hypot(x - self._park_mark[0], y - self._park_mark[1])
            if traveled >= 0.80 or y <= 2.70:
                self._park_phase = 'hold'
                self._park_hold_t = self._now()
                self.get_logger().info(f'TRIAL parking HOLD x={x:.3f} y={y:.3f} travel={traveled:.2f}')
                return 0.0, 0.0
            err = wrap_pi(-math.pi / 2.0 - yaw)
            return 0.08, clamp(1.3 * err, -0.40, 0.40)

        if self._park_phase == 'hold':
            if self._park_hold_t is not None and self._now() - self._park_hold_t >= 2.10:
                self._park_phase = 'exit'
                self._park_mark = (x, y)
                self.get_logger().info('TRIAL parking hold DONE')
            return 0.0, 0.0

        if self._park_phase == 'exit':
            traveled = 0.0 if self._park_mark is None else math.hypot(x - self._park_mark[0], y - self._park_mark[1])
            # Straight reverse from the right bay meets the north block, so the
            # axle stops short of the center. The remembered free side clears the rest.
            if traveled >= 0.95:
                err = wrap_pi(math.pi - yaw)
                if abs(err) < 0.12:
                    # Parking slip makes the integrated pose unreliable. The exit pose is known.
                    bay_x = PARK_BAY_X[self._park_free]
                    self._pose = (bay_x, PARK_ROAD_Y, math.pi)
                    self._park_done = True
                    self._path.reset_near(bay_x, PARK_ROAD_Y)
                    self.get_logger().info('TRIAL parking DONE')
                    return 0.0, 0.0
                return 0.0, clamp(1.5 * err, -0.65, 0.65)
            err = wrap_pi(-math.pi / 2.0 - yaw)
            return -0.08, clamp(1.2 * err, -0.40, 0.40)

        return 0.0, 0.0

    def _marker_obs(self) -> Optional[tuple[float, float]]:
        """Median marker hit in the robot frame: forward, left."""
        if self._scan is None:
            return None
        fwds = []
        lefts = []
        angle_min = float(self._scan.angle_min)
        inc = float(self._scan.angle_increment)
        for i, r in enumerate(self._scan.ranges):
            if r is None or not math.isfinite(r) or r < 0.25 or r > 1.8:
                continue
            ar = wrap_pi(angle_min + i * inc + math.pi)
            fwd = r * math.cos(ar)
            left = r * math.sin(ar)
            # Marker stands in a bay, south of the westbound robot.
            if 0.55 < left < 1.15 and -0.85 < fwd < 1.25:
                fwds.append(fwd)
                lefts.append(left)
        if len(fwds) < 4:
            return None
        fwds.sort()
        lefts.sort()
        mid = len(fwds) // 2
        return fwds[mid], lefts[mid]

    def _choose_bay(self) -> Optional[str]:
        """Occupied bay from the marker pose relative to the westbound robot."""
        if self._scan is None or self._pose is None:
            return None
        x, y, yaw = self._pose
        # Marker is a tall return south of the road. Pick the closer bay center.
        best = None
        best_r = 9.0
        angle_min = float(self._scan.angle_min)
        inc = float(self._scan.angle_increment)
        for i, r in enumerate(self._scan.ranges):
            if r is None or not math.isfinite(r) or r < 0.15 or r > 1.8:
                continue
            ar = wrap_pi(angle_min + i * inc + math.pi)
            # Point in odom.
            bx = x + r * math.cos(yaw + ar)
            by = y + r * math.sin(yaw + ar)
            # Marker body sits in a bay, south of the road and clear of the parking sign.
            if by > 2.95 or by < 2.30 or bx < -0.05 or bx > 1.05:
                continue
            if r < best_r:
                best_r = r
                best = (bx, by)
        if best is None:
            return None
        # Bay whose center is farther from the marker is free.
        d_left = abs(best[0] - PARK_BAY_X['left'])
        d_right = abs(best[0] - PARK_BAY_X['right'])
        occupied = 'left' if d_left < d_right else 'right'
        return 'right' if occupied == 'left' else 'left'

    def _near_barrier(self, x: float, y: float) -> bool:
        # Barrier straight is westbound at odom y ~= 0.86. The east straight is excluded by x.
        return (
            self._park_done
            and 0.62 < y < 1.12
            and x < 1.40
            and self._lap_progress > 280
        )

    def _barrier(self, x: float, y: float, yaw: float) -> tuple[float, float]:
        closed = _boom_closed(self._image)
        if self._barrier_phase == 'approach':
            # Front edge must stay before the stop line. Pose and the painted line both count.
            line_seen = bool(self._vout.stop_line) and x < 1.15
            if x <= BARRIER_STOP_AXLE_X or line_seen:
                self._barrier_phase = 'wait'
                self.get_logger().info(
                    f'TRIAL barrier STOP axle_x={x:.3f} closed={closed} line={line_seen}'
                )
                return 0.0, 0.0
            return self._follow(0.08)

        if self._barrier_phase == 'wait':
            if not closed:
                self._barrier_open_votes += 1
            else:
                self._barrier_open_votes = 0
            if self._barrier_open_votes >= 4:
                self._barrier_phase = 'go'
                self.get_logger().info('TRIAL barrier OPEN')
            return 0.0, 0.0

        # Drive through the gate, then resume the centerline toward the finish.
        if x < 0.28:
            self._barrier_done = True
            self.get_logger().info('TRIAL barrier DONE')
        return self._follow(0.10)

    def _finish(self, x: float, y: float) -> tuple[float, float]:
        if self._finish_hold_t is not None:
            if self._now() - self._finish_hold_t >= 1.0:
                self._phase = 'done'
                self.get_logger().info(f'TRIAL finish DONE axle_x={x:.3f}')
                self.get_logger().info('MISSION COMPLETE')
            return 0.0, 0.0
        if x >= FINISH_STOP_X and self._finish_crossed:
            self._finish_hold_t = self._now()
            self.get_logger().info(f'TRIAL finish STOP axle_x={x:.3f}')
            return 0.0, 0.0
        if x >= 0.0 and abs(y) < 0.18:
            if not self._finish_crossed:
                self._finish_crossed = True
                self.get_logger().info(f'TRIAL finish crossed axle_x={x:.3f}')
        return self._follow(0.11)


def _vision_defaults() -> dict:
    return {
        'target_x_frac': 0.50,
        'roi_top_frac': 0.42,
        'roi_bottom_frac': 0.92,
        'zone_top_frac': 0.42,
        'zone_bottom_frac': 0.95,
        'lane_rows': 9,
        'default_half_width_px': 100.0,
        'stop_line_ratio': 0.03,
        'white_h_low': 0, 'white_h_high': 179,
        'white_s_low': 0, 'white_s_high': 45,
        'white_v_low': 160, 'white_v_high': 255,
        'yellow_h_low': 18, 'yellow_h_high': 40,
        'yellow_s_low': 60, 'yellow_s_high': 255,
        'yellow_v_low': 80, 'yellow_v_high': 255,
        'green_h_low': 35, 'green_h_high': 95,
        'green_s_low': 45, 'green_s_high': 255,
        'green_v_low': 35, 'green_v_high': 255,
        'brake_h_low': 5, 'brake_h_high': 30,
        'brake_s_low': 30, 'brake_s_high': 220,
        'brake_v_low': 15, 'brake_v_high': 150,
    }


def _traffic_light(bgr) -> Optional[str]:
    """Return the lit lamp. The signal head is a small blob, unlike lane paint."""
    import cv2
    import numpy as np

    h, w = bgr.shape[:2]
    roi = bgr[0:int(0.50 * h), 0:int(0.62 * w)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    masks = {
        'red': cv2.inRange(hsv, (0, 90, 90), (10, 255, 255))
        | cv2.inRange(hsv, (170, 90, 90), (179, 255, 255)),
        'yellow': cv2.inRange(hsv, (16, 90, 90), (38, 255, 255)),
        'green': cv2.inRange(hsv, (45, 70, 70), (90, 255, 255)),
    }
    best_name = None
    best_score = 0.0
    for name, mask in masks.items():
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 3.0 or area > 40.0:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            pad = 6
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1 = min(roi.shape[1], x + bw + pad)
            y1 = min(roi.shape[0], y + bh + pad)
            surround = float(hsv[y0:y1, x0:x1, 2].mean())
            blob_v = float(hsv[y:y + bh, x:x + bw, 2].mean())
            # Lit lamp sits in the dark housing; lane paint does not.
            if surround > 85.0 or blob_v < surround + 35.0:
                continue
            score = blob_v - surround
            if score > best_score:
                best_score = score
                best_name = name
    return best_name


def _boom_closed(bgr) -> bool:
    """Closed boom is a horizontal red bar across the lane. Open boom is a narrow vertical pole."""
    import cv2
    import numpy as np

    if bgr is None:
        return True
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 80, 70), (12, 255, 255)) | cv2.inRange(hsv, (168, 80, 70), (179, 255, 255))
    # At the stop line the closed bar spans the lane center. The raised flag stays on the right.
    roi = red[int(0.32 * h):int(0.55 * h), int(0.25 * w):int(0.78 * w)]
    widest = 0
    for row in roi:
        xs = np.flatnonzero(row)
        if xs.size:
            widest = max(widest, int(xs[-1] - xs[0]))
    return widest >= 55


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MissionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._pub_cmd(0.0, 0.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
