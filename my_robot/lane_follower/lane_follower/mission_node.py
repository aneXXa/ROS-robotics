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
from std_msgs.msg import String

from lane_follower.centerline import WAYPOINTS
from lane_follower.geom import Pose, clamp, wrap_pi, yaw_from_quat
from lane_follower.lidar import LidarOut, analyze_scan
from lane_follower.ned_yaw import mission_yaw_from_imu
from lane_follower.path_follow import PathFollower
from lane_follower.skip_trial import TRIAL_ORDER, parse_skip_request
from lane_follower.vision import Vision, VisionOut, real_traffic_light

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

# Named starts for a real check. The operator places the robot at that trial.
# Pose is the odometry-frame start of the trial, nose along the driving direction.
# Index is the matching centerline point. The finish index is on the last straight,
# because the path returns to the start line and a nearest-point search would
# otherwise pick the beginning of the lap.
TRIAL_STARTS = {
    'accel_brake': (0.00, 0.00, 0.0, 0),
    'bumps_zigzag': (3.52, 0.70, math.pi / 2.0, 73),
    'construction': (1.70, 3.46, math.pi, 155),
    'parking': (1.00, 3.46, math.pi, 168),
    'barrier': (1.25, 0.86, math.pi, 312),
    'finish': (-0.16, 0.00, 0.0, 365),
}


class MissionNode(Node):
    def __init__(self) -> None:
        super().__init__('lane_follower')
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('publish_rate_hz', 20.0)
        self.declare_parameter('cruise_speed', 0.16)
        self.declare_parameter('green_votes', 3)
        self.declare_parameter('lane_kp', 0.45)
        self.declare_parameter('brake_stop_row', 400)
        self.declare_parameter('barrier_stop_row', 450)
        self.declare_parameter('park_look_split_px', 320.0)
        self.declare_parameter('vision_profile', 'sim')
        self.declare_parameter('start_on_green', False)
        self.declare_parameter('scale_rows_to_image', False)
        self.declare_parameter('start_trial', 'traffic_light')
        for key, value in _vision_defaults().items():
            self.declare_parameter(key, value)

        self._bridge = CvBridge()
        vision_params = _vision_defaults()
        for key in vision_params:
            vision_params[key] = self.get_parameter(key).value
        self._profile = str(self.get_parameter('vision_profile').value)
        vision_params['vision_profile'] = self._profile
        self._vision = Vision(vision_params)
        self._start_on_green = bool(self.get_parameter('start_on_green').value)
        self._scale_rows = bool(self.get_parameter('scale_rows_to_image').value)
        self._brake_stop_row = int(self.get_parameter('brake_stop_row').value)
        self._barrier_stop_row = int(self.get_parameter('barrier_stop_row').value)
        self._park_split = float(self.get_parameter('park_look_split_px').value)
        self._image_scaled = False
        self._path = PathFollower(WAYPOINTS, lookahead=0.22)
        self._pose: Optional[Pose] = None
        self._raw_odom: Optional[Pose] = None
        self._imu_yaw: Optional[float] = None
        self._imu_heading0: Optional[float] = None
        self._align_trial_yaw: Optional[float] = None
        self._fallback_odom_yaw0: Optional[float] = None
        self._odom_fallback_logged = False
        self._slip_travel = 0.0
        self._slip_front0: Optional[float] = None
        self._slip_hold = False
        self._slip_hold_front = 99.0
        self._scan: Optional[LaserScan] = None
        self._lidar = LidarOut(99.0, 99.0, 99.0, None, None, None, 99.0)
        self._image: Optional[object] = None
        self._image_seq = 0
        self._vout = VisionOut(
            0.0, False, 0.0, 0.0, False, None, None, False, None, None, 0.0, None, False, 0.0, 0.0
        )

        self._start_trial = str(self.get_parameter('start_trial').value)
        self._start_ready = self._start_trial == 'traffic_light'
        self._yaw_offset = 0.0
        if self._start_trial not in TRIAL_ORDER:
            self.get_logger().error(
                f'unknown start_trial {self._start_trial!r}; staying stopped'
            )
            self._start_trial = ''
            self._start_ready = False
        self._phase = 'wait_light' if self._start_trial == 'traffic_light' else 'run'
        self._light_votes = 0
        self._saw_stop_light = False
        self._brake_hold_t: Optional[float] = None
        self._brake_done = False
        self._brake_seen = False
        self._brake_near_prev = 0.0
        self._bumps = set()
        self._construct_passed = 0
        self._construct_side: Optional[str] = None
        self._construct_free: Optional[str] = None
        self._park_phase = 'seek'
        self._park_look_due = False
        self._park_free: Optional[str] = None
        self._park_seen = 0
        self._park_look_votes: list[float] = []
        self._park_look_t: Optional[float] = None
        self._park_look_seq = -1
        self._park_mark: Optional[tuple[float, float]] = None
        self._park_recenter_t: Optional[float] = None
        self._park_hold_t: Optional[float] = None
        self._park_rejoin_t: Optional[float] = None
        self._rejoin_free: Optional[str] = None
        self._park_exit_votes = 0
        self._park_exit_seq = -1
        self._park_exit_seen = False
        self._park_done = False
        # Live skip of parking. Kept apart from _park_done so a skip before the
        # bays does not turn on the post-parking slip hold.
        self._park_skipped = False
        self._park_marker_fwd = None
        self._barrier_phase = 'approach'
        self._barrier_line = False
        self._barrier_line_row = 0
        self._barrier_open_votes = 0
        self._barrier_done = False
        self._finish_crossed = False
        self._finish_hold_t: Optional[float] = None
        self._lap_progress = 0
        if self._start_trial and self._start_trial != 'traffic_light':
            self._prepare_skipped_trials(self._start_trial)

        cmd_t = str(self.get_parameter('cmd_vel_topic').value)
        img_t = str(self.get_parameter('image_topic').value)
        self._pub = self.create_publisher(TwistStamped, cmd_t, 10)
        self.create_subscription(Image, img_t, self._on_image, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self._on_odom, 10)
        self.create_subscription(Imu, '/imu', self._on_imu, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self._on_scan, qos_profile_sensor_data)
        # Second terminal: ros2 topic pub --once /skip_trial std_msgs/msg/String
        self.create_subscription(String, '/skip_trial', self._on_skip_trial, 10)
        rate = float(self.get_parameter('publish_rate_hz').value)
        self.create_timer(1.0 / max(rate, 1.0), self._on_timer)
        if self._start_trial == 'traffic_light':
            self.get_logger().info(
                'mission: wait for green, then centerline travel with brake, bumps, '
                'construction, parking, barrier, and finish'
            )
        elif self._start_trial:
            self.get_logger().info(
                f'mission: start at {self._start_trial}; earlier trials are skipped'
            )
        if self._start_trial:
            self.get_logger().info(
                'mission: skip the current or a named trial on /skip_trial '
                '(std_msgs/msg/String)'
            )

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _imu_heading(self, msg: Imu) -> float:
        q = msg.orientation
        # Simulation /imu stays the ROS yaw. base_link_ned is converted first.
        yaw = mission_yaw_from_imu(
            str(msg.header.frame_id),
            float(q.x),
            float(q.y),
            float(q.z),
            float(q.w),
        )
        if self._profile == 'real':
            # The placed start heading is yaw 0, including after the relay remap.
            if self._imu_heading0 is None:
                self._imu_heading0 = yaw
            yaw = wrap_pi(yaw - self._imu_heading0)
        return yaw

    def _on_imu(self, msg: Imu) -> None:
        if float(msg.orientation_covariance[0]) < 0.0 and str(msg.header.frame_id) == 'base_link_ned':
            return
        yaw = self._imu_heading(msg)
        if self._align_trial_yaw is not None:
            self._yaw_offset = wrap_pi(self._align_trial_yaw - yaw)
            self._align_trial_yaw = None
        # Planar yaw from the IMU quaternion. Spawn heading is yaw 0.
        self._imu_yaw = wrap_pi(yaw + self._yaw_offset)
        if self._pose is not None:
            self._pose = (self._pose[0], self._pose[1], self._imu_yaw)

    def _skipped_start_waiting_for_imu(self) -> bool:
        return (
            self._start_ready
            and self._start_trial not in ('', 'traffic_light')
            and self._imu_yaw is None
        )

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        raw = (float(p.x), float(p.y), yaw_from_quat(float(q.z), float(q.w)))
        # A skipped start rewrites the pose. Raw /odom must not replace it on the
        # next sample when the converted IMU yaw is still missing.
        if self._skipped_start_waiting_for_imu() and self._pose is not None:
            if not self._odom_fallback_logged:
                self.get_logger().warning(
                    'start_trial pose held: /imu yaw missing; '
                    'using odometry yaw as fallback'
                )
                self._odom_fallback_logged = True
            if self._raw_odom is None or self._fallback_odom_yaw0 is None:
                self._raw_odom = raw
                self._fallback_odom_yaw0 = raw[2]
                return
            dx = raw[0] - self._raw_odom[0]
            dy = raw[1] - self._raw_odom[1]
            prev_yaw = self._raw_odom[2]
            fwd = math.cos(prev_yaw) * dx + math.sin(prev_yaw) * dy
            left = -math.sin(prev_yaw) * dx + math.cos(prev_yaw) * dy
            yaw = wrap_pi(self._pose[2] + wrap_pi(raw[2] - self._raw_odom[2]))
            x = self._pose[0] + math.cos(yaw) * fwd - math.sin(yaw) * left
            y = self._pose[1] + math.sin(yaw) * fwd + math.cos(yaw) * left
            self._pose = (x, y, yaw)
            self._raw_odom = raw
            return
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
        # After parking, block 3 can stop the car while the wheels keep turning.
        # Hold the fused pose then, so the follower does not start the west
        # descent from wheel slip. Construction offsets still need the wheel pose.
        if self._park_done:
            front = float(self._lidar.front_min)
            if self._slip_hold:
                if front < self._slip_hold_front - 0.05 or front > 1.00:
                    self._slip_hold = False
                    self._slip_travel = 0.0
                    self._slip_front0 = front
            elif fwd > 0.002:
                if self._slip_front0 is None:
                    self._slip_front0 = front
                self._slip_travel += fwd
                if self._slip_travel >= 0.10:
                    closed = self._slip_front0 - front
                    if front < 0.90 and closed < 0.03:
                        self._slip_hold = True
                        self._slip_hold_front = front
                    self._slip_travel = 0.0
                    self._slip_front0 = front
            if self._slip_hold and fwd > 0.0:
                fwd = 0.0
                left = 0.0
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
        self._image_seq += 1
        if self._scale_rows and not self._image_scaled:
            img_h, img_w = bgr.shape[:2]
            # Row stops and the parking split were measured on a 640x480 frame.
            if img_h > 0 and img_h != 480:
                self._brake_stop_row = int(round(self._brake_stop_row * img_h / 480.0))
                self._barrier_stop_row = int(round(self._barrier_stop_row * img_h / 480.0))
            if img_w > 0 and img_w != 640:
                self._park_split = self._park_split * img_w / 640.0
            self._image_scaled = True
        self._vout = self._vision.process(bgr)
        if self._profile == 'real':
            light = real_traffic_light(bgr)
        else:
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

    def _prepare_skipped_trials(self, start_trial: str) -> None:
        """Mark every trial before start_trial as already done. Do not drive them."""
        start_at = TRIAL_ORDER.index(start_trial)
        if start_at > TRIAL_ORDER.index('accel_brake'):
            self._brake_done = True
        if start_at > TRIAL_ORDER.index('bumps_zigzag'):
            self._bumps = {1, 2, 'zigzag'}
        if start_at > TRIAL_ORDER.index('construction'):
            self._construct_passed = 3
        if start_at > TRIAL_ORDER.index('parking'):
            self._park_done = True
        if start_at > TRIAL_ORDER.index('barrier'):
            self._barrier_done = True

    def _parking_closed(self) -> bool:
        """Parking is finished or was skipped. The maneuver must not run."""
        return self._park_done or self._park_skipped

    def _parking_active(self) -> bool:
        if self._parking_closed():
            return False
        return (
            self._park_phase != 'seek'
            or self._park_look_due
            or self._park_free is not None
        )

    def _trial_done(self, name: str) -> bool:
        if name == 'traffic_light':
            return self._phase != 'wait_light'
        if name == 'accel_brake':
            return self._brake_done
        if name == 'bumps_zigzag':
            return 'zigzag' in self._bumps
        if name == 'construction':
            return self._construct_passed >= 3
        if name == 'parking':
            return self._parking_closed()
        if name == 'barrier':
            return self._barrier_done
        if name == 'finish':
            return self._phase == 'done'
        return False

    def _current_trial(self) -> Optional[str]:
        if self._phase == 'done':
            return None
        if self._phase == 'wait_light':
            return 'traffic_light'
        if not self._brake_done:
            return 'accel_brake'
        # The bay look starts on the construction straight, before every block
        # is counted. Once that look has begun, the current trial is parking.
        if self._parking_active():
            return 'parking'
        if 'zigzag' not in self._bumps:
            return 'bumps_zigzag'
        if self._construct_passed < 3:
            return 'construction'
        if not self._parking_closed():
            return 'parking'
        if not self._barrier_done:
            return 'barrier'
        return 'finish'

    def _on_skip_trial(self, msg: String) -> None:
        raw = '' if msg.data is None else str(msg.data)
        if not self._start_trial:
            self.get_logger().warning(
                f'SKIP ignored: mission is stopped, request {raw!r}'
            )
            return
        if self._phase == 'done':
            self.get_logger().info(f'SKIP ignored: mission already complete, request {raw!r}')
            return
        requested = parse_skip_request(raw)
        if requested is None:
            self.get_logger().warning(f'SKIP ignored: unknown trial {raw.strip()!r}')
            return
        if requested == 'current':
            name = self._current_trial()
            if name is None:
                self.get_logger().info('SKIP ignored: no current trial')
                return
        else:
            name = requested
        if name == 'finish' and self._current_trial() != 'finish':
            self.get_logger().info('SKIP ignored: finish is not the current trial')
            return
        if self._trial_done(name):
            self.get_logger().info(f'SKIP ignored: {name} already done')
            return
        self._skip_trial(name)

    def _skip_trial(self, name: str) -> None:
        """Mark one trial done and keep driving the road. Do not reverse or teleport."""
        if name == 'traffic_light':
            self._phase = 'run'
        elif name == 'accel_brake':
            self._brake_done = True
            self._brake_hold_t = None
        elif name == 'bumps_zigzag':
            self._bumps.update((1, 2, 'zigzag'))
        elif name == 'construction':
            self._construct_passed = 3
        elif name == 'parking':
            # Drop any look or bay maneuver. Stay on the road and do not reverse.
            self._park_skipped = True
            self._park_look_due = False
            self._park_phase = 'seek'
            self._park_free = None
            self._park_look_votes = []
            self._park_hold_t = None
            self._park_rejoin_t = None
        elif name == 'barrier':
            self._barrier_done = True
            self._barrier_phase = 'approach'
        elif name == 'finish':
            self._phase = 'done'
            self.get_logger().info('MISSION COMPLETE')
        self.get_logger().info(f'SKIP trial={name}')

    def _apply_skipped_start(self) -> bool:
        """Place the known pose at the chosen trial. The robot itself is not moved."""
        if self._start_ready:
            return True
        if not self._start_trial or self._pose is None:
            return False
        spec = TRIAL_STARTS.get(self._start_trial)
        if spec is None:
            return False
        trial_x, trial_y, trial_yaw, trial_index = spec
        yaw_now = self._pose[2] if self._imu_yaw is None else self._imu_yaw
        # The first heading is the direction the operator set. Map it to the trial heading.
        self._yaw_offset = wrap_pi(trial_yaw - yaw_now)
        if self._imu_yaw is None:
            self._align_trial_yaw = trial_yaw
            self._fallback_odom_yaw0 = None if self._raw_odom is None else self._raw_odom[2]
        else:
            self._align_trial_yaw = None
        self._imu_yaw = trial_yaw if self._imu_yaw is not None else None
        self._pose = (trial_x, trial_y, trial_yaw)
        self._path.set_progress(trial_index)
        self._lap_progress = trial_index
        self._start_ready = True
        self.get_logger().info(
            f'SKIP start_trial={self._start_trial} '
            f'x={trial_x:.2f} y={trial_y:.2f} yaw={trial_yaw:.2f}'
        )
        return True

    def _on_timer(self) -> None:
        if self._image is None or self._pose is None:
            return
        if not self._apply_skipped_start():
            self._pub_cmd(0.0, 0.0)
            return
        light = getattr(self, '_light', None)
        if self._phase == 'wait_light':
            if light in ('red', 'yellow'):
                self._saw_stop_light = True
                self._light_votes = 0
            elif light == 'green' and (self._saw_stop_light or self._start_on_green):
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
        # Look for the free bay only when no construction block is close ahead.
        # The look used to start inside the block gap and skip the lidar offset.
        looking = self._park_phase in ('look', 'return', 'rejoin')
        early_look = (
            not self._parking_closed()
            and self._park_phase == 'seek'
            and self._park_free is None
            and y > 3.15
            and 0.85 < x < 1.18
            and self._lap_progress > 150
            and self._lidar.front_min > 0.60
        )
        if early_look:
            # Stay in the look until the marker is read. The window is short,
            # and the construction offset leaves the heading off west.
            self._park_look_due = True
        if not self._parking_closed() and (
            looking
            or early_look
            or self._park_look_due
            or self._park_phase not in ('seek', 'seen')
            or self._park_free is not None
            or self._near_parking(x, y)
        ):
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
        # The west descent and the southeast corner are narrow. Use path progress,
        # because the pose drifts after parking and the corner index does not.
        if (
            190 <= self._lap_progress <= 235
            or 268 <= self._lap_progress <= 310
            or (self._barrier_done and self._lap_progress >= 335)
        ):
            speed = min(speed, 0.08)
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
        # The fixed offset is for block 3 after the other blocks are passed.
        # A parking skip can happen before that, and the later blocks need the
        # live lidar side. Holding the first free side pins the car on block 2.
        if (
            self._parking_closed()
            and self._construct_passed >= 3
            and self._construct_free
            and x > CONSTRUCT_X[-1] - 0.28
            and y > 3.05
        ):
            # Block 3 is still beside the lane. Offset only while it is close,
            # then let the camera bring the car back to the lane center.
            if self._lidar.front_min < 0.80:
                v, w = self._construction(
                    x, y, yaw, v, w, force_side=self._construct_free, shift=0.16
                )
            elif self._vout.lane_ok:
                v, w = self._camera_correct(v, w)
        elif self._in_construction(x, y):
            v, w = self._construction(x, y, yaw, v, w)
        else:
            v, w = self._camera_correct(v, w)
        # After parking the fused x can sit ahead of the car. On the eastbound
        # straight that makes the follower start the southeast turn early, and
        # the right wheel leaves the lane. While that straight lane is centered
        # in view, follow the camera and ignore the path turn. The corner itself
        # moves the lane center, and then the path turn is allowed.
        if (
            self._park_done
            and not self._park_skipped
            and not self._barrier_done
            and abs(yaw) < 0.30
            and 1.55 < y < 2.05
            and self._vout.debug_center_x is not None
            and abs(float(self._vout.lane_error)) < 0.28
        ):
            err = float(self._vout.lane_error)
            kp = float(self.get_parameter('lane_kp').value)
            w = clamp(-kp * err - 0.6 * yaw, -0.20, 0.20)
        # On the two narrow corners the camera can lose an edge and the outer
        # wheel crosses the line. Steer away from the nearer side wall.
        # The southeast corner hides both lane edges. A left bias keeps the car
        # from cutting inside, where the right wheel left the lane.
        if 268 <= self._lap_progress <= 310 and self._vout.debug_center_x is None:
            w = clamp(w + 0.22, -1.15, 1.15)
        return v, w

    def _camera_correct(self, v: float, w: float) -> tuple[float, float]:
        """Nudge the path command toward the lane center seen by the camera."""
        # On a corner one edge can leave the ROI, so lane_ok drops. The remaining
        # center is still the camera correction that keeps the wheel off the line.
        if self._vout.debug_center_x is None or self._vout.brake_far_row is not None:
            return v, w
        # The real profile steers only when both lane edges were paired.
        if self._profile == 'real' and not self._vout.lane_ok:
            return v, w
        err = float(self._vout.lane_error)
        if abs(err) > 0.55:
            return v, w
        kp = float(self.get_parameter('lane_kp').value)
        # Positive lane error means the lane center is right of the image target.
        return v, clamp(w - kp * err, -1.15, 1.15)

    def _brake(self, x: float) -> tuple[float, float]:
        far = self._vout.brake_far_row
        near = float(self._vout.brake_near)
        if far is not None or near > 0.20:
            self._brake_seen = True
        if self._brake_hold_t is not None:
            self._brake_near_prev = near
            if self._now() - self._brake_hold_t >= 1.80:
                self._brake_done = True
                self.get_logger().info(
                    f'TRIAL accel_brake DONE axle_x={x:.3f} camera_row={far}'
                )
                return 0.0, 0.0
            return 0.0, 0.0
        stop_row = int(self._brake_stop_row)
        paint_at_bumper = far is not None and far >= stop_row
        paint_just_passed = (
            self._brake_seen and far is None and near < 0.08 and self._brake_near_prev > 0.25
        )
        self._brake_near_prev = near
        # The stop is the camera seeing the brown zone reach the bumper.
        # Odometry x is logged, and it does not trigger the stop by itself.
        if self._brake_seen and (paint_at_bumper or paint_just_passed):
            self._brake_hold_t = self._now()
            self.get_logger().info(
                f'TRIAL accel_brake STOP axle_x={x:.3f} camera_row={far} '
                f'near={near:.2f} zone={BRAKE_ZONE}'
            )
            return 0.0, 0.0
        speed = 0.09 if (far is not None or x >= BRAKE_ZONE[0] - 0.12) else 0.28
        v, w = self._follow(speed)
        return self._camera_correct(v, w)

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
        # A blocked front means the axle has not cleared the block, even if odometry drifted.
        if passed > self._construct_passed and lid.front_min > 0.50:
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
            (not self._parking_closed())
            and self._park_free is not None
            and self._construct_passed >= 3
            and x < 0.18
            and y > 2.90
            and self._lap_progress > 170
        )

    def _parking(self, x: float, y: float, yaw: float) -> tuple[float, float]:
        if self._park_phase == 'seen':
            # Bay choice is already done. Start the parking maneuver.
            self._park_phase = 'seek'
        if self._park_phase == 'back':
            return self._back_to_look(x, y, yaw)
        if self._park_phase == 'again':
            # After the look, drive west past the blocks again before parking.
            if x < 0.12 and self._lidar.front_min > 0.50:
                self._park_phase = 'seek'
                return 0.0, 0.0
            v, w = self._follow(0.08)
            if self._in_construction(x, y):
                return self._construction(x, y, yaw, v, w)
            return v, w
        if self._park_phase == 'seek':
            # Look before the car passes the bays. Construction ends west of them,
            # where the right-bay marker is no longer in the camera view.
            if self._park_free is not None:
                # Drive to the free bay on the road, then turn in. Reversing
                # from west of the bays can pin the car on a north block.
                self._park_phase = 'approach'
                return 0.0, 0.0
            # The look pose faces the bays. Do not wait for a west heading:
            # the construction offset leaves yaw outside the old 0.20 rad gate,
            # the car drives out of the look window, and the later return
            # crosses the blocks eastbound.
            on_road = abs(y - PARK_ROAD_Y) < 0.14
            clear = self._lidar.front_min > 0.60
            in_window = 0.85 < x < 1.18
            if not self._park_look_due and not in_window:
                if self._in_construction(x, y):
                    v, w = self._follow(0.08)
                    return self._construction(x, y, yaw, v, w)
                return self._camera_correct(*self._follow(0.08))
            if not on_road or not clear:
                if self._in_construction(x, y) or not clear:
                    v, w = self._follow(0.08)
                    return self._construction(x, y, yaw, v, w)
                return self._camera_correct(*self._follow(0.08))
            self._park_look_due = False
            self._park_phase = 'look'
            self._park_look_votes = []
            self._park_look_seq = self._image_seq
            self._park_look_t = self._now()
            return 0.0, 0.0

        if self._park_phase == 'approach':
            return self._approach_bay(x, y, yaw)
        if self._park_phase == 'rejoin':
            return self._rejoin_road(x, y, yaw)

        if self._park_phase == 'look':
            # Face the bays. From this view the marker centroid separates the two bays.
            look_yaw = math.pi + 1.0
            err = wrap_pi(look_yaw - yaw)
            if abs(err) > 0.08:
                # Do not classify while turning: the forward view puts the marker
                # at a different image x than the look pose.
                self._park_look_votes = []
                self._park_look_seq = self._image_seq
                return 0.0, clamp(1.3 * err, -0.55, 0.55)
            # Count only frames that arrived after the look heading was reached.
            if self._image_seq != self._park_look_seq and self._vout.marker_seen and self._vout.marker_cx is not None:
                self._park_look_seq = self._image_seq
                self._park_look_votes.append(float(self._vout.marker_cx))
            if len(self._park_look_votes) < 6:
                if self._park_look_t is not None and self._now() - self._park_look_t > 6.0:
                    self.get_logger().warning('TRIAL parking camera marker not seen')
                    self._park_look_t = self._now()
                return 0.0, 0.0
            votes = sorted(self._park_look_votes)
            marker_cx = votes[len(votes) // 2]
            split = float(self._park_split)
            # At the look pose, the left-bay marker sits farther right in the image.
            occupied = 'left' if marker_cx >= split else 'right'
            self._park_free = 'right' if occupied == 'left' else 'left'
            self._park_marker_fwd = None
            self._park_phase = 'return'
            self.get_logger().info(
                f'TRIAL parking free_bay={self._park_free} marker_cx={marker_cx:.0f} '
                f'occupied={occupied} yaw={yaw:.2f} x={x:.2f} y={y:.2f}'
            )
            return 0.0, 0.0

        if self._park_phase == 'return':
            err = wrap_pi(math.pi - yaw)
            if abs(err) > 0.10:
                return 0.0, clamp(1.3 * err, -0.55, 0.55)
            # The look station is east of the bays. Approach the free bay from
            # here. Driving west past the bays first makes the return turn across
            # the road and enter beside the wrong bay.
            self._construct_side = None
            self._park_phase = 'seen'
            return 0.0, 0.0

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
            # Reverse clear of the blocks first. After that, follow the marker
            # instead of reversing whenever the traveled distance sits on 0.30 m.
            if backed < 0.30:
                return -0.05, clamp(1.6 * yaw_err + bias, -0.45, 0.45)
            if abs(fwd - target_fwd) > 0.06:
                speed = 0.06 if fwd > target_fwd else -0.05
                return speed, clamp(1.6 * yaw_err, -0.45, 0.45)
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
                self._park_exit_votes = 0
                self._park_exit_seq = self._image_seq
                self._park_exit_seen = False
                self.get_logger().info('TRIAL parking hold DONE')
            return 0.0, 0.0

        if self._park_phase == 'exit':
            traveled = 0.0 if self._park_mark is None else math.hypot(x - self._park_mark[0], y - self._park_mark[1])
            # The mouth line enters the lower frame while the car is still in the
            # bay, then leaves once the axle is on the road. Stop on that falling
            # edge. A block or a close rear return stops the reverse sooner.
            white = float(self._vout.exit_white)
            if self._image_seq != self._park_exit_seq:
                self._park_exit_seq = self._image_seq
                if white >= 0.40:
                    self._park_exit_seen = True
                    self._park_exit_votes = 0
                elif self._park_exit_seen and white <= 0.22:
                    self._park_exit_votes += 1
                else:
                    self._park_exit_votes = 0
            rear = self._rear_min()
            rear_close = rear is not None and rear < 0.16 and traveled > 0.35
            # A partial block at the side of the frame is the next road block,
            # not the bay. Only a block that fills the camera stops the reverse.
            block_close = float(self._vout.exit_block) >= 0.70 and traveled > 0.25
            on_road = self._park_exit_votes >= 2
            # Pose travel slips in the bay, so a 0.72 m cap can stop the axle
            # short of the lane. The lane center is the camera check that the
            # car is back on the road.
            lane_on_road = (
                traveled > 0.40
                and self._vout.debug_center_x is not None
                and abs(float(self._vout.lane_error)) < 0.45
            )
            if on_road or lane_on_road or rear_close or block_close or traveled >= 1.05:
                err = wrap_pi(math.pi - yaw)
                if abs(err) < 0.12:
                    # Stopped short of the lane center. Rejoin with the camera
                    # before the west corner.
                    self._park_phase = 'rejoin'
                    self._park_rejoin_t = self._now()
                    self.get_logger().info(
                        f'TRIAL parking exit white={white:.2f} '
                        f'block={float(self._vout.exit_block):.2f} rear={rear} travel={traveled:.2f}'
                    )
                    return 0.0, 0.0
                return 0.0, clamp(1.5 * err, -0.65, 0.65)
            err = wrap_pi(-math.pi / 2.0 - yaw)
            return -0.07, clamp(1.2 * err, -0.40, 0.40)

        return 0.0, 0.0

    def _back_to_look(self, x: float, y: float, yaw: float) -> tuple[float, float]:
        """Drive east to the look station after the westbound construction pass."""
        if 0.92 < x < 1.08 and abs(y - PARK_ROAD_Y) < 0.10:
            self._park_phase = 'look'
            self._park_look_votes = []
            self._park_look_seq = self._image_seq
            self._park_look_t = self._now()
            return 0.0, 0.0
        # Face east first if the car is still pointing west at the end of the straight.
        if x < 0.90 and abs(wrap_pi(yaw)) > 0.45:
            return 0.0, clamp(1.3 * wrap_pi(0.0 - yaw), -0.55, 0.55)
        tx = 1.00 if x > 1.08 else min(x + 0.28, 1.02)
        ty = PARK_ROAD_Y
        if self._lidar.front_min < 0.62 and self._lidar.free_side is not None:
            # Shift the aim point toward the free side of the robot.
            side = 0.16 if self._lidar.free_side == 'left' else -0.16
            ty += side if math.cos(yaw) >= 0.0 else -side
        target_yaw = math.atan2(ty - y, tx - x)
        err = wrap_pi(target_yaw - yaw)
        v = 0.08 * max(0.25, 1.0 - abs(err) / 1.2)
        if abs(err) > 0.9:
            v = 0.04
        return v, clamp(2.0 * err, -0.7, 0.7)

    def _approach_bay(self, x: float, y: float, yaw: float) -> tuple[float, float]:
        """Stop beside the free bay, facing west, then hand over to the turn-in."""
        target = PARK_BAY_X[self._park_free]
        facing_west = abs(wrap_pi(math.pi - yaw)) < 0.25
        obs = self._marker_obs() if facing_west else None
        marker_holds_stop = False
        if obs is not None:
            occupied = 'left' if self._park_free == 'right' else 'right'
            # Facing west, forward points toward decreasing x.
            target_fwd = target - PARK_BAY_X[occupied]
            fwd, left = obs
            # On the road the marker sits about 0.85 m to the left. A hit outside
            # that band is not the bay marker beside the car.
            # The bay marker is often 0.60-0.75 m to the left. A 0.70 m floor
            # rejects that hit, and the car then drives past the free bay.
            if abs(fwd - target_fwd) < 0.10 and 0.58 < left < 1.05:
                x_est = PARK_BAY_X[occupied] + fwd
                # Slip on the way to the bay leaves y short. Entry stops when
                # y reaches 2.70, so a short y ends the reverse on the road.
                self._pose = (x_est, PARK_ROAD_Y, yaw)
                self._park_phase = 'turn'
                self.get_logger().info(
                    f'TRIAL parking aligned free={self._park_free} '
                    f'marker_fwd={fwd:.2f} left={left:.2f} x={x_est:.2f}'
                )
                return 0.0, 0.0
            # The marker is visible and the bay is not beside the axle yet.
            # Do not turn in from the drifted axle pose.
            marker_holds_stop = True
        if (
            not marker_holds_stop
            and abs(x - target) < 0.07
            and abs(wrap_pi(math.pi - yaw)) < 0.25
            and abs(y - PARK_ROAD_Y) < 0.12
        ):
            self._park_phase = 'turn'
            self.get_logger().info(
                f'TRIAL parking aligned free={self._park_free} x={x:.2f} y={y:.2f}'
            )
            return 0.0, 0.0
        # Prefer the marker for the drive direction. Drifted axle x can point
        # the other way while the free bay is still ahead. A block offset can
        # turn the car off west and hide the marker; the last marker distance
        # still says the bay is ahead, so do not reverse on the pose.
        ahead = x > target + 0.04
        if obs is not None:
            occupied = 'left' if self._park_free == 'right' else 'right'
            target_fwd = target - PARK_BAY_X[occupied]
            # The stop window reaches target_fwd-0.10. Reversing at
            # target_fwd+0.04 turns the car around while that window is
            # still open, and the eastbound leg hits the construction block.
            ahead = obs[0] > target_fwd - 0.10
            self._park_marker_fwd = obs[0]
        elif self._park_marker_fwd is not None:
            occupied = 'left' if self._park_free == 'right' else 'right'
            target_fwd = target - PARK_BAY_X[occupied]
            ahead = self._park_marker_fwd > target_fwd - 0.10
        if ahead and abs(wrap_pi(math.pi - yaw)) > 0.35:
            return 0.0, clamp(1.3 * wrap_pi(math.pi - yaw), -0.55, 0.55)
        if ahead:
            # Westbound, same direction as construction.
            v, w = self._follow(0.08)
            if self._in_construction(x, y) or self._lidar.front_min < 0.70:
                return self._construction(x, y, yaw, v, w)
            return v, w
        # Eastbound if the car is already west of the bay.
        # The westbound side shift is the wrong way here: beside the north block
        # the free-side reading chatters and walks the car onto the block.
        # Stay on the road center and let the camera hold the lane.
        if abs(wrap_pi(yaw)) > 0.45:
            return 0.0, clamp(1.3 * wrap_pi(0.0 - yaw), -0.55, 0.55)
        tx = min(x + 0.25, target)
        ty = PARK_ROAD_Y
        err = wrap_pi(math.atan2(ty - y, tx - x) - yaw)
        v, w = 0.07, clamp(2.0 * err, -0.7, 0.7)
        return self._camera_correct(v, w)

    def _rejoin_road(self, x: float, y: float, yaw: float) -> tuple[float, float]:
        """After leaving the bay, pass the last block and center on the lane."""
        # Near the west corner one lane edge leaves the ROI, so lane_ok drops.
        # The remaining center estimate is still usable for a short correction.
        seen = self._vout.debug_center_x is not None and abs(float(self._vout.lane_error)) < 0.60
        centered = seen and abs(float(self._vout.lane_error)) < 0.10
        if centered:
            self._park_rejoin_votes = getattr(self, '_park_rejoin_votes', 0) + 1
        else:
            self._park_rejoin_votes = 0
        facing_west = abs(wrap_pi(yaw - math.pi)) < 0.20
        marker = self._marker_obs() if facing_west else None
        front = float(self._lidar.front_min)
        free = self._lidar.free_side
        # A block still ahead hides the lane and sits on one side of the road.
        # Once that block is behind the car, the west straight is clear and the
        # rejoin can hand off even if the camera has not centered yet.
        block_ahead = front < 0.90 or self._rejoin_free is not None
        centered_ready = self._park_rejoin_votes >= 4
        road_clear = facing_west and not block_ahead and front >= 0.90
        if facing_west and (centered_ready or road_clear):
            # Reverse slip leaves y short of the road. The parking road center is
            # a known place, so put the pose back on it before the path follower
            # takes over. A short y sends the follower onto the west descent.
            yaw_now = yaw if self._imu_yaw is None else self._imu_yaw
            x_fix = x
            marker_fwd = None if marker is None else marker[0]
            if marker is not None and self._park_free is not None:
                occupied = 'left' if self._park_free == 'right' else 'right'
                # Facing west, forward points toward decreasing x.
                x_fix = PARK_BAY_X[occupied] + marker[0]
            self._pose = (x_fix, PARK_ROAD_Y, yaw_now)
            self._park_done = True
            self._path.reset_near(x_fix, PARK_ROAD_Y)
            self.get_logger().info(
                f'TRIAL parking DONE rejoin seen={seen} '
                f'err={float(self._vout.lane_error):.2f} '
                f'marker_fwd={marker_fwd} x={x_fix:.3f}'
            )
            return 0.0, 0.0
        near_west = abs(wrap_pi(yaw - math.pi)) < 0.70
        # The block hides both lane edges, so the camera cannot steer. Move
        # toward the open side of the block until the lane center returns.
        # Facing west, free right is north and free left is south. Keep this
        # arc while the heading is still near west; the open-side turn itself
        # leaves the narrow west window.
        if near_west and not seen and front < 0.80 and (free is not None or self._rejoin_free is not None):
            if self._rejoin_free is None:
                self._rejoin_free = free
            w = -0.38 if self._rejoin_free == 'right' else 0.38
            if front < 0.26:
                return -0.04, 0.0
            return 0.035, w
        if not facing_west:
            return 0.05, clamp(1.2 * wrap_pi(math.pi - yaw), -0.40, 0.40)
        if front < 0.30:
            return -0.04, 0.0
        # Steer from the camera only. The path follower still has the slipped parking pose.
        if seen:
            err = float(self._vout.lane_error)
            kp = float(self.get_parameter('lane_kp').value)
            return 0.05, clamp(-1.6 * kp * err - 0.4 * wrap_pi(yaw - math.pi), -0.50, 0.50)
        return 0.04, clamp(1.2 * wrap_pi(math.pi - yaw), -0.40, 0.40)

    def _rear_min(self) -> Optional[float]:
        """Nearest return behind the car. Laser angle 0 points backward."""
        if self._scan is None:
            return None
        best = None
        angle_min = float(self._scan.angle_min)
        inc = float(self._scan.angle_increment)
        for i, r in enumerate(self._scan.ranges):
            if r is None or not math.isfinite(r) or r < 0.06 or r > 2.5:
                continue
            if abs(angle_min + i * inc) < 0.40:
                best = float(r) if best is None else min(best, float(r))
        return best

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
            self._parking_closed()
            and 0.62 < y < 1.12
            and x < 1.40
            and self._lap_progress > 280
        )

    def _barrier(self, x: float, y: float, yaw: float) -> tuple[float, float]:
        closed = _boom_closed(self._image)
        if self._barrier_phase == 'approach':
            # Wheel travel drifts after parking, so the axle pose is not the stop.
            # The painted line drops toward the bumper as the car closes. Front
            # lidar is not that distance: beside the gate it reads nearer, then farther.
            row = self._vout.stop_line_row
            if row is not None:
                self._barrier_line = True
                self._barrier_line_row = max(self._barrier_line_row, int(row))
            stop_row = int(self._barrier_stop_row)
            line_at_bumper = row is not None and row >= stop_row
            # The bar leaves the frame just before the bumper reaches it.
            line_passed = row is None and self._barrier_line_row >= stop_row - 30
            boom_close = self._lidar.front_min < 0.42
            if (
                self._barrier_line
                and not line_at_bumper
                and not line_passed
                and not boom_close
            ):
                v, w = self._follow(0.05)
                return self._camera_correct(v, w)
            if self._barrier_line or boom_close:
                # The stop line is a known place on the barrier lane. Reset the
                # drifted pose so the turn onto the finish straight stays on the road.
                self._pose = (BARRIER_STOP_AXLE_X, 0.86, math.pi)
                self._path.reset_near(BARRIER_STOP_AXLE_X, 0.86)
                self._barrier_phase = 'wait'
                self.get_logger().info(
                    f'TRIAL barrier STOP axle_x={x:.3f} closed={closed} '
                    f'line={row} front={self._lidar.front_min:.2f}'
                )
                return 0.0, 0.0
            v, w = self._follow(0.08)
            return self._camera_correct(v, w)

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
        'roi_top_frac': 0.44,
        'roi_bottom_frac': 0.76,
        'zone_top_frac': 0.42,
        'zone_bottom_frac': 0.95,
        'lane_rows': 12,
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
