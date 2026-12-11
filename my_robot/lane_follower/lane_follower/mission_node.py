#!/usr/bin/env python3
"""Full AutoRace 2026 mission: center-lane drive + exclusive stations 1–7."""

from __future__ import annotations

from typing import List, Optional

import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu, LaserScan

from lane_follower.geom import (
    Cmd,
    Pose,
    clamp,
    quat_roll,
    yaw_from_quat,
)
from lane_follower.lidar import LidarOut, analyze_scan
from lane_follower.stations import (
    AccelBrake,
    Barrier,
    BumpsZigzag,
    Construction,
    Ctx,
    Finish,
    Parking,
    Station,
    Status,
    TrafficLight,
)
from lane_follower.vision import Vision, VisionOut


class MissionNode(Node):
    def __init__(self) -> None:
        super().__init__('lane_follower')
        self._declare()
        self._load()

        self._bridge = CvBridge()
        self._vision = Vision(self._vis)
        self._pose: Optional[Pose] = None
        self._vout = VisionOut(0.0, False, 0.0, 0.0, False, None, False, None)
        self._lout = LidarOut(99.0, 99.0, 99.0, None, None, None, 99.0)
        self._roll = 0.0
        self._have_img = False
        self._last_img = self.get_clock().now()
        self._ema_err = 0.0
        self._last_w = 0.0

        # Exclusive queue — only the head station may command while RUNNING.
        self._queue: List[Station] = [
            TrafficLight(votes=self._green_votes, auto_s=self._auto_start),
            AccelBrake(accel_v=self._accel_v, creep_v=self._creep_v,
                       stop_x=self._brake_stop_x, hold_s=self._brake_hold),
            BumpsZigzag(bump_v=self._bump_v, zig_v=self._zig_v),
            Construction(cruise=self._cruise, pass_v=self._pass_v),
            Parking(hold_s=self._park_hold),
            Barrier(approach_v=self._barrier_v),
            Finish(),
        ]
        self._active: Optional[Station] = None
        self._started = False

        cmd_t = str(self.get_parameter('cmd_vel_topic').value)
        img_t = str(self.get_parameter('image_topic').value)
        self._frame = str(self.get_parameter('frame_id').value)
        self._pub = self.create_publisher(TwistStamped, cmd_t, 10)
        self.create_subscription(Image, img_t, self._on_image, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self._on_odom, 10)
        self.create_subscription(LaserScan, '/scan', self._on_scan, qos_profile_sensor_data)
        self.create_subscription(Imu, '/imu', self._on_imu, qos_profile_sensor_data)

        rate = float(self.get_parameter('publish_rate_hz').value)
        self.create_timer(1.0 / max(rate, 1.0), self._on_timer)
        self.get_logger().info(
            'mission: light → accel/brake → bumps/zigzag → construction → '
            'parking → barrier → finish (center-lane between/inside)'
        )

    def _declare(self) -> None:
        d = {
            'image_topic': '/camera/image_raw',
            'cmd_vel_topic': '/cmd_vel',
            'frame_id': 'base_link',
            'publish_rate_hz': 20.0,
            'image_timeout_s': 1.5,
            'cruise_speed': 0.14,
            'max_w': 1.15,
            'lane_kp': 1.35,
            'lane_kd': 0.12,
            'lane_ema': 0.35,
            'w_slew': 0.08,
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
            'green_votes': 3,
            'auto_start_s': 8.0,
            'accel_speed': 0.30,
            'creep_speed': 0.08,
            'brake_stop_axle_x': 2.794,
            'brake_hold_s': 1.05,
            'bump_speed': 0.08,
            'zigzag_speed': 0.11,
            'construction_speed': 0.12,
            'construction_pass_speed': 0.10,
            'parking_hold_s': 2.05,
            'barrier_approach_speed': 0.09,
        }
        for k, v in d.items():
            self.declare_parameter(k, v)

    def _load(self) -> None:
        g = self.get_parameter
        vis_keys = [
            'target_x_frac', 'roi_top_frac', 'roi_bottom_frac',
            'zone_top_frac', 'zone_bottom_frac', 'lane_rows',
            'default_half_width_px', 'stop_line_ratio',
            'white_h_low', 'white_h_high', 'white_s_low', 'white_s_high',
            'white_v_low', 'white_v_high',
            'yellow_h_low', 'yellow_h_high', 'yellow_s_low', 'yellow_s_high',
            'yellow_v_low', 'yellow_v_high',
            'green_h_low', 'green_h_high', 'green_s_low', 'green_s_high',
            'green_v_low', 'green_v_high',
            'brake_h_low', 'brake_h_high', 'brake_s_low', 'brake_s_high',
            'brake_v_low', 'brake_v_high',
        ]
        self._vis = {k: g(k).value for k in vis_keys}
        self._img_timeout = float(g('image_timeout_s').value)
        self._cruise = float(g('cruise_speed').value)
        self._max_w = float(g('max_w').value)
        self._kp = float(g('lane_kp').value)
        self._kd = float(g('lane_kd').value)
        self._ema = float(g('lane_ema').value)
        self._slew = float(g('w_slew').value)
        self._green_votes = int(g('green_votes').value)
        self._auto_start = float(g('auto_start_s').value)
        self._accel_v = float(g('accel_speed').value)
        self._creep_v = float(g('creep_speed').value)
        self._brake_stop_x = float(g('brake_stop_axle_x').value)
        self._brake_hold = float(g('brake_hold_s').value)
        self._bump_v = float(g('bump_speed').value)
        self._zig_v = float(g('zigzag_speed').value)
        self._pass_v = float(g('construction_pass_speed').value)
        self._park_hold = float(g('parking_hold_s').value)
        self._barrier_v = float(g('barrier_approach_speed').value)

    def _now(self):
        return self.get_clock().now()

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self._pose = (float(p.x), float(p.y), yaw_from_quat(float(q.z), float(q.w)))

    def _on_imu(self, msg: Imu) -> None:
        q = msg.orientation
        self._roll = quat_roll(float(q.x), float(q.y), float(q.z), float(q.w))

    def _on_scan(self, msg: LaserScan) -> None:
        self._lout = analyze_scan(
            msg.ranges, float(msg.angle_min), float(msg.angle_increment),
        )

    def _on_image(self, msg: Image) -> None:
        try:
            bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning(f'cv_bridge: {exc}')
            return
        self._have_img = True
        self._last_img = self._now()
        self._vout = self._vision.process(bgr)

    def _lane_cmd(self) -> Cmd:
        """Center-of-lane PD. err>0 → center right of target → turn right (−w)."""
        err = self._vout.lane_error
        self._ema_err = (1.0 - self._ema) * self._ema_err + self._ema * err
        deriv = err - self._ema_err
        w_raw = -self._kp * self._ema_err - self._kd * deriv
        w_raw = clamp(w_raw, -self._max_w, self._max_w)
        # Slew-limit to kill weave
        dw = clamp(w_raw - self._last_w, -self._slew, self._slew)
        w = self._last_w + dw
        self._last_w = w
        if not self._vout.lane_ok:
            return (0.06, clamp(w * 0.3, -0.35, 0.35))
        # Slow in curves (high |w|)
        v = self._cruise * (1.0 - 0.45 * min(1.0, abs(w) / max(self._max_w, 0.1)))
        return (max(0.06, v), w)

    def _pub_cmd(self, v: float, w: float) -> None:
        msg = TwistStamped()
        msg.header.stamp = self._now().to_msg()
        msg.header.frame_id = self._frame
        msg.twist.linear.x = float(clamp(v, -0.35, 0.40))
        msg.twist.angular.z = float(clamp(w, -1.25, 1.25))
        self._pub.publish(msg)

    def _ctx(self) -> Ctx:
        return Ctx(
            now=self._now().nanoseconds * 1e-9,
            pose=self._pose,
            vision=self._vout,
            lidar=self._lout,
            roll=self._roll,
            lane_cmd=self._lane_cmd(),
        )

    def _activate(self) -> None:
        if not self._queue:
            self._active = None
            self.get_logger().info('MISSION COMPLETE')
            return
        self._active = self._queue.pop(0)
        self._active.start(self._ctx())
        self.get_logger().info(f'ACTIVATE {self._active.name}')

    def _on_timer(self) -> None:
        if not self._have_img:
            return
        if (self._now() - self._last_img).nanoseconds * 1e-9 > self._img_timeout:
            self._pub_cmd(0.0, 0.0)
            return
        if not self._started:
            self._started = True
            self._activate()
        if self._active is None:
            self._pub_cmd(0.0, 0.0)
            return

        # Exclusive: only the active station publishes.
        cmd, st = self._active.tick(self._ctx())
        self._pub_cmd(cmd[0], cmd[1])
        if st == Status.DONE:
            pose = self._pose
            extra = ''
            if pose and self._active.name == 'accel_brake':
                extra = f' axle_x={pose[0]:.3f} zone=[2.54,2.90]'
            self.get_logger().info(f'DONE {self._active.name}{extra}')
            self._activate()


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
