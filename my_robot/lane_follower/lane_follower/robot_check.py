#!/usr/bin/env python3
"""Standalone robot check. Not part of the AutoRace mission pipeline."""

from __future__ import annotations

import math
from typing import Optional

import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

from lane_follower.geom import clamp, wrap_pi, yaw_from_quat
from lane_follower.ned_yaw import mission_yaw_from_imu

STRAIGHT_S = 30.0
DRIVE_SPEED = 0.08
TURN_SPEED = 0.40
TURN_TOL = 0.08
RIGHT_ANGLE = -math.pi / 2.0
LEFT_ANGLE = math.pi / 2.0
AROUND_ANGLE = math.pi


class RobotCheck(Node):
    def __init__(self) -> None:
        super().__init__('robot_check')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('publish_rate_hz', 20.0)
        self.declare_parameter('straight_s', STRAIGHT_S)
        self.declare_parameter('drive_speed', DRIVE_SPEED)
        self._yaw: Optional[float] = None
        self._phase = 'wait'
        self._phase_t: Optional[float] = None
        self._turn_target: Optional[float] = None
        cmd_t = str(self.get_parameter('cmd_vel_topic').value)
        self._pub = self.create_publisher(TwistStamped, cmd_t, 10)
        self.create_subscription(Imu, '/imu', self._on_imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self._on_odom, 10)
        rate = float(self.get_parameter('publish_rate_hz').value)
        self.create_timer(1.0 / max(rate, 1.0), self._on_timer)
        self.get_logger().info(
            'robot_check: straight 30 s, turn right, turn left, turn around, drive back'
        )

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_imu(self, msg: Imu) -> None:
        q = msg.orientation
        # Simulation /imu stays the ROS yaw. base_link_ned is converted first.
        self._yaw = mission_yaw_from_imu(
            str(msg.header.frame_id),
            float(q.x),
            float(q.y),
            float(q.z),
            float(q.w),
        )

    def _on_odom(self, msg: Odometry) -> None:
        if self._yaw is not None:
            return
        q = msg.pose.pose.orientation
        self._yaw = yaw_from_quat(float(q.z), float(q.w))

    def _pub_cmd(self, v: float, w: float) -> None:
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x = float(clamp(v, -0.22, 0.32))
        msg.twist.angular.z = float(clamp(w, -1.15, 1.15))
        self._pub.publish(msg)

    def _begin(self, phase: str) -> None:
        self._phase = phase
        self._phase_t = self._now()
        self._turn_target = None
        self.get_logger().info(f'CHECK {phase}')

    def _start_turn(self, phase: str, delta: float) -> None:
        assert self._yaw is not None
        self._phase = phase
        self._phase_t = self._now()
        self._turn_target = wrap_pi(self._yaw + delta)
        self.get_logger().info(f'CHECK {phase}')

    def _turn_step(self) -> tuple[float, float]:
        assert self._yaw is not None and self._turn_target is not None
        err = wrap_pi(self._turn_target - self._yaw)
        if abs(err) <= TURN_TOL:
            return 0.0, 0.0
        return 0.0, clamp(1.4 * err, -TURN_SPEED, TURN_SPEED)

    def _on_timer(self) -> None:
        if self._yaw is None:
            self._pub_cmd(0.0, 0.0)
            return
        if self._phase == 'wait':
            self._begin('straight')
            return
        if self._phase == 'done':
            self._pub_cmd(0.0, 0.0)
            return

        straight_s = float(self.get_parameter('straight_s').value)
        speed = float(self.get_parameter('drive_speed').value)
        elapsed = 0.0 if self._phase_t is None else self._now() - self._phase_t

        if self._phase == 'straight':
            if elapsed >= straight_s:
                self._start_turn('turn_right', RIGHT_ANGLE)
                self._pub_cmd(0.0, 0.0)
                return
            self._pub_cmd(speed, 0.0)
            return
        if self._phase == 'turn_right':
            v, w = self._turn_step()
            if v == 0.0 and w == 0.0:
                self._start_turn('turn_left', LEFT_ANGLE)
                self._pub_cmd(0.0, 0.0)
                return
            self._pub_cmd(v, w)
            return
        if self._phase == 'turn_left':
            v, w = self._turn_step()
            if v == 0.0 and w == 0.0:
                self._start_turn('turn_around', AROUND_ANGLE)
                self._pub_cmd(0.0, 0.0)
                return
            self._pub_cmd(v, w)
            return
        if self._phase == 'turn_around':
            v, w = self._turn_step()
            if v == 0.0 and w == 0.0:
                self._begin('drive_back')
                self._pub_cmd(0.0, 0.0)
                return
            self._pub_cmd(v, w)
            return
        if self._phase == 'drive_back':
            if elapsed >= straight_s:
                self._phase = 'done'
                self.get_logger().info('CHECK DONE')
                self._pub_cmd(0.0, 0.0)
                return
            self._pub_cmd(speed, 0.0)
            return
        self._pub_cmd(0.0, 0.0)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = RobotCheck()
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
