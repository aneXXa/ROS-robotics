"""Publish /imu from the robot NED IMU. The conversion lives in ned_yaw."""

from __future__ import annotations

from typing import Optional

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

from lane_follower.geom import wrap_pi
from lane_follower.ned_yaw import (
    AP_IMU_TOPIC,
    MISSION_IMU_TOPIC,
    NED_FRAME,
    mission_yaw_from_ap_ned,
    yaw_to_quat,
)


class NedImuRelay(Node):
    """Publish /imu from the robot NED IMU. Simulation keeps its own /imu."""

    def __init__(self) -> None:
        super().__init__('ned_imu')
        self._heading0: Optional[float] = None
        self._pub = self.create_publisher(Imu, MISSION_IMU_TOPIC, qos_profile_sensor_data)
        self.create_subscription(Imu, AP_IMU_TOPIC, self._on_imu, qos_profile_sensor_data)
        self.get_logger().info(
            f'ned_imu: {AP_IMU_TOPIC} ({NED_FRAME}) -> {MISSION_IMU_TOPIC}'
        )

    def _on_imu(self, msg: Imu) -> None:
        if float(msg.orientation_covariance[0]) < 0.0:
            return
        q = msg.orientation
        yaw = mission_yaw_from_ap_ned(float(q.x), float(q.y), float(q.z), float(q.w))
        # The mission treats the placed start heading as yaw 0.
        if self._heading0 is None:
            self._heading0 = yaw
            self.get_logger().info(
                f'ned_imu: start heading {yaw:.3f} rad mapped to yaw 0'
            )
        yaw = wrap_pi(yaw - self._heading0)
        out = Imu()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = 'base_link'
        qx, qy, qz, qw = yaw_to_quat(yaw)
        out.orientation.x = qx
        out.orientation.y = qy
        out.orientation.z = qz
        out.orientation.w = qw
        out.orientation_covariance[0] = 0.0
        out.angular_velocity = msg.angular_velocity
        out.linear_acceleration = msg.linear_acceleration
        self._pub.publish(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = NedImuRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
