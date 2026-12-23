"""TEST ONLY harness for the Gazebo delta check.

This node is not the final speed block and not the final drive/PID block.
It publishes /c_section from a known section or from Gazebo pose, and it turns
/delta/angular_error into a temporary TwistStamped command so the car can move.
"""

from __future__ import annotations

import math
import subprocess
from typing import Optional

import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float32, Int32

from autorace_delta.parking import (
    ALIGNED,
    BAY_CHOSEN,
    EXIT,
    HOLD,
    LOOK,
    NOT_PARKING,
    REJOIN,
    TURN_IN,
)

# Positive angular error means turn left, so temporary yaw rate uses +kp * error.
STEER_KP = 0.85
CRUISE = 0.10
SLOW = 0.07
REVERSE = -0.06


def section_from_world(x: float, y: float) -> int:
    """Rough AutoRace section from Gazebo world pose. Test-only."""
    # Spawn is (-1.42, -1.74). North road is about y=1.72.
    # Flags: 6 BRICKS, 7 FREE_MOVE, 8 PARKING. Parking is never inferred from pose.
    if y > 1.45 and -1.35 < x < 0.45:
        return 6  # BRICKS
    if y > 1.45 and x <= -1.35:
        return 7  # FREE_MOVE after the blocks
    if y > 1.45:
        return 5
    if x > 1.70 and -1.40 < y < 1.40:
        return 4  # BUMPY_ROAD
    if x < -0.20 and -1.20 < y < 0.40:
        return 10  # DOOR
    if y < -1.40 and x > 0.90:
        return 2  # BREAK
    if y < -1.40:
        return 3
    return 9


class TestOnlyHarness(Node):
    def __init__(self) -> None:
        super().__init__('test_only_harness')
        self.declare_parameter('section_mode', 'track')
        self.declare_parameter('force_section', -1)
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self._mode = str(self.get_parameter('section_mode').value)
        self._force = int(self.get_parameter('force_section').value)
        self._error = 0.0
        self._park = NOT_PARKING
        self._pose: Optional[tuple[float, float, float]] = None
        self._have_error = False

        self._pub_section = self.create_publisher(Int32, '/c_section', 10)
        self._pub_cmd = self.create_publisher(
            TwistStamped, str(self.get_parameter('cmd_vel_topic').value), 10
        )
        self.create_subscription(Float32, '/delta/angular_error', self._on_error, 10)
        self.create_subscription(Int32, '/delta/parking_status', self._on_park, 10)
        self.create_subscription(Odometry, '/odom', self._on_odom, 10)
        self.create_timer(0.05, self._tick)
        self.get_logger().warning(
            'TEST ONLY harness is running. It is not the final speed or drive block.'
        )

    def _on_error(self, msg: Float32) -> None:
        self._error = float(msg.data)
        self._have_error = True

    def _on_park(self, msg: Int32) -> None:
        self._park = int(msg.data)

    def _on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * q.w * q.z, 1.0 - 2.0 * q.z * q.z)
        # Odom origin is the spawn pose. Convert back to world for section labels.
        self._pose = (
            float(msg.pose.pose.position.x) - 1.42,
            float(msg.pose.pose.position.y) - 1.74,
            yaw,
        )

    def _gz_pose(self) -> Optional[tuple[float, float, float]]:
        try:
            res = subprocess.run(
                ['gz', 'model', '-m', 'robocar', '-p'],
                check=False, capture_output=True, text=True, timeout=1.0,
            )
        except Exception:  # noqa: BLE001
            return None
        # Fallback: odom is enough for the harness. Pose parsing is optional.
        _ = res
        return self._pose

    def _section(self) -> int:
        if self._force >= 0:
            return self._force
        if self._mode == 'parking':
            return 8
        if self._mode == 'bricks':
            return 6
        if self._mode == 'free':
            return 3
        if self._mode == 'free_after_bricks':
            return 7
        pose = self._gz_pose()
        if pose is None:
            return 3
        # Track mode keeps the pose flag. It does not turn BRICKS into PARKING.
        return section_from_world(pose[0], pose[1])

    def _tick(self) -> None:
        section = self._section()
        msg = Int32()
        msg.data = int(section)
        self._pub_section.publish(msg)

        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = 'base_link'
        if not self._have_error or section == 0:
            self._pub_cmd.publish(cmd)
            return

        v = CRUISE
        if section in (2, 4, 6, 8, 10):
            v = SLOW
        if section == 8:
            # LOOK and the turn back need a stop so the bay view is taken in place.
            # TURN_IN also stops: a forward arc from the road leaves the track.
            # REJOIN only turns. Driving forward here sent the car back into a bay.
            if self._park in (LOOK, BAY_CHOSEN, ALIGNED, TURN_IN, HOLD, REJOIN):
                v = 0.0
            elif self._park == EXIT:
                v = REVERSE
        w = STEER_KP * self._error
        w = max(-1.10, min(1.10, w))
        cmd.twist.linear.x = float(v)
        cmd.twist.angular.z = float(w)
        self._pub_cmd.publish(cmd)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TestOnlyHarness()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        stop = TwistStamped()
        stop.header.frame_id = 'base_link'
        node._pub_cmd.publish(stop)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
