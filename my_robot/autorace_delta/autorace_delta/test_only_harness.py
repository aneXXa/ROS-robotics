"""TEST ONLY harness for the Gazebo delta check.

This node is not the final speed block and not the final drive/PID block.
It publishes /c_section from a known section or from Gazebo pose, and it turns
/delta/angular_error into a temporary TwistStamped command so the car can move.
"""

from __future__ import annotations

import math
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
    """AutoRace section from Gazebo world pose. Test-only.

    Numbers match the delta yaml: 1 SPEED_UP, 2 BREAK, 4 BUMPY_ROAD,
    6 BRICKS, 8 PARKING, 10 DOOR. A straight trial stays on its own flag
    until the pose leaves that trial. The following FREE_MOVE is the passed
    flag. Parking is published only after BRICKS.
    """
    # Spawn is (-1.42, -1.74). South road y≈-1.74. East road x≈2.10.
    # North road y≈1.72. Barrier straight y≈-0.88.
    # Brake paint is world x [1.12, 1.48]. The south-east corner starts near x=1.58.
    if y < -1.45 and x < 1.08:
        return 1  # SPEED_UP
    if y < -1.45 and x < 1.56:
        return 2  # BREAK, ends before the corner
    if y < -1.12 and x >= 1.56:
        return 3  # FREE_MOVE: BREAK passed, corner may start
    # East straight, including both bumps, before the north-east corner.
    # Keep the bumpy straight on flag 4 until the north end of that road.
    # A small westward drift used to drop the flag to 9 while the trial
    # was still underway, and the later corner then started early.
    if x > 1.60 and -1.12 <= y < 1.05:
        return 4  # BUMPY_ROAD
    # North-east corner and the zigzag, before the construction blocks.
    if y >= 1.05 and x > 0.20:
        return 5  # FREE_MOVE after the bumps, including the north-east corner
    # Construction blocks sit on the north road. Travel is west.
    if y > 1.40 and -1.55 < x <= 0.20:
        return 6  # BRICKS
    if y > 1.40 and -1.85 < x <= -1.55:
        return 7  # FREE_MOVE after the blocks
    if y > 1.20 and x <= -1.85:
        return 8  # PARKING, after BRICKS and flag 7
    # Barrier straight, after the west-side turn.
    if -1.20 < y < -0.50 and -1.70 < x < 0.85:
        return 10  # DOOR
    if y < -1.20 and x < -0.30:
        return 11  # FREE_MOVE after the door, back to the start road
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
        self._gz_node = None
        # Odometry does not reset when Gazebo moves the model. Section labels
        # use the world pose so a restarted trial still matches the track.
        try:
            from gz.msgs.pose_v_pb2 import Pose_V
            from gz.transport import Node as GzNode
            self._gz_node = GzNode()
            self._gz_node.subscribe(
                Pose_V, '/world/autorace_2026/dynamic_pose/info', self._on_gz_pose
            )
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning(f'Gazebo pose unavailable, using odometry: {exc}')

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

    def _on_gz_pose(self, msg) -> None:
        for pose in msg.pose:
            if pose.name != 'robocar':
                continue
            qz = float(pose.orientation.z)
            qw = float(pose.orientation.w)
            yaw = math.atan2(2.0 * qw * qz, 1.0 - 2.0 * qz * qz)
            self._pose = (float(pose.position.x), float(pose.position.y), yaw)
            return

    def _on_odom(self, msg: Odometry) -> None:
        if self._gz_node is not None and self._pose is not None:
            return
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * q.w * q.z, 1.0 - 2.0 * q.z * q.z)
        # Fallback only. Odom origin is the spawn pose.
        self._pose = (
            float(msg.pose.pose.position.x) - 1.42,
            float(msg.pose.pose.position.y) - 1.74,
            yaw,
        )

    def _gz_pose(self) -> Optional[tuple[float, float, float]]:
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
            return 0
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
