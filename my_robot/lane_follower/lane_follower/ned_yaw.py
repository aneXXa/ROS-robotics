"""NED IMU yaw for the AutoRace mission. No ROS imports."""

from __future__ import annotations

import math
from typing import Tuple

from lane_follower.geom import wrap_pi

NED_FRAME = 'base_link_ned'
AP_IMU_TOPIC = '/ap/imu/experimental/data'
MISSION_IMU_TOPIC = '/imu'

Quat = Tuple[float, float, float, float]  # x, y, z, w


def planar_yaw(x: float, y: float, z: float, w: float) -> float:
    """Yaw already used by the mission, from a ROS ENU quaternion."""
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny, cosy)


def mission_yaw_from_ap_ned(x: float, y: float, z: float, w: float) -> float:
    """Planar yaw for the mission from one base_link_ned IMU orientation.

    ArduPilot stores the attitude as (w, x, y, z). The DDS IMU publisher writes
    those four numbers into the ROS fields x, y, z, w, and the attitude itself
    is NED: yaw 0 faces north and increases clockwise. The mission yaw is 0
    along +x and increases counterclockwise, so mission yaw = pi/2 - ned yaw.
    """
    qw, qx, qy, qz = float(x), float(y), float(z), float(w)
    ned_yaw = math.atan2(
        2.0 * (qw * qz + qx * qy),
        1.0 - 2.0 * (qy * qy + qz * qz),
    )
    return wrap_pi(0.5 * math.pi - ned_yaw)


def yaw_to_quat(yaw: float) -> Quat:
    half = 0.5 * float(yaw)
    return (0.0, 0.0, math.sin(half), math.cos(half))


def mission_yaw_from_imu(
    frame_id: str,
    x: float,
    y: float,
    z: float,
    w: float,
) -> float:
    """Use the NED conversion only for the robot frame. Other frames stay ROS yaw."""
    if frame_id == NED_FRAME:
        return mission_yaw_from_ap_ned(x, y, z, w)
    return planar_yaw(float(x), float(y), float(z), float(w))
