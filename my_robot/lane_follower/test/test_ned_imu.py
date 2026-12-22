import math

from lane_follower.ned_yaw import (
    mission_yaw_from_ap_ned,
    mission_yaw_from_imu,
    planar_yaw,
    yaw_to_quat,
)


# Stopped robot sample from /ap/imu/experimental/data, frame base_link_ned.
SAMPLE = (
    -0.5164406299591064,
    -0.007614782080054283,
    -0.0012999391183257103,
    -0.8562881946563721,
)


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _ned_yaw(x: float, y: float, z: float, w: float) -> float:
    # Recover ArduPilot (w, x, y, z) from the published ROS fields.
    qw, qx, qy, qz = x, y, z, w
    return math.atan2(
        2.0 * (qw * qz + qx * qy),
        1.0 - 2.0 * (qy * qy + qz * qz),
    )


def _publish_ned_yaw(yaw: float) -> tuple[float, float, float, float]:
    """Level NED yaw, stored the way the robot IMU publisher writes the fields."""
    half = 0.5 * yaw
    # ArduPilot (w, x, y, z) written into ROS (x, y, z, w).
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def test_plain_remap_reads_near_zero():
    yaw = planar_yaw(*SAMPLE)
    assert abs(math.degrees(yaw) - 0.578) < 0.01


def test_stopped_sample_mission_yaw():
    ned = _ned_yaw(*SAMPLE)
    yaw = mission_yaw_from_ap_ned(*SAMPLE)
    assert abs(math.degrees(ned) - 117.807) < 0.01
    assert abs(yaw - _wrap(0.5 * math.pi - ned)) < 1e-9
    assert abs(math.degrees(yaw) - (-27.807)) < 0.01


def _rotate_published_sample(sample, delta_ned: float) -> tuple[float, float, float, float]:
    """Add a NED yaw to the recovered sample and write the robot field order again."""
    qw, qx, qy, qz = sample
    half = 0.5 * delta_ned
    cw, cz = math.cos(half), math.sin(half)
    # Left-multiply by a yaw about down: (cw, 0, 0, cz) * (qw, qx, qy, qz).
    rw = cw * qw - cz * qz
    rx = cw * qx - cz * qy
    ry = cw * qy + cz * qx
    rz = cw * qz + cz * qw
    return (rw, rx, ry, rz)


def test_rotated_sample_turns_the_other_way():
    # A further +30 deg of NED yaw is a right turn. Mission yaw decreases.
    turned = _rotate_published_sample(SAMPLE, math.radians(30.0))
    base_yaw = mission_yaw_from_ap_ned(*SAMPLE)
    turned_yaw = mission_yaw_from_ap_ned(*turned)
    assert abs(_wrap(turned_yaw - base_yaw) - math.radians(-30.0)) < 1e-6


def test_east_heading_is_mission_yaw_zero():
    yaw = mission_yaw_from_ap_ned(*_publish_ned_yaw(0.5 * math.pi))
    assert abs(yaw) < 1e-9


def test_sim_frame_keeps_ros_yaw():
    quat = yaw_to_quat(0.40)
    assert abs(mission_yaw_from_imu('imu_link', *quat) - 0.40) < 1e-9
    # The same numbers in the robot frame are not read as that ROS yaw.
    assert abs(mission_yaw_from_imu('base_link_ned', *quat) - 0.40) > 0.2
