"""Delta node: line following and steering. Publishes angular error only."""

from __future__ import annotations

from typing import Optional

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, Imu, LaserScan
from std_msgs.msg import Float32, Int8, Int32, String

from autorace_delta.debug_draw import compare_image, lidar_image, overlay_image, stages_image
from autorace_delta.lane_steer import LaneSteer
from autorace_delta.lidar import LidarSituation, analyze_scan
from autorace_delta.parking import APPROACH, DONE, NOT_PARKING, SEEK, ParkingManeuver
from autorace_delta.turn import LINE, TurnController, yaw_from_quat
from autorace_delta.vision import DeltaVision, VisionDebug

# C_Section flags. Values are sequential: BRICKS, then FREE_MOVE, then PARKING.
AWAITING_START = 0
SPEED_UP = 1
BREAK = 2
FREE_MOVE = (3, 5, 7, 9, 11)
BUMPY_ROAD = 4
BRICKS = 6
PARKING = 8
DOOR = 10
FINISH = 12

PARAM_DEFAULTS = {
    'image_topic': '/camera/image_raw',
    'scan_topic': '/scan',
    'odom_topic': '/odom',
    'imu_topic': '/imu',
    'c_section_topic': '/c_section',
    'c_section_type': 'int32',
    'angular_error_topic': '/delta/angular_error',
    'parking_status_topic': '/delta/parking_status',
    'debug_overlay_topic': '/delta/debug/overlay',
    'debug_stages_topic': '/delta/debug/stages',
    'debug_compare_topic': '/delta/debug/compare',
    'debug_lidar_topic': '/delta/debug/lidar',
    'debug_status_topic': '/delta/debug/status',
    'vision_profile': 'sim',
    'error_sign': 1.0,
    'error_scale': 1.0,
    'error_limit': 1.0,
    'heading_gain': 0.55,
    'lateral_gain': 0.90,
    'slope_norm': 1.20,
    'lateral_norm_px': 80.0,
    'center_heading_norm_px': 40.0,
    'ema_alpha': 0.45,
    'error_slew': 0.12,
    'lost_hold_frames': 4,
    'crop_top_frac': 0.46,
    'crop_bottom_frac': 0.70,
    'crop_open_frac': 0.58,
    'crop_left_frac': 0.00,
    'crop_far_left_frac': 0.27,
    'crop_right_frac': 1.00,
    'crop_far_right_frac': 0.74,
    'roi_top_frac': 0.46,
    'roi_bottom_frac': 0.70,
    'lane_rows': 48,
    'near_row_frac': 0.62,
    'max_line_width_px': 36,
    'min_line_width_px': 3,
    'road_dark_v': 130,
    'min_fit_points': 3,
    'ref_white_x0': -281.4,
    'ref_white_slope': 3.039,
    'ref_yellow_x0': 941.0,
    'ref_yellow_slope': -3.139,
    'straight_slope_tol': 0.85,
    'white_h_low': 0,
    'white_h_high': 179,
    'white_s_low': 0,
    'white_s_high': 55,
    'white_v_low': 210,
    'white_v_high': 255,
    'yellow_h_low': 15,
    'yellow_h_high': 40,
    'yellow_s_low': 80,
    'yellow_s_high': 255,
    'yellow_v_low': 140,
    'yellow_v_high': 255,
    'horiz_bar_width_frac': 0.28,
    'stop_bar_open_px': 28,
    'horiz_close_px': 11,
    'horiz_bar_max_height_px': 26,
    'horiz_bar_aspect': 3.0,
    'horiz_run_min_px': 32,
    'horiz_bar_dilate_px': 3,
    'edge_track_jump_px': 22.0,
    'curve_travel_px': 18.0,
    'curve_turn_norm_px': 46.0,
    'curve_turn_gain': 0.85,
    'curve_hold_gain': 0.40,
    'turn_enter_px': 16.0,
    'turn_straight_px': 10.0,
    'turn_enter_frames': 3,
    'turn_exit_frames': 4,
    'turn_hold_error': 0.42,
    'turn_white_gain': 0.55,
    'turn_bend_norm_px': 40.0,
    'zigzag_bend_gain': 0.55,
    'zigzag_abort_deg': 55.0,
    'lane_min_pixels': 30,
    'lane_half_frac': 0.28,
    'turn_near_slope': 0.75,
    'turn_near_straight': 0.22,
    'bricks_front_m': 0.88,
    'bricks_bias': 0.42,
    'bricks_keep_line': 0.70,
    'park_look_split_px': 320.0,
    'park_side_m': 1.15,
    'park_marker_left_min': 0.55,
    'park_marker_left_max': 1.10,
    'park_front_stop_m': 0.28,
    'park_rear_stop_m': 0.18,
    'park_hold_frames': 6,
    'park_exit_after_frames': 36,
    'park_look_yaw_gain': 0.85,
    'park_enter_gain': 0.70,
}


def _clamp(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v)))


class DeltaNode(Node):
    def __init__(self) -> None:
        super().__init__('delta')
        for key, value in PARAM_DEFAULTS.items():
            self.declare_parameter(key, value)

        self._p = {key: self.get_parameter(key).value for key in PARAM_DEFAULTS}
        self._bridge = CvBridge()
        # use_sim_time comes from the launch file or the parameter file.
        self._vision = DeltaVision(self._p)
        self._park = ParkingManeuver(self._p)
        self._turn = TurnController(self._p)
        self._lane = LaneSteer(self._p)
        self._section = AWAITING_START
        self._lidar: Optional[LidarSituation] = None
        self._error = 0.0
        self._slew_raw = 0.0
        self._last_image: Optional[object] = None
        self._odom_yaw: Optional[float] = None
        self._imu_yaw: Optional[float] = None
        self._odom_time = 0.0
        self._imu_time = 0.0

        self._pub_err = self.create_publisher(Float32, str(self._p['angular_error_topic']), 10)
        self._pub_park = self.create_publisher(Int32, str(self._p['parking_status_topic']), 10)
        self._pub_overlay = self.create_publisher(Image, str(self._p['debug_overlay_topic']), 10)
        self._pub_stages = self.create_publisher(Image, str(self._p['debug_stages_topic']), 10)
        self._pub_compare = self.create_publisher(Image, str(self._p['debug_compare_topic']), 10)
        self._pub_lidar = self.create_publisher(Image, str(self._p['debug_lidar_topic']), 10)
        self._pub_status = self.create_publisher(String, str(self._p['debug_status_topic']), 10)

        self.create_subscription(Image, str(self._p['image_topic']), self._on_image, qos_profile_sensor_data)
        self.create_subscription(LaserScan, str(self._p['scan_topic']), self._on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, str(self._p['odom_topic']), self._on_odom, 10)
        self.create_subscription(Imu, str(self._p['imu_topic']), self._on_imu, qos_profile_sensor_data)
        # track_classifier publishes /classifier/c_section as Int8 with default
        # rclpy QoS (RELIABLE, VOLATILE, KEEP_LAST depth 10). TRANSIENT_LOCAL here
        # refuses that publisher. Simulation keeps /c_section as Int32 with depth 10.
        section_type = str(self._p['c_section_type']).strip().lower()
        if section_type == 'int8':
            section_msg = Int8
            section_qos = QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE,
                history=HistoryPolicy.KEEP_LAST,
                depth=10,
            )
        else:
            section_msg = Int32
            section_qos = 10
        self.create_subscription(
            section_msg, str(self._p['c_section_topic']), self._on_section, section_qos
        )
        self.get_logger().info(
            'delta ready: angular error only; positive error means turn left'
        )

    def _on_section(self, msg) -> None:
        nxt = int(msg.data)
        if nxt != PARKING and self._section == PARKING:
            self._park.reset()
        if nxt == PARKING and self._section != PARKING:
            self._park.reset()
            self._turn.reset()
        self._section = nxt

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        self._odom_yaw = yaw_from_quat(q.x, q.y, q.z, q.w)
        self._odom_time = self._now()

    def _on_imu(self, msg: Imu) -> None:
        q = msg.orientation
        self._imu_yaw = yaw_from_quat(q.x, q.y, q.z, q.w)
        self._imu_time = self._now()

    def _yaw(self) -> Optional[float]:
        now = self._now()
        if self._odom_yaw is not None and now - self._odom_time < 0.5:
            return self._odom_yaw
        if self._imu_yaw is not None and now - self._imu_time < 0.5:
            return self._imu_yaw
        return None

    def _on_scan(self, msg: LaserScan) -> None:
        self._lidar = analyze_scan(
            msg.ranges,
            float(msg.angle_min),
            float(msg.angle_increment),
            block_trigger=float(self._p['bricks_front_m']),
        )

    def _limit(self, raw: float) -> float:
        signed = float(self._p['error_sign']) * float(self._p['error_scale']) * raw
        return _clamp(signed, -float(self._p['error_limit']), float(self._p['error_limit']))

    def _bricks(self, vision: VisionDebug, line_raw: Optional[float] = None) -> tuple[float, str]:
        raw = vision.raw_error if line_raw is None else float(line_raw)
        reason = vision.reason
        lid = self._lidar
        if lid is None or lid.front_min >= float(self._p['bricks_front_m']) or lid.free_side is None:
            return raw, reason + '; bricks: no close obstacle'
        bias = float(self._p['bricks_bias'])
        # Free left -> positive error -> turn left. Free right -> negative error.
        add = bias if lid.free_side == 'left' else -bias
        # Stay inside the painted edges: do not bias toward a line that is already close.
        h_ok = True
        if lid.free_side == 'right' and vision.white_fit.ok:
            # White edge near the right border means the car is already far right.
            if vision.white_fit.x_at(vision.near_y) > 0.92 * 640:
                h_ok = False
        if lid.free_side == 'left' and vision.yellow_fit.ok:
            if vision.yellow_fit.x_at(vision.near_y) < 0.08 * 640:
                h_ok = False
        if not h_ok:
            add *= 0.25
        keep = float(self._p['bricks_keep_line'])
        mixed = keep * raw + add
        return mixed, (
            reason + f'; bricks front={lid.front_min:.2f} block={lid.block_side} '
            f'free={lid.free_side} bias={add:+.2f}'
        )

    def _on_image(self, msg: Image) -> None:
        try:
            bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning(f'cv_bridge: {exc}')
            return
        vision = self._vision.process(bgr, section=self._section)
        park_status = NOT_PARKING
        if self._section == PARKING:
            self._lane.reset()
        if self._section == PARKING and self._park.status != DONE:
            pout = self._park.step(vision, self._lidar)
            raw = pout.error
            park_status = pout.status
            reason = pout.reason
            # Flag 8 is after BRICKS and flag 7. A close block on this road is
            # still avoided while seeking. Do not mix the brick bias into the
            # turn into the bay, where a close return is the bay itself.
            if park_status == SEEK:
                mixed, brick_reason = self._bricks(vision)
                if 'no close obstacle' not in brick_reason:
                    raw = mixed
                    reason = reason + '; ' + brick_reason
        elif self._section == PARKING:
            # The parking road still has the construction blocks. After DONE,
            # follow the lane and steer around a close block.
            raw, reason = self._bricks(vision)
            park_status = DONE
            reason = reason + '; parking done, follow the lane'
        elif self._section == BRICKS:
            # Keep the lane from the tapes. A block edge is not a road edge.
            steered = self._lane.step(vision)
            raw, reason = self._bricks(vision, line_raw=steered.error)
            reason = steered.reason + '; ' + reason
            turned = self._turn.step(vision, self._yaw(), self._section, raw)
            if turned.state != LINE:
                raw = turned.error
                reason = turned.reason
        else:
            # Straight driving and turns use the adapted lane-centroid error.
            # Parking and bricks keep their own steering above.
            if self._section == PARKING:
                self._lane.reset()
            steered = self._lane.step(vision)
            raw = steered.error
            reason = steered.reason
            if self._section == AWAITING_START:
                reason += '; AWAITING_START: error is published, wheels are not commanded by delta'

        if self._section != PARKING:
            slew = float(self._p.get('error_slew', 0.12))
            raw = max(self._slew_raw - slew, min(self._slew_raw + slew, raw))
            self._slew_raw = float(raw)
        else:
            self._slew_raw = float(raw)

        limited = self._limit(raw)
        alpha = float(self._p['ema_alpha'])
        self._error = (1.0 - alpha) * self._error + alpha * limited

        err_msg = Float32()
        err_msg.data = float(self._error)
        self._pub_err.publish(err_msg)
        st = Int32()
        st.data = int(park_status)
        self._pub_park.publish(st)

        status = (
            f'section={self._section} error={self._error:+.3f} raw={raw:+.3f} '
            f'park={park_status} {reason}'
        )
        text = String()
        text.data = status
        self._pub_status.publish(text)

        overlay = overlay_image(bgr, vision, self._error, self._section, park_status, reason)
        self._pub_overlay.publish(self._bridge.cv2_to_imgmsg(overlay, encoding='bgr8'))
        self._pub_stages.publish(self._bridge.cv2_to_imgmsg(stages_image(vision), encoding='bgr8'))
        self._pub_compare.publish(self._bridge.cv2_to_imgmsg(compare_image(bgr, vision), encoding='bgr8'))
        self._pub_lidar.publish(self._bridge.cv2_to_imgmsg(lidar_image(self._lidar), encoding='bgr8'))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DeltaNode()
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
