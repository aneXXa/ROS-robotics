"""Delta node: line following and steering. Publishes angular error only."""

from __future__ import annotations

from typing import Optional

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Float32, Int32, String

from autorace_delta.debug_draw import compare_image, lidar_image, overlay_image, stages_image
from autorace_delta.lidar import LidarSituation, analyze_scan
from autorace_delta.parking import APPROACH, DONE, NOT_PARKING, SEEK, ParkingManeuver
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
    'c_section_topic': '/c_section',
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
    'center_heading_gain': 0.42,
    'center_lateral_gain': 1.20,
    'center_lateral_norm_px': 70.0,
    'center_straight_px': 14.0,
    'lane_half_width_px': 100.0,
    'curve_norm_px': 36.0,
    'zigzag_curve_gain': 0.35,
    'zigzag_lookahead_gain': 0.85,
    'zigzag_roi_top_frac': 0.46,
    'zigzag_lateral_gain': 1.45,
    'zigzag_heading_gain': 0.08,
    'ema_alpha': 0.45,
    'crop_left_frac': 0.00,
    'crop_far_left_frac': 0.00,
    'crop_right_frac': 1.00,
    'crop_top_frac': 0.48,
    'crop_bottom_frac': 0.68,
    'zigzag_crop_left_frac': 0.00,
    'zigzag_crop_far_left_frac': 0.00,
    'zigzag_crop_right_frac': 1.00,
    'zigzag_crop_top_frac': 0.46,
    'zigzag_crop_bottom_frac': 0.70,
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
    'bricks_front_m': 1.05,
    'bricks_bias': 0.55,
    'bricks_keep_line': 0.55,
    'car_half_width_m': 0.110,
    'bricks_clearance_m': 0.040,
    'bricks_side_hold': 0.85,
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
        self._section = AWAITING_START
        self._lidar: Optional[LidarSituation] = None
        self._error = 0.0
        self._last_image: Optional[object] = None

        self._pub_err = self.create_publisher(Float32, str(self._p['angular_error_topic']), 10)
        self._pub_park = self.create_publisher(Int32, str(self._p['parking_status_topic']), 10)
        self._pub_overlay = self.create_publisher(Image, str(self._p['debug_overlay_topic']), 10)
        self._pub_stages = self.create_publisher(Image, str(self._p['debug_stages_topic']), 10)
        self._pub_compare = self.create_publisher(Image, str(self._p['debug_compare_topic']), 10)
        self._pub_lidar = self.create_publisher(Image, str(self._p['debug_lidar_topic']), 10)
        self._pub_status = self.create_publisher(String, str(self._p['debug_status_topic']), 10)

        self.create_subscription(Image, str(self._p['image_topic']), self._on_image, qos_profile_sensor_data)
        self.create_subscription(LaserScan, str(self._p['scan_topic']), self._on_scan, qos_profile_sensor_data)
        self.create_subscription(Int32, str(self._p['c_section_topic']), self._on_section, 10)
        self.get_logger().info(
            'delta ready: angular error only; positive error means turn left'
        )

    def _on_section(self, msg: Int32) -> None:
        nxt = int(msg.data)
        if nxt != PARKING and self._section == PARKING:
            self._park.reset()
        if nxt == PARKING and self._section != PARKING:
            self._park.reset()
        self._section = nxt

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

    def _curve(self, vision: VisionDebug, raw: float, reason: str) -> tuple[float, str]:
        if self._section != 5 or not vision.used_center:
            return raw, reason
        curve_gain = float(self._p['zigzag_curve_gain'])
        look_gain = float(self._p['zigzag_lookahead_gain'])
        lat_gain = float(self._p['zigzag_lateral_gain'])
        head_gain = float(self._p['zigzag_heading_gain'])
        look = vision.lookahead_term
        # A bend moves the far center. If that look-ahead fights a near-center
        # correction, keep the car between the edges first.
        if abs(vision.lateral_term) > 0.25 and vision.lateral_term * look < 0.0:
            look *= 0.25
        mixed = (
            lat_gain * vision.lateral_term
            + head_gain * vision.heading_term
            + curve_gain * vision.curve_term
            + look_gain * look
        )
        return mixed, (
            reason + f'; zigzag curve={vision.curve_term:+.2f} '
            f'look={vision.lookahead_term:+.2f}'
        )

    def _bricks(self, vision: VisionDebug) -> tuple[float, str]:
        raw = vision.raw_error
        reason = vision.reason
        lid = self._lidar
        if lid is None:
            return raw, reason + '; bricks: no close obstacle'

        half = float(self._p['car_half_width_m'])
        clear = float(self._p['bricks_clearance_m'])
        need = half + clear
        front_hit = lid.front_min < float(self._p['bricks_front_m']) and lid.free_side is not None
        left_close = lid.left_lat < need + 0.06
        right_close = lid.right_lat < need + 0.06
        if not front_hit and not left_close and not right_close:
            return raw, reason + '; bricks: no close obstacle'

        free = lid.free_side
        block = lid.block_side
        if left_close and (not right_close or lid.left_lat <= lid.right_lat):
            block = 'left'
            free = 'right'
        elif right_close:
            block = 'right'
            free = 'left'
        if free is None:
            return raw, reason + '; bricks: no close obstacle'

        # Gap still missing relative to body half-width plus the yaml clearance.
        if block == 'left':
            gap = lid.left_lat if lid.left_lat < 90.0 else lid.front_min
        else:
            gap = lid.right_lat if lid.right_lat < 90.0 else lid.front_min
        short = max(0.0, need - gap)
        scale = 1.0 + min(1.2, short / max(clear, 0.01))
        if front_hit and gap > need:
            scale = max(scale, 0.85)
        bias = float(self._p['bricks_bias']) * scale
        # Free left -> positive error -> turn left. Free right -> negative error.
        add = bias if free == 'left' else -bias

        # Keep the body off the paint, but do not drop the block offset while
        # the measured gap is still inside the requested clearance.
        h_ok = True
        if free == 'right' and vision.white_fit.ok:
            if vision.white_fit.x_at(vision.near_y) > 0.94 * 640:
                h_ok = False
        if free == 'left' and vision.yellow_fit.ok:
            if vision.yellow_fit.x_at(vision.near_y) < 0.06 * 640:
                h_ok = False
        if not h_ok and short <= 0.0:
            add *= 0.35
        elif not h_ok:
            add *= float(self._p['bricks_side_hold'])

        keep = float(self._p['bricks_keep_line'])
        mixed = keep * raw + add
        return mixed, (
            reason + f'; bricks front={lid.front_min:.2f} block={block} '
            f'free={free} gap={gap:.3f} need={need:.3f} bias={add:+.2f}'
        )

    def _on_image(self, msg: Image) -> None:
        try:
            bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning(f'cv_bridge: {exc}')
            return
        vision = self._vision.process(bgr, self._section)
        park_status = NOT_PARKING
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
            raw, reason = self._bricks(vision)
        else:
            raw = vision.raw_error
            reason = vision.reason
            raw, reason = self._curve(vision, raw, reason)
            if vision.going_straight:
                reason += '; straight correction from road center'
            if self._section == AWAITING_START:
                reason += '; AWAITING_START: error is published, wheels are not commanded by delta'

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
