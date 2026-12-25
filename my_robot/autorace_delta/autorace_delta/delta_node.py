"""Delta node: line following and steering. Publishes angular error only."""

from __future__ import annotations

import math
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
from autorace_delta.turn import LINE, TurnController, TurnOut, wrap_pi, yaw_from_quat
from autorace_delta.vision import DeltaVision, VisionDebug

# C_Section flags. Values are sequential: BRICKS, then FREE_MOVE, then PARKING.
# Trials named by the user are these flag numbers: 1, 2, 4, and 10 stay straight
# until the flag changes to the following FREE_MOVE.
AWAITING_START = 0
SPEED_UP = 1
BREAK = 2
FREE_MOVE = (3, 5, 7, 9, 11)
BUMPY_ROAD = 4
BRICKS = 6
PARKING = 8
DOOR = 10
FINISH = 12
STRAIGHT_TRIALS = (SPEED_UP, BREAK, BUMPY_ROAD, DOOR)
# Sim world yaw of each straight trial. A turn is still forbidden until the
# following FREE_MOVE flag. These headings only keep the straight from drifting
# when a tape drops or the lane centroid stays quiet while the car is skewed.
STRAIGHT_HEADING = {
    SPEED_UP: 0.0,
    BREAK: 0.0,
    BUMPY_ROAD: math.pi / 2.0,
    DOOR: math.pi,
}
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
    'north_approach_right_only': False,
    'lane_min_pixels': 30,
    'lane_half_frac': 0.28,
    'turn_near_slope': 0.75,
    'turn_near_straight': 0.22,
    'bricks_front_m': 0.88,
    'bricks_bias': 0.42,
    'bricks_keep_line': 0.70,
    'straight_error_limit': 0.10,
    'turn_slew': 0.08,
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
        self._last_image: Optional[object] = None
        self._odom_yaw: Optional[float] = None
        self._imu_yaw: Optional[float] = None
        self._odom_x: Optional[float] = None
        self._odom_y: Optional[float] = None
        self._approach_xy: Optional[tuple[float, float]] = None
        self._brick_shift = 0
        self._brick_left_close = False
        self._brick_climb = False
        self._brick_need_north = False
        self._brick_first_clear = False
        self._brick_second_seen = False
        self._brick_second_clear = False
        self._brick_third_seen = False
        self._corner_done = False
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
        if nxt not in FREE_MOVE:
            self._turn.reset()
        if nxt != BRICKS:
            self._brick_shift = 0
            self._brick_left_close = False
            self._brick_climb = False
            self._brick_first_clear = False
            self._brick_second_seen = False
            self._brick_second_clear = False
            self._brick_third_seen = False
        if nxt not in (5, BRICKS):
            self._brick_need_north = False
        if nxt == 5 and self._section != 5:
            # Flag 5 starts on the straight after the bumps. The corner is
            # still ahead, and the white edge already looks bent.
            self._corner_done = False
            if self._odom_x is not None and self._odom_y is not None:
                self._approach_xy = (self._odom_x, self._odom_y)
            else:
                self._approach_xy = None
        elif nxt != 5:
            self._approach_xy = None
            self._corner_done = False
        self._section = nxt

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        self._odom_yaw = yaw_from_quat(q.x, q.y, q.z, q.w)
        self._odom_x = float(msg.pose.pose.position.x)
        self._odom_y = float(msg.pose.pose.position.y)
        self._odom_time = self._now()
        if (
            self._section == 5
            and self._approach_xy is None
            and self._odom_x is not None
            and self._odom_y is not None
        ):
            self._approach_xy = (self._odom_x, self._odom_y)

    def _on_imu(self, msg: Imu) -> None:
        q = msg.orientation
        self._imu_yaw = yaw_from_quat(q.x, q.y, q.z, q.w)
        self._imu_time = self._now()

    def _yaw(self) -> Optional[float]:
        now = self._now()
        # Sim corner progress lagged when odometry yaw trailed the car.
        # The real profile still prefers odometry, then the robot IMU.
        if str(self._p['vision_profile']) == 'sim':
            if self._imu_yaw is not None and now - self._imu_time < 0.5:
                return self._imu_yaw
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

    def _line_error(self, vision: VisionDebug, straight_only: bool = False) -> tuple[float, str]:
        steered = self._lane.step(vision, straight_only=straight_only)
        if vision.used_white or vision.used_yellow or steered.error != 0.0:
            return steered.error, steered.reason
        # No lane tape. Hold the last small correction instead of inventing a turn.
        held = max(-0.12, min(0.12, self._error))
        return held, steered.reason + '; no lane line, hold heading'

    def _west_heading(self, yaw: float, offset: float) -> float:
        # Keep the westbound target on the same side of the wrap as the
        # current yaw. Otherwise a heading just south of west steers the
        # long way and the car drifts off the block line.
        if float(yaw) < 0.0:
            return -math.pi + float(offset)
        return math.pi + float(offset)

    def _brick_third_clear(self, lid: LidarSituation) -> bool:
        # A heading far from west points the front sector past the block, so
        # front=99 is not a clear nose. The third block is passed only after it
        # has been seen and the left range opens again.
        if not self._brick_third_seen:
            return False
        if lid.left_min < 0.45:
            return False
        return lid.front_min > 0.58

    def _bricks_sim(self, lid: LidarSituation, raw: float, reason: str) -> tuple[float, str]:
        # Westbound, the first and third blocks sit on the south half. Left
        # range separates a south pose from a centered pose only before the
        # block is beside the car. After that, pass by heading until the nose
        # opens, then take the other side for the next block.
        if lid.left_min < 0.42:
            self._brick_left_close = True
        if not self._brick_need_north and lid.front_min < 0.84:
            # The left-range split between a south pose and a centered pose
            # appears only a few frames before the first block. The full lap
            # arrives south of center, so start the north shift as soon as
            # that block is ahead.
            self._brick_need_north = True
        if self._brick_left_close and lid.front_min > 0.58:
            self._brick_first_clear = True
        if self._brick_first_clear and not self._brick_second_clear:
            if lid.right_min < 0.35:
                # The north road edge stayed near 0.55 m. The north block
                # comes closer than that once it is beside the car.
                self._brick_second_seen = True
            if self._brick_second_seen and (lid.right_min > 0.40 or lid.right_min > 3.0):
                # The north block has moved off the right side. The next block
                # can already be close in front, so do not wait for the nose to open.
                self._brick_second_clear = True
        if self._brick_second_clear and lid.front_min < 0.55:
            self._brick_third_seen = True
        yaw = self._yaw()
        if yaw is None:
            return raw, reason + '; bricks: no yaw'
        if not self._brick_first_clear and self._brick_need_north:
            target = self._west_heading(yaw, -0.32)
            phase = 'north1'
        elif self._brick_first_clear and not self._brick_second_clear:
            # The north block needs the center below about y=1.71. Keep the
            # south heading until that block is beside the car, then hold west.
            if self._brick_second_seen:
                target = self._west_heading(yaw, 0.0)
            else:
                target = self._west_heading(yaw, 0.28)
            if self._brick_second_seen and lid.right_min < 0.16:
                target = self._west_heading(yaw, -0.08)
            phase = 'south2'
        elif self._brick_second_clear and not self._brick_third_clear(lid):
            # Block 2 ends only a short gap before the third south block.
            # Start the north shift as soon as the north block is behind.
            # A large offset kept yawing after the camera frame was late,
            # and the car climbed off the north side of the road.
            target = self._west_heading(yaw, -0.26)
            phase = 'north3'
        else:
            target = self._west_heading(yaw, 0.0)
            phase = 'west'
        herr = wrap_pi(target - float(yaw))
        # Camera frames can arrive about once a second. A 0.34 command held
        # across that gap kept turning after the heading target was reached.
        steer = _clamp(1.40 * herr + 0.06 * raw, -0.18, 0.18)
        return steer, (
            reason
            + f'; bricks front={lid.front_min:.2f} L={lid.left_min:.2f} R={lid.right_min:.2f} '
            + f'phase={phase} head={herr:+.2f}'
        )

    def _bricks(self, vision: VisionDebug) -> tuple[float, str]:
        # Stay in the gap between the alternating blocks. The first and third
        # blocks occupy the south half of this road, the second occupies the
        # north half, and the parking bays open further left.
        raw, reason = self._line_error(vision, straight_only=False)
        if 'missing' in reason or 'no tape' in reason or 'no lane line' in reason:
            # A half-lane guess from one tape drove the car onto the outer block.
            raw = _clamp(raw, -0.08, 0.08)
        lid = self._lidar
        if lid is None:
            return raw, reason + '; bricks: no scan'
        sim_profile = str(self._p['vision_profile']) == 'sim'
        if sim_profile:
            return self._bricks_sim(lid, raw, reason)
        if sim_profile and lid.left_min < 0.40:
            # A wide left range at the start of BRICKS is the open road, not a
            # passed block. Remember the close left return before shifting south.
            self._brick_left_close = True
        south_passed = bool(self._brick_left_close and lid.left_min > 0.55)
        yaw = self._yaw()
        if (
            sim_profile
            and not south_passed
            and lid.front_min < 1.05
            and lid.left_min > 0.95
        ):
            # A south pose keeps the first block ahead and the left range wide.
            # A centered pose already sees that block on the left.
            self._brick_climb = True
        if (
            sim_profile
            and not south_passed
            and self._brick_climb
            and lid.left_min < 0.72
            and lid.front_min > 0.55
        ):
            # The block is beside the car and the nose is clear. Stop climbing
            # before the north block.
            self._brick_climb = False
        if sim_profile and not south_passed and self._brick_climb and yaw is not None:
            # Hold a north-of-west heading while the first block is still ahead.
            # A left-range drop during the yaw is not yet a cleared pass.
            target = math.pi - 0.38
            herr_t = wrap_pi(target - float(yaw))
            steer = _clamp(1.35 * herr_t, -0.32, 0.32)
            return steer, (
                reason
                + f'; bricks front={lid.front_min:.2f} L={lid.left_min:.2f} R={lid.right_min:.2f} '
                + f'block={lid.block_side} free={lid.free_side} climb={target - math.pi:+.2f} '
                + f'head={herr_t:+.2f}'
            )
        if sim_profile and lid.front_min < float(self._p['bricks_front_m']):
            # The centroid jumps when a block hides one tape. Lidar owns the pass.
            raw = _clamp(raw, -0.05, 0.05)
        side = 0.0
        left_close = 0.30 if not sim_profile else 0.34
        right_close = 0.30 if not sim_profile else 0.46
        yaw = self._yaw()
        herr = 0.0
        if yaw is not None:
            herr = wrap_pi(math.pi - float(yaw))
        if lid.left_min < left_close:
            side -= 0.14
        if lid.right_min < right_close:
            # The north block face is close before the front range drops.
            # A late right-side reaction left the car inside that block.
            side += 0.16 if sim_profile else 0.14
        if sim_profile and herr > 0.18 and side < 0.0 and lid.left_min > 0.16:
            # A continued right bias after the nose was already north of west
            # carried the car onto the north block before the gap reopened.
            side = 0.0
        dodge = 0.0
        shift = min(float(self._p['bricks_bias']), 0.14 if sim_profile else 0.28)
        if (
            sim_profile
            and not south_passed
            and lid.front_min < 0.72
        ):
            # A south arrival made the first block look like a right-side
            # obstacle, and the car steered into it. The first block is on
            # the south half, so shift north until that block is beside the car.
            dodge = -0.22 if lid.front_min < 0.50 or lid.left_min < 0.42 else -shift
        elif lid.front_min < float(self._p['bricks_front_m']) and lid.free_side is not None:
            south_block = (
                lid.free_side == 'right'
                and lid.right_min > 0.40
                and lid.front_min < (0.72 if sim_profile else float(self._p['bricks_front_m']))
            )
            # After the south block is beside the car, the left range opens.
            # Continuing the right dodge then walked into the north block.
            already_past = (
                sim_profile
                and self._brick_shift < 0
                and lid.left_min > 0.82
            )
            if south_block and not already_past and (lid.left_min < 0.82 or sim_profile):
                # Pass the south block on the right. Waiting until the left
                # range dropped left the car inside the block.
                dodge = -shift
                if sim_profile and lid.left_min < 0.36 and lid.front_min < 0.55:
                    # The lap arrived south of the block. A 0.14 bias was
                    # cancelled by the west heading hold and the car hit it.
                    dodge = -0.22
            elif lid.free_side == 'right' and lid.right_min > 0.36 and lid.left_min < 0.55:
                dodge = -shift
            elif lid.free_side == 'left' and lid.left_min > 0.34:
                # The north block is cleared on the left. A smaller bias here
                # left the car in the block when the south gap was open.
                dodge = shift if not sim_profile else min(shift, 0.14)
                if sim_profile and lid.left_min < 0.42:
                    # Already close to the south side. Do not keep pushing left.
                    dodge = 0.04
            if (
                sim_profile
                and dodge < 0.0
                and herr > 0.16
                and lid.left_min > 0.50
            ):
                # Stop the right dodge only after the south block is beside
                # the car and the left range has opened. A cutoff at 0.22 m
                # cancelled the pass while the block was still ahead.
                dodge = 0.0
        north_pass = (
            sim_profile
            and south_passed
            and lid.left_min > 0.55
            and (
                self._brick_shift < 0
                or (
                    self._brick_shift > 0
                    and (lid.right_min < 0.90 or lid.front_min < 0.50)
                )
            )
        )
        if north_pass:
            # The robot is about 0.22 m wide. A centered pass at y=1.72
            # still touched the north block, whose south face is near 1.82.
            # After the south block, hold the south half until that block
            # is beside the car and the right range opens again.
            dodge = 0.24
        elif (
            sim_profile
            and dodge <= 0.0
            and lid.right_min < 0.70
            and lid.left_min > 0.45
            and lid.front_min < 0.85
        ):
            # The north block is already on the right. Shift south before
            # the nose reaches its east face.
            dodge = 0.24
        if dodge != 0.0:
            self._brick_shift = 1 if dodge > 0.0 else -1
        returning = 0.0
        if (
            sim_profile
            and dodge == 0.0
            and self._brick_shift != 0
            and lid.free_side != 'left'
        ):
            # Come back to the gap before the next block. The lane centroid
            # stayed quiet while the car was still on the outer side.
            if self._brick_shift < 0 and lid.left_min > 0.50:
                # A left return also turns the nose back toward west, so it
                # can start as soon as the south block is behind the car.
                returning = 0.12
            elif self._brick_shift > 0 and lid.right_min > 0.50 and lid.left_min > 0.36:
                returning = -0.10
            else:
                self._brick_shift = 0
        heading = 0.0
        if sim_profile and yaw is not None:
            # Always pull back toward west on this straight. After the first
            # block the car was left pointing north-east, and the white-only
            # lane error kept it climbing off the road.
            heading = _clamp(1.05 * herr, -0.28, 0.28)
            if dodge > 0.0:
                # A west heading correction turns right and cancels the south
                # shift while the car is still beside the north block.
                heading = _clamp(heading, -0.06, 0.28)
            elif dodge < 0.0:
                # Heading west, a left correction cancels the north shift
                # that clears the south block.
                heading = _clamp(heading, -0.28, 0.02)
        limit = 0.42 if sim_profile else 0.30
        mixed = _clamp(raw + side + dodge + returning + heading, -limit, limit)
        return mixed, (
            reason
            + f'; bricks front={lid.front_min:.2f} L={lid.left_min:.2f} R={lid.right_min:.2f} '
            + f'block={lid.block_side} free={lid.free_side} dodge={dodge:+.2f} '
            + f'return={returning:+.2f} head={heading:+.2f}'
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
                if 'bricks front=' in brick_reason:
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
        elif self._section in STRAIGHT_TRIALS:
            # Trials 1, 2, 4, and 10 drive straight. The next FREE_MOVE flag
            # is the passed flag that allows a turn.
            raw, reason = self._line_error(vision, straight_only=True)
            limit = float(self._p['straight_error_limit'])
            raw = max(-limit, min(limit, raw))
            yaw = self._yaw()
            if str(self._p['vision_profile']) == 'sim' and yaw is not None:
                # Lane following alone let the bumpy straight yaw away from
                # north after one tape dropped. Hold the road heading inside
                # the straight limit. This is not permission to start the corner.
                herr = wrap_pi(STRAIGHT_HEADING[self._section] - float(yaw))
                raw = max(-limit, min(limit, raw + 0.85 * herr))
                reason += f'; hold straight heading {herr:+.2f}'
            reason += f'; straight trial {self._section}'
        else:
            # FREE_MOVE turns, and the other non-trial flags, follow the lane.
            # A turn may start only after the straight-trial flag has changed.
            both_edges = bool(vision.used_white and vision.used_yellow)
            sim_profile = str(self._p['vision_profile']) == 'sim'
            # Sim corners are held by TurnController. After that hold, the curve
            # ribbon still looks bent and a large left command drove off the road.
            # Sim free-move therefore stays on the lane center until a turn starts.
            if (
                self._section in FREE_MOVE
                and vision.curve_mode
                and not sim_profile
            ):
                raw = vision.raw_error
                reason = vision.reason
            else:
                raw, reason = self._line_error(vision, straight_only=False)
            if self._section in FREE_MOVE:
                hold_approach = False
                yaw_gate = self._yaw()
                # Flag 7 is the short west straight after the blocks, before
                # parking. A right bend there drove the car off the north edge.
                if sim_profile and self._section == 7:
                    self._turn.reset()
                if (
                    sim_profile
                    and self._section == 5
                    and yaw_gate is not None
                    and abs(wrap_pi(float(yaw_gate) - math.pi)) < 0.60
                ):
                    # Already heading west on the north road, so the corner is done.
                    self._corner_done = True
                if sim_profile and self._section == 5:
                    travel = None
                    if (
                        self._approach_xy is not None
                        and self._odom_x is not None
                        and self._odom_y is not None
                    ):
                        travel = math.hypot(
                            self._odom_x - self._approach_xy[0],
                            self._odom_y - self._approach_xy[1],
                        )
                    # Flag 5 starts just before the north-east corner. The car is
                    # heading north, and that corner turns left onto the westbound
                    # north road. Hold only the first short stretch, then start
                    # that left turn. The white-edge bend sign pointed the other way.
                    if travel is None or travel < 0.16:
                        hold_approach = True
                        self._turn.reset()
                if hold_approach:
                    turned = TurnOut(raw, LINE, 0, 0.0, 0.0, False, reason)
                    reason += '; hold north approach until the corner'
                elif sim_profile and self._section == 5 and self._corner_done:
                    # The left corner is finished. Another fixed hold here
                    # turned the car off the north road.
                    turned = TurnOut(raw, LINE, 0, 0.0, 0.0, False, reason)
                else:
                    yaw_now = self._yaw()
                    if (
                        sim_profile
                        and self._section == 5
                        and bool(self._p.get('north_approach_right_only'))
                        and self._turn.state == LINE
                        and not self._turn.reentry_lock
                        and yaw_now is not None
                        and abs(wrap_pi(float(yaw_now) - math.pi / 2.0)) < 0.55
                    ):
                        self._turn.begin_left(float(yaw_now))
                    turned = self._turn.step(vision, self._yaw(), self._section, raw)
                    if (
                        sim_profile
                        and self._section == 5
                        and turned.state == LINE
                        and self._turn.hold_yaw is not None
                    ):
                        self._corner_done = True
                if turned.state != LINE:
                    raw = turned.error
                    reason = turned.reason
                if sim_profile and turned.state == 'TURN' and turned.direction != 0:
                    # White lateral reversed a right hold and the car yawed left.
                    # Hold the full corner command on the turn's own side.
                    hold = float(self._p['turn_hold_error'])
                    raw = hold if turned.direction > 0 else -hold
                elif sim_profile and turned.state != LINE:
                    # White lateral rode on top of the hold and cut the corner.
                    hold = float(self._p['turn_hold_error'])
                    raw = max(-hold, min(hold, raw))
                elif sim_profile and not both_edges:
                    # One missing tape after the corner kept turning the car.
                    raw = max(-0.12, min(0.12, raw))
                    yaw_now = self._yaw()
                    hold_yaw = self._turn.hold_yaw
                    if (
                        turned.state == LINE
                        and hold_yaw is not None
                        and yaw_now is not None
                    ):
                        # Keep the heading left by the finished corner while
                        # one tape is missing. Otherwise the exit unwinds
                        # before the construction blocks.
                        herr = wrap_pi(float(hold_yaw) - float(yaw_now))
                        raw += max(-0.14, min(0.14, 0.70 * herr))
                        reason += f'; hold exit heading {herr:+.2f}'
                if (
                    sim_profile
                    and self._section == 5
                    and self._corner_done
                    and turned.state == LINE
                ):
                    # The corner exit sits south of the north-road center.
                    # A 0.10 clamp could not steer back before the first block.
                    # Heading west, that recovery is a right command.
                    raw = max(-0.22, min(0.22, raw))
                    yaw_now = self._yaw()
                    if yaw_now is not None:
                        target = math.pi
                        lid_now = self._lidar
                        # Heading west, a south arrival keeps the first block
                        # ahead and the left range wide. Start the north shift
                        # here, while there is still room before that block.
                        if lid_now is not None and lid_now.front_min < 0.84:
                            # Start before the left range can tell a south pose
                            # from a centered pose. The lap arrives south.
                            self._brick_need_north = True
                        if self._brick_need_north:
                            target = self._west_heading(float(yaw_now), -0.34)
                            raw = 0.0
                            reason += '; shift north before the first block'
                        herr = wrap_pi(target - float(yaw_now))
                        raw = max(-0.26, min(0.26, raw + 1.05 * herr))
                        reason += f'; hold west after corner {herr:+.2f}'
                if (
                    sim_profile
                    and self._section == 5
                    and turned.state == LINE
                ):
                    yaw_now = self._yaw()
                    # Flag 5 starts before the north-east corner. Until that
                    # left turn begins, keep the north heading so a missing
                    # tape does not yaw the car off the east road.
                    if yaw_now is not None and abs(wrap_pi(float(yaw_now) - math.pi / 2.0)) < 0.55:
                        herr = wrap_pi(math.pi / 2.0 - float(yaw_now))
                        raw = max(-0.12, min(0.12, raw + 0.85 * herr))
                        reason += f'; hold north approach {herr:+.2f}'
            if self._section == AWAITING_START:
                reason += '; AWAITING_START: error is published, wheels are not commanded by delta'

        if self._section in FREE_MOVE:
            slew = float(self._p['turn_slew'])
            raw = max(self._error - slew, min(self._error + slew, raw))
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
