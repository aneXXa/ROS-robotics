"""Camera: lane center, paint zones, traffic light, stop-line, barrier boom."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class VisionOut:
    lane_error: float          # + = lane center is right of the image target
    lane_ok: bool
    green_ratio: float
    brake_ratio: float
    stop_line: bool
    stop_line_row: Optional[int]   # lowest row of the barrier stop line; grows toward the bumper
    traffic_light: Optional[str]
    gate_closed: bool
    debug_center_x: Optional[float]
    brake_far_row: Optional[int]   # first image row of the brown brake paint
    brake_near: float              # brown fraction in the bottom band
    marker_cx: Optional[float]     # parking-marker centroid x, pixels
    marker_seen: bool
    exit_white: float              # white fraction low in the frame while leaving a bay
    exit_block: float              # orange block fraction while leaving a bay


class Vision:
    def __init__(self, p: dict) -> None:
        self.p = p

    def _mask(self, hsv: np.ndarray, key: str) -> np.ndarray:
        lo = np.array([int(self.p[f'{key}_h_low']), int(self.p[f'{key}_s_low']),
                       int(self.p[f'{key}_v_low'])], np.uint8)
        hi = np.array([int(self.p[f'{key}_h_high']), int(self.p[f'{key}_s_high']),
                       int(self.p[f'{key}_v_high'])], np.uint8)
        return cv2.inRange(hsv, lo, hi)

    def _edge(self, row: np.ndarray, x0: int, x1: int, from_right: bool) -> Optional[float]:
        band = row[x0:x1]
        xs = np.flatnonzero(band > 0)
        if xs.size < 3:
            return None
        return float(x0 + (xs[-1] if from_right else xs[0]))

    def _inner_edge(self, row: np.ndarray, x0: int, x1: int, from_right: bool) -> Optional[float]:
        """Lane-facing edge of a painted line. The outer shoulder is ignored."""
        band = row[x0:x1]
        xs = np.flatnonzero(band > 0)
        if xs.size < 3:
            return None
        # Walk in from the outside and stop at the inner side of the first solid run.
        if from_right:
            end = int(xs[-1])
            start = end
            while start > 0 and band[start - 1] > 0:
                start -= 1
            if end - start < 1:
                return None
            return float(x0 + start)
        start = int(xs[0])
        end = start
        while end + 1 < band.size and band[end + 1] > 0:
            end += 1
        if end - start < 1:
            return None
        return float(x0 + end)

    def _lane(self, white: np.ndarray, yellow: np.ndarray) -> Tuple[Optional[float], bool]:
        h, w = white.shape
        # The pitched camera sees the lane lines in the upper road band.
        # Rows near the bumper are often bare asphalt, so the lower ROI stays unused.
        y0 = int(h * float(self.p.get('roi_top_frac', 0.44)))
        y1 = int(h * float(self.p.get('roi_bottom_frac', 0.76)))
        half = float(self.p['default_half_width_px'])
        rows = np.linspace(y0, max(y0, y1 - 1), num=int(self.p.get('lane_rows', 12)), dtype=int)
        centers: List[float] = []
        both = 0
        for y in rows:
            # CCW track: yellow = inner (left), white = outer (right).
            wx = self._inner_edge(white[y], int(0.30 * w), w, from_right=True)
            yx = self._inner_edge(yellow[y], 0, int(0.70 * w), from_right=False)
            # One visible edge is not enough: the missing side makes the center jump.
            if wx is not None and yx is not None and wx - yx > 30:
                centers.append(0.5 * (wx + yx))
                both += 1
        if not centers:
            return None, False
        arr = np.asarray(centers, dtype=np.float32)
        med = float(np.median(arr))
        keep = arr[np.abs(arr - med) < 0.40 * half + 30.0]
        if keep.size == 0:
            keep = arr
        cx = float(np.mean(keep))
        ok = both >= 3 and keep.size >= 3
        return cx, ok

    def _brake_paint(self, hsv: np.ndarray) -> Tuple[Optional[int], float, float]:
        """Brown brake paint. far_row grows as the far edge drops toward the bumper."""
        h, w = hsv.shape[:2]
        brown = cv2.inRange(hsv, (8, 50, 45), (28, 190, 150))
        x0, x1 = int(0.28 * w), int(0.72 * w)
        band = brown[:, x0:x1]
        far_row = None
        for y in range(int(0.40 * h), h):
            if float(np.count_nonzero(band[y])) / float(max(x1 - x0, 1)) > 0.22:
                far_row = y
                break
        near = band[int(0.78 * h):, :]
        near_ratio = float(np.count_nonzero(near)) / float(max(near.size, 1))
        mid = band[int(0.48 * h):int(0.78 * h), :]
        mid_ratio = float(np.count_nonzero(mid)) / float(max(mid.size, 1))
        return far_row, near_ratio, mid_ratio

    def _parking_marker(self, bgr: np.ndarray) -> Optional[float]:
        """Green bay marker. The road is also green, but the marker has G > B."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        blue, green, _red = cv2.split(bgr)
        mask = (
            (green.astype(np.int16) > blue.astype(np.int16) + 20)
            & (green > 90)
            & (hsv[:, :, 0] >= 68)
            & (hsv[:, :, 0] <= 95)
            & (hsv[:, :, 1] >= 90)
        ).astype(np.uint8) * 255
        mask[int(0.78 * bgr.shape[0]):, :] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 80.0:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if best is None or area > best[0]:
                best = (area, x + 0.5 * bw)
        if best is None:
            return None
        return float(best[1])

    def _zone_ratio(self, mask: np.ndarray) -> float:
        h, w = mask.shape
        y0 = int(h * float(self.p.get('zone_top_frac', 0.45)))
        y1 = int(h * float(self.p.get('zone_bottom_frac', 0.95)))
        band = mask[y0:y1, int(0.18 * w):int(0.82 * w)]
        return float(np.count_nonzero(band)) / float(max(band.size, 1))

    def _stop_line_row(self, white: np.ndarray) -> Optional[int]:
        """Lowest row of a wide horizontal stop bar. Lane edges are diagonal and drop out."""
        h, w = white.shape
        x0, x1 = int(0.22 * w), int(0.78 * w)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (36, 3))
        horiz = cv2.morphologyEx(white[:, x0:x1], cv2.MORPH_OPEN, k)
        row = None
        width = float(max(x1 - x0, 1))
        for y in range(int(0.42 * h), h):
            if float(np.count_nonzero(horiz[y])) / width > 0.45:
                row = y
        return row

    def _traffic_light(self, bgr: np.ndarray) -> Optional[str]:
        h, w = bgr.shape[:2]
        # Light sits upper-left near start; keep a generous window.
        roi = bgr[0:int(0.42 * h), 0:int(0.55 * w)]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        masks = {
            'red': cv2.inRange(hsv, (0, 120, 80), (10, 255, 255))
                   | cv2.inRange(hsv, (170, 120, 80), (179, 255, 255)),
            'yellow': cv2.inRange(hsv, (18, 100, 100), (38, 255, 255)),
            'green': cv2.inRange(hsv, (45, 80, 60), (95, 255, 255)),
        }
        scores = {k: float(np.count_nonzero(m)) for k, m in masks.items()}
        best = max(scores, key=scores.get)
        if scores[best] < 40:
            return None
        return best

    def _gate_closed(self, bgr: np.ndarray) -> bool:
        """Orange boom across upper/mid frame when closed."""
        h, w = bgr.shape[:2]
        roi = bgr[int(0.15 * h):int(0.55 * h), int(0.15 * w):int(0.85 * w)]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        orange = cv2.inRange(hsv, (5, 100, 80), (25, 255, 255))
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
        boom = cv2.morphologyEx(orange, cv2.MORPH_OPEN, k)
        return float(np.count_nonzero(boom)) / float(max(boom.size, 1)) > 0.012

    def process(self, bgr: np.ndarray) -> VisionOut:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        white = self._mask(hsv, 'white')
        yellow = self._mask(hsv, 'yellow')
        green = self._mask(hsv, 'green')
        brake = self._mask(hsv, 'brake')
        # Morph clean lane masks
        k = np.ones((3, 3), np.uint8)
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN, k)
        yellow = cv2.morphologyEx(yellow, cv2.MORPH_OPEN, k)

        cx, ok = self._lane(white, yellow)
        w = bgr.shape[1]
        target = float(self.p.get('target_x_frac', 0.50)) * w
        if cx is None:
            err = 0.0
            ok = False
        else:
            # Normalized error in roughly [-1, 1]; + means lane center is right of target
            # → robot is left of center → turn right (−w in ROS? wait)
            # If center is to the right of image target, we need to turn right to catch it.
            # ROS +w = CCW = left turn. So err>0 (center right) → need −w.
            err = (cx - target) / (0.5 * w)

        far_row, near_ratio, mid_ratio = self._brake_paint(hsv)
        marker_cx = self._parking_marker(bgr)
        exit_white, exit_block = self._bay_exit(white, hsv)
        return VisionOut(
            lane_error=float(err),
            lane_ok=ok,
            green_ratio=self._zone_ratio(green),
            brake_ratio=max(self._zone_ratio(brake), mid_ratio),
            stop_line=self._stop_line_row(white) is not None,
            stop_line_row=self._stop_line_row(white),
            traffic_light=self._traffic_light(bgr),
            gate_closed=self._gate_closed(bgr),
            debug_center_x=cx,
            brake_far_row=far_row,
            brake_near=near_ratio,
            marker_cx=marker_cx,
            marker_seen=marker_cx is not None,
            exit_white=exit_white,
            exit_block=exit_block,
        )

    def _bay_exit(self, white: np.ndarray, hsv: np.ndarray) -> Tuple[float, float]:
        """Bay-mouth paint and a construction block, seen while reversing out."""
        h, w = white.shape
        band = white[int(0.55 * h):int(0.96 * h), int(0.18 * w):int(0.82 * w)]
        white_frac = float(np.count_nonzero(band)) / float(max(band.size, 1))
        orange = cv2.inRange(hsv, (5, 80, 55), (28, 255, 230))
        block = orange[int(0.18 * h):int(0.88 * h), int(0.15 * w):int(0.85 * w)]
        block_frac = float(np.count_nonzero(block)) / float(max(block.size, 1))
        return white_frac, block_frac
