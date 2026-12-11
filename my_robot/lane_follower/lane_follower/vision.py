"""Camera: lane center, paint zones, traffic light, stop-line, barrier boom."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class VisionOut:
    lane_error: float          # + = center right of target → turn left
    lane_ok: bool
    green_ratio: float
    brake_ratio: float
    stop_line: bool
    traffic_light: Optional[str]
    gate_closed: bool
    debug_center_x: Optional[float]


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

    def _lane(self, white: np.ndarray, yellow: np.ndarray) -> Tuple[Optional[float], bool]:
        h, w = white.shape
        y0 = int(h * float(self.p['roi_top_frac']))
        y1 = int(h * float(self.p['roi_bottom_frac']))
        half = float(self.p['default_half_width_px'])
        rows = np.linspace(y0, y1 - 1, num=int(self.p.get('lane_rows', 9)), dtype=int)
        centers: List[float] = []
        both = 0
        for y in rows:
            # CCW track: yellow = inner (left), white = outer (right).
            wx = self._edge(white[y], int(0.30 * w), w, from_right=True)
            yx = self._edge(yellow[y], 0, int(0.70 * w), from_right=False)
            if wx is not None and yx is not None and wx - yx > 30:
                centers.append(0.5 * (wx + yx))
                both += 1
            elif wx is not None:
                centers.append(wx - half)
            elif yx is not None:
                centers.append(yx + half)
        if not centers:
            return None, False
        arr = np.asarray(centers, dtype=np.float32)
        med = float(np.median(arr))
        keep = arr[np.abs(arr - med) < 0.40 * half + 30.0]
        if keep.size == 0:
            keep = arr
        cx = float(np.mean(keep))
        ok = keep.size >= 3 and (both >= 2 or keep.size >= 5)
        return cx, ok

    def _zone_ratio(self, mask: np.ndarray) -> float:
        h, w = mask.shape
        y0 = int(h * float(self.p.get('zone_top_frac', 0.45)))
        y1 = int(h * float(self.p.get('zone_bottom_frac', 0.95)))
        band = mask[y0:y1, int(0.18 * w):int(0.82 * w)]
        return float(np.count_nonzero(band)) / float(max(band.size, 1))

    def _stop_line(self, white: np.ndarray) -> bool:
        h, w = white.shape
        band = white[int(0.60 * h):int(0.90 * h), int(0.18 * w):int(0.82 * w)]
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (28, 3))
        horiz = cv2.morphologyEx(band, cv2.MORPH_OPEN, k)
        return float(np.count_nonzero(horiz)) / float(max(horiz.size, 1)) > float(
            self.p.get('stop_line_ratio', 0.03))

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

        return VisionOut(
            lane_error=float(err),
            lane_ok=ok,
            green_ratio=self._zone_ratio(green),
            brake_ratio=self._zone_ratio(brake),
            stop_line=self._stop_line(white),
            traffic_light=self._traffic_light(bgr),
            gate_closed=self._gate_closed(bgr),
            debug_center_x=cx,
        )
