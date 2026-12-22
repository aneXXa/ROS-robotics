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

    def _runs(self, xs: np.ndarray, gap: int) -> List[Tuple[int, int]]:
        runs: List[Tuple[int, int]] = []
        if xs.size == 0:
            return runs
        start = prev = int(xs[0])
        for x in xs[1:]:
            xi = int(x)
            if xi <= prev + gap:
                prev = xi
            else:
                runs.append((start, prev))
                start = prev = xi
        runs.append((start, prev))
        return runs

    def _lane_real(self, bgr: np.ndarray, hsv: np.ndarray) -> Tuple[Optional[float], bool]:
        """Lane edges for the indoor camera. Yellow is left, white is right.

        The near white line is close to the floor brightness, and glare washes
        the yellow line on some rows. A row counts only when both edges are
        found and the yellow edge is left of the white edge.
        """
        h, w = hsv.shape[:2]
        hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        blue = bgr[:, :, 0].astype(np.int16)
        green = bgr[:, :, 1].astype(np.int16)
        red = bgr[:, :, 2].astype(np.int16)
        y_h0 = int(self.p.get('yellow_h_low', 8))
        y_h1 = int(self.p.get('yellow_h_high', 42))
        y_s0 = int(self.p.get('yellow_s_low', 26))
        y_v0 = int(self.p.get('yellow_v_low', 70))
        yellow = (
            (hue >= y_h0) & (hue <= y_h1) & (sat >= y_s0) & (val >= y_v0)
            & (red > blue + 12) & (green > blue + 4)
            & ~((val >= 175) & (sat < 32))
        )
        y0 = int(h * float(self.p.get('roi_top_frac', 0.45)))
        y1 = int(h * float(self.p.get('roi_bottom_frac', 0.64)))
        rows = np.linspace(y0, max(y0, y1 - 1), num=int(self.p.get('lane_rows', 12)), dtype=int)
        scale = w / 640.0
        min_gap = 40.0 * scale
        max_run = max(8, int(0.07 * w))
        look = max(12, int(0.035 * w))
        white_v = int(self.p.get('white_v_low', 148))
        white_s = int(self.p.get('white_s_high', 50))
        centers: List[float] = []
        both = 0
        for y in rows:
            wx = None
            x0 = int(0.40 * w)
            cand = np.flatnonzero((sat[y] <= white_s) & (val[y] >= white_v))
            cand = cand[(cand >= x0) & (cand < int(0.995 * w))]
            for start, end in self._runs(cand, 4):
                width = end - start + 1
                if width < 3 or width > max_run or start <= 16:
                    continue
                floor_v = float(np.median(val[y, start - 16:start]))
                floor_h = float(np.median(hue[y, start - 16:start]))
                line_v = float(np.median(val[y, start:end + 1]))
                if line_v >= floor_v + 20.0 and line_v >= float(white_v) and 45.0 <= floor_h <= 110.0:
                    wx = float(start)
                    break
            if wx is None:
                continue
            limit = int(wx - min_gap)
            if limit < 8:
                continue
            xs = np.flatnonzero(yellow[y, :limit])
            yx = None
            for start, end in reversed(self._runs(xs, 3)):
                width = end - start + 1
                if width < 3 or width > max_run + 8:
                    continue
                ahead1 = min(w - 1, end + look)
                if ahead1 <= end + 2:
                    continue
                # The painted edge fades before the green floor. Look past that fade.
                if float(np.median(hue[y, end + 2:ahead1 + 1])) >= 50.0 or float(np.max(hue[y, end + 2:ahead1 + 1])) >= 55.0:
                    yx = float(end)
                    break
            if yx is None or wx - yx < min_gap:
                continue
            centers.append(0.5 * (wx + yx))
            both += 1
        if both < 3 or not centers:
            if not centers:
                return None, False
            return float(np.median(np.asarray(centers, dtype=np.float32))), False
        arr = np.asarray(centers, dtype=np.float32)
        med = float(np.median(arr))
        keep = arr[np.abs(arr - med) < 0.22 * w]
        if keep.size < 3:
            keep = arr
        return float(np.median(keep)), True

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
        real = str(self.p.get('vision_profile', 'sim')) == 'real'
        # The real lane search uses a dimmer white line. The stop-line mask stays
        # on the brighter paint, otherwise the right lane edge reads as a stop bar.
        stop_white = white
        if real:
            stop_white = cv2.inRange(hsv, (0, 0, 160), (179, 45, 255))
            stop_white = cv2.morphologyEx(stop_white, cv2.MORPH_OPEN, k)

        if real:
            cx, ok = self._lane_real(bgr, hsv)
        else:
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
            stop_line=self._stop_line_row(stop_white) is not None,
            stop_line_row=self._stop_line_row(stop_white),
            traffic_light=(
                real_traffic_light(bgr)
                if str(self.p.get('vision_profile', 'sim')) == 'real'
                else self._traffic_light(bgr)
            ),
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


def real_traffic_light(bgr: np.ndarray) -> Optional[str]:
    """Lit lamp on the dark signal head. The indoor lamp is dimmer than the sim blob."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    y0, y1 = int(0.28 * h), int(0.52 * h)
    x1 = max(8, int(0.18 * w))
    dark = ((hsv[y0:y1, 0:x1, 2] < 80) & (hsv[y0:y1, 0:x1, 1] < 170)).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    head = None
    min_w, max_w = 0.035 * w, 0.16 * w
    min_h, max_h = 0.07 * h, 0.24 * h
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < min_w or bw > max_w or bh < min_h or bh > max_h:
            continue
        if bh < 0.75 * bw:
            continue
        area = float(cv2.contourArea(cnt))
        if head is None or area > head[0]:
            head = (area, x, y + y0, bw, bh)
    if head is None:
        return None
    _, x, y, bw, bh = head
    # Stay on the lamp column. The housing rim and the pole pick up the wall color.
    xa = x + int(0.28 * bw)
    xb = x + int(0.62 * bw)
    ya = y + int(0.08 * bh)
    yb = y + int(0.92 * bh)
    if xb - xa < 4 or yb - ya < 12:
        return None
    face = bgr[ya:yb, xa:xb]
    band_h = max(3, int(round(bh / 14.0)))
    bands = []
    for top in range(0, face.shape[0] - band_h + 1, max(1, band_h // 2)):
        sl = face[top:top + band_h]
        gr = sl[:, :, 1].astype(np.int16) - sl[:, :, 2].astype(np.int16)
        rg = -gr
        bands.append((
            ya + top + 0.5 * band_h,
            float(gr.mean()),
            int(gr.max()),
            float(rg.mean()),
            int(rg.max()),
        ))
    if len(bands) < 4:
        return None
    mid_y = ya + 0.50 * (yb - ya)
    lower = [b for b in bands if b[0] >= mid_y]
    upper = [b for b in bands if b[0] < mid_y]
    if not lower or not upper:
        return None
    green_band = max(lower, key=lambda b: b[1])
    red_band = max(upper, key=lambda b: b[3])
    upper_green = max(upper, key=lambda b: b[1])
    # Green lamp: lower face is less red than the upper lamps, and a pixel reaches G >= R.
    if green_band[1] >= upper_green[1] + 0.6 and green_band[2] >= 1:
        return 'green'
    # Red lamp: an upper band is clearly redder than the lower face.
    lower_red = max(lower, key=lambda b: b[3])
    if red_band[3] >= lower_red[3] + 4.0 and red_band[4] >= 8:
        return 'red'
    return None
