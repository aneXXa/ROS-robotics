"""Extract road-edge lines and steer from a straight reference or a curve ribbon."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from autorace_delta.lane_ridge import cross_bars, paint, ridge_steer, track_lane
from autorace_delta.park_bars import road_white_bars


Point = Tuple[float, float]


@dataclass
class LineFit:
    x0: float
    slope: float
    points: List[Point] = field(default_factory=list)
    ok: bool = False

    def x_at(self, y: float) -> float:
        return float(self.x0 + self.slope * y)


@dataclass
class VisionDebug:
    white_mask: np.ndarray
    yellow_mask: np.ndarray
    white_clean: np.ndarray
    yellow_clean: np.ndarray
    horiz_mask: np.ndarray
    white_fit: LineFit
    yellow_fit: LineFit
    ref_white: LineFit
    ref_yellow: LineFit
    near_y: int
    heading_term: float
    lateral_term: float
    raw_error: float
    going_straight: bool
    used_white: bool
    used_yellow: bool
    yellow_agrees: Optional[bool]
    marker_cx: Optional[float]
    bay_blue_left: float
    bay_blue_bottom: float
    bay_blue_center: float
    bay_blue_cx: Optional[float]
    reason: str
    crop_top: int = 0
    crop_bottom: int = 0
    crop_near_left: int = 0
    crop_far_left: int = 0
    crop_near_right: int = 0
    crop_far_right: int = 0
    crop_open: int = 0
    curve_mode: bool = False
    curve_turn: float = 0.0
    edge_hold: float = 0.0
    white_near_x: Optional[float] = None
    white_far_x: Optional[float] = None
    yellow_near_x: Optional[float] = None
    yellow_far_x: Optional[float] = None
    kept_white_marks: bool = False
    section: int = 0


def _runs(xs: np.ndarray, gap: int = 3) -> List[Tuple[int, int]]:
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


def _fit(points: Sequence[Point], min_points: int) -> LineFit:
    if len(points) < min_points:
        return LineFit(0.0, 0.0, list(points), False)
    xs = np.asarray([p[0] for p in points], dtype=np.float64)
    ys = np.asarray([p[1] for p in points], dtype=np.float64)
    # Median pairwise slope, then drop points that do not sit on that edge.
    slopes = []
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            dy = ys[j] - ys[i]
            if abs(dy) < 1.0:
                continue
            slopes.append((xs[j] - xs[i]) / dy)
    if not slopes:
        return LineFit(0.0, 0.0, list(points), False)
    slope = float(np.median(np.asarray(slopes, dtype=np.float64)))
    x0 = float(np.median(xs - slope * ys))
    resid = np.abs(xs - (x0 + slope * ys))
    keep = resid <= 16.0
    if int(np.count_nonzero(keep)) >= min_points:
        xs = xs[keep]
        ys = ys[keep]
        slope, x0 = np.polyfit(ys, xs, 1)
        kept = [(float(x), float(y)) for x, y in zip(xs, ys)]
    elif int(np.count_nonzero(keep)) >= 2:
        xs = xs[keep]
        ys = ys[keep]
        slope, x0 = np.polyfit(ys, xs, 1)
        kept = [(float(x), float(y)) for x, y in zip(xs, ys)]
    else:
        kept = list(points)
        slope, x0 = np.polyfit(ys, xs, 1)
    return LineFit(float(x0), float(slope), kept, len(kept) >= min_points)


class DeltaVision:
    def __init__(self, p: dict) -> None:
        self.p = p

    def _mask(self, hsv: np.ndarray, prefix: str) -> np.ndarray:
        lo = np.array([
            int(self.p[f'{prefix}_h_low']),
            int(self.p[f'{prefix}_s_low']),
            int(self.p[f'{prefix}_v_low']),
        ], np.uint8)
        hi = np.array([
            int(self.p[f'{prefix}_h_high']),
            int(self.p[f'{prefix}_s_high']),
            int(self.p[f'{prefix}_v_high']),
        ], np.uint8)
        return cv2.inRange(hsv, lo, hi)

    def _horizontal_bars(self, mask: np.ndarray) -> np.ndarray:
        """Mark stop and cross bars. A lane edge stays: it is thin on each row.

        A bar is wide across the image and short down the image. Stacked yellow
        stripes are joined along x first, then kept when the occupied rows stay
        short or each row is filled by a long run. The result is dilated so
        broken fringe pixels leave the edge mask with the bar.
        """
        h, w = mask.shape
        close_w = max(7, int(self.p.get('horiz_close_px', 11)))
        closed = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (close_w, 1)),
        )
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (closed > 0).astype(np.uint8), connectivity=8
        )
        found = np.zeros_like(mask)
        min_width = float(self.p.get('horiz_bar_width_frac', 0.28)) * w
        max_height = int(self.p.get('horiz_bar_max_height_px', 26))
        min_aspect = float(self.p.get('horiz_bar_aspect', 3.0))
        for idx in range(1, count):
            x, y, bw, bh, _area = stats[idx]
            if bw < min_width:
                continue
            if bw < min_aspect * max(int(bh), 1):
                continue
            rows = labels[y:y + bh, x:x + bw] == idx
            row_widths = rows.sum(axis=1)
            occupied = row_widths[row_widths > 0]
            if occupied.size == 0:
                continue
            median_row = float(np.median(occupied))
            # A curved lane edge can have a wide box, but each row stays narrow.
            if bh > max_height and median_row < 0.42 * bw:
                continue
            if median_row < 0.28 * bw and bh > 10:
                continue
            found[labels == idx] = 255

        run_min = int(self.p.get('horiz_run_min_px', 32))
        for y in range(h):
            xs = np.flatnonzero(closed[y] > 0)
            long_runs = [(a, b) for a, b in _runs(xs, 4) if (b - a + 1) >= run_min]
            if not long_runs:
                continue
            span = long_runs[-1][1] - long_runs[0][0] + 1
            covered = sum(b - a + 1 for a, b in long_runs)
            if span < min_width and covered < 0.70 * min_width:
                continue
            for a, b in long_runs:
                found[y, a:b + 1] = 255

        dilate_px = max(1, int(self.p.get('horiz_bar_dilate_px', 3)))
        found = cv2.dilate(
            found,
            cv2.getStructuringElement(cv2.MORPH_RECT, (2 * dilate_px + 1, 2 * dilate_px + 1)),
        )
        neighborhood = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        return cv2.bitwise_and(found, neighborhood)

    def _param_frac(self, key: str, fallback: str, default: float) -> float:
        if key in self.p and self.p[key] is not None:
            return float(self.p[key])
        if fallback in self.p and self.p[fallback] is not None:
            return float(self.p[fallback])
        return float(default)

    def crop_window(self, h: int, w: int) -> Tuple[int, int, int, int, int, int, int]:
        """Return crop_top, crop_bottom, open_y, near_left, far_left, near_right, far_right.

        Fractions are of the full camera frame. Far bounds apply on the top crop
        row. The window opens to the near bounds at crop_open_frac, then stays
        open down to the bottom crop row. The current lane edges reach the image
        border before the bottom of the old search band, so the near bounds stay
        wide and the far bounds hide a neighboring lane.
        """
        top_f = self._param_frac('crop_top_frac', 'roi_top_frac', 0.46)
        bot_f = self._param_frac('crop_bottom_frac', 'roi_bottom_frac', 0.70)
        open_f = float(self.p.get('crop_open_frac', bot_f))
        near_left_f = float(self.p.get('crop_left_frac', 0.0))
        far_left_f = float(self.p.get('crop_far_left_frac', near_left_f))
        near_right_f = float(self.p.get('crop_right_frac', 1.0))
        far_right_f = float(self.p.get('crop_far_right_frac', near_right_f))
        top = int(round(h * min(max(top_f, 0.0), 0.95)))
        bot = int(round(h * min(max(bot_f, top_f + 0.02), 1.0)))
        open_y = int(round(h * min(max(open_f, top_f + 0.02), bot_f)))
        open_y = int(min(max(open_y, top + 1), bot))
        near_left = int(round(w * min(max(near_left_f, 0.0), 0.90)))
        far_left = int(round(w * min(max(far_left_f, 0.0), 0.90)))
        near_right = int(round(w * min(max(near_right_f, 0.10), 1.0)))
        far_right = int(round(w * min(max(far_right_f, 0.10), 1.0)))
        if far_left >= far_right - 8:
            far_right = min(w, far_left + 8)
        if near_left >= near_right - 8:
            near_right = min(w, near_left + 8)
        return top, bot, open_y, near_left, far_left, near_right, far_right

    def _row_crop_x(
        self,
        y: int,
        top: int,
        open_y: int,
        near_left: int,
        far_left: int,
        near_right: int,
        far_right: int,
    ) -> Tuple[int, int]:
        if y >= open_y:
            left, right = near_left, near_right
        else:
            span = max(open_y - top, 1)
            t = min(1.0, max(0.0, (float(y) - float(top)) / float(span)))
            left = int(round((1.0 - t) * far_left + t * near_left))
            right = int(round((1.0 - t) * far_right + t * near_right))
        if right <= left + 8:
            right = left + 8
        return left, right

    def _apply_crop(
        self,
        mask: np.ndarray,
        top: int,
        bot: int,
        open_y: int,
        near_left: int,
        far_left: int,
        near_right: int,
        far_right: int,
    ) -> None:
        h, w = mask.shape
        mask[:top, :] = 0
        mask[bot:, :] = 0
        for y in range(top, min(bot, h)):
            left, right = self._row_crop_x(
                y, top, open_y, near_left, far_left, near_right, far_right
            )
            if left > 0:
                mask[y, :left] = 0
            if right < w:
                mask[y, right:] = 0

    def _white_candidates(
        self,
        white: np.ndarray,
        value: np.ndarray,
        y: int,
        x_lo: int,
        x_hi: int,
        loose_side: bool,
    ) -> List[float]:
        w = white.shape[1]
        max_w = int(self.p.get('max_line_width_px', 36))
        min_w = int(self.p.get('min_line_width_px', 3))
        dark = float(self.p.get('road_dark_v', 130))
        side = 0.18 if loose_side else 0.38
        found: List[float] = []
        for a, b in _runs(np.flatnonzero(white[y] > 0)):
            if a < x_lo or a >= x_hi:
                continue
            width = b - a + 1
            if width < min_w or width > max_w:
                continue
            left = max(x_lo, a - 14)
            if a - left < 4:
                continue
            if float(np.median(value[y, left:a])) > dark:
                continue
            # On a straight the outer edge stays on the right half. A tracked
            # curve may carry that edge left, so the gate only seeds the track.
            if a < int(side * w):
                continue
            found.append(float(a))
        return found

    def _yellow_candidates(
        self,
        yellow: np.ndarray,
        value: np.ndarray,
        y: int,
        x_lo: int,
        x_hi: int,
        loose_side: bool,
    ) -> List[float]:
        w = yellow.shape[1]
        max_w = int(self.p.get('max_line_width_px', 36)) + 6
        min_w = int(self.p.get('min_line_width_px', 3))
        dark = float(self.p.get('road_dark_v', 130))
        side = 0.82 if loose_side else 0.62
        found: List[float] = []
        for a, b in _runs(np.flatnonzero(yellow[y] > 0)):
            if b < x_lo or b >= x_hi:
                continue
            width = b - a + 1
            if width < min_w or width > max_w:
                continue
            right = min(w - 1, b + 14)
            if right - b < 4:
                continue
            if float(np.median(value[y, b + 1:right + 1])) > dark:
                continue
            if b > int(side * w):
                continue
            found.append(float(b))
        return found

    def _white_inner(
        self,
        white: np.ndarray,
        value: np.ndarray,
        y: int,
        x_lo: int = 0,
        x_hi: Optional[int] = None,
    ) -> Optional[float]:
        w = white.shape[1]
        if x_hi is None:
            x_hi = w
        found = self._white_candidates(white, value, y, x_lo, x_hi, False)
        if not found:
            return None
        return found[-1]

    def _yellow_inner(
        self,
        yellow: np.ndarray,
        value: np.ndarray,
        y: int,
        x_lo: int = 0,
        x_hi: Optional[int] = None,
    ) -> Optional[float]:
        w = yellow.shape[1]
        if x_hi is None:
            x_hi = w
        found = self._yellow_candidates(yellow, value, y, x_lo, x_hi, False)
        if not found:
            return None
        return found[0]

    def _follow_edge(
        self,
        candidates: List[float],
        previous: Optional[float],
        max_jump: float,
        seed_last: bool,
    ) -> Optional[float]:
        if not candidates:
            return None
        if previous is None:
            return candidates[-1] if seed_last else candidates[0]
        nearest = min(candidates, key=lambda x: abs(x - previous))
        if abs(nearest - previous) <= max_jump:
            return nearest
        return None

    def _marker_cx(self, bgr: np.ndarray) -> Optional[float]:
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
            x, _y, bw, _bh = cv2.boundingRect(cnt)
            if best is None or area > best[0]:
                best = (area, x + 0.5 * bw)
        if best is None:
            return None
        return float(best[1])

    def _bay_blue_left(self, hsv: np.ndarray) -> float:
        h, w = hsv.shape[:2]
        roi = hsv[int(0.40 * h):int(0.78 * h), 0:int(0.48 * w)]
        # Parking bay paint is a dark blue patch beside the north road.
        # Bay paint is saturated blue. Dark asphalt has a similar hue but lower
        # saturation and value, so those two cuts keep the road out of the mask.
        blue = (
            (roi[:, :, 0] >= 95)
            & (roi[:, :, 0] <= 125)
            & (roi[:, :, 1] >= 150)
            & (roi[:, :, 2] >= 80)
            & (roi[:, :, 2] <= 170)
        )
        return float(np.count_nonzero(blue)) / float(max(blue.size, 1))

    def _bay_blue_mask(self, hsv: np.ndarray) -> np.ndarray:
        return (
            (hsv[:, :, 0] >= 95)
            & (hsv[:, :, 0] <= 125)
            & (hsv[:, :, 1] >= 150)
            & (hsv[:, :, 2] >= 80)
            & (hsv[:, :, 2] <= 170)
        )

    def _bay_blue_bottom(self, hsv: np.ndarray) -> float:
        h, _w = hsv.shape[:2]
        blue = self._bay_blue_mask(hsv[int(0.85 * h):, :])
        return float(np.count_nonzero(blue)) / float(max(blue.size, 1))

    def _bay_blue_center(self, hsv: np.ndarray) -> float:
        h, w = hsv.shape[:2]
        blue = self._bay_blue_mask(hsv[int(0.40 * h):int(0.75 * h), int(0.25 * w):int(0.75 * w)])
        return float(np.count_nonzero(blue)) / float(max(blue.size, 1))

    def _bay_blue_cx(self, hsv: np.ndarray) -> Optional[float]:
        h, _w = hsv.shape[:2]
        blue = self._bay_blue_mask(hsv)
        blue[:int(0.35 * h), :] = False
        _ys, xs = np.nonzero(blue)
        if xs.size < 80:
            return None
        return float(xs.mean())

    def _road_blue(self, hsv: np.ndarray) -> np.ndarray:
        # Bay paint beside a parking line. Dark asphalt has a similar hue and
        # a lower saturation, so the saturation cut keeps the road out.
        return (
            (hsv[:, :, 0] >= 95)
            & (hsv[:, :, 0] <= 128)
            & (hsv[:, :, 1] >= 90)
            & (hsv[:, :, 2] >= 70)
            & (hsv[:, :, 2] <= 200)
        )

    def _road_side_ok(
        self,
        val: np.ndarray,
        sat: np.ndarray,
        blue: np.ndarray,
        y: int,
        x: int,
        mark: int,
    ) -> bool:
        h = val.shape[0]
        y = int(min(max(y, 0), h - 1))
        side = int(val[y, x])
        if side <= 128 and mark >= side + 18:
            return True
        if bool(blue[y, x]) and mark >= side + 12:
            return True
        # A gray specular floor stays bright and nearly unsaturated. Road beside
        # a painted mark is darker, or it keeps some color.
        if side <= 145 and int(sat[y, x]) >= 24 and mark >= side + 18:
            return True
        return False

    def _road_white_bars(self, hsv: np.ndarray) -> np.ndarray:
        """Road-level white parking marks.

        Ceiling lights, window glare, and floor glare are bright too. A mark is
        kept only below the wall line, and only when the paint drops onto dark
        road or blue bay paint. The lane crop is not applied: the near parking
        bar sits below that window.
        """
        val = hsv[:, :, 2].astype(np.int16)
        sat = hsv[:, :, 1]
        h, w = val.shape
        v_low = int(self.p.get('white_v_low', 168))
        s_high = int(self.p.get('white_s_high', 50))
        white = (val >= v_low) & (sat <= s_high)
        blue = self._road_blue(hsv)
        y_top = int(round(0.46 * h))
        ridge = np.zeros((h, w), np.uint8)

        for x in range(w):
            y = y_top
            while y < h:
                if not white[y, x]:
                    y += 1
                    continue
                y0 = y
                while y < h and white[y, x]:
                    y += 1
                y1 = y - 1
                height = y1 - y0 + 1
                mark = int(np.median(val[y0:y1 + 1, x]))
                ya = y0 - 1
                while ya > 0 and white[ya, x]:
                    ya -= 1
                yb = y1 + 1
                while yb < h - 1 and white[yb, x]:
                    yb += 1
                above_ok = self._road_side_ok(val, sat, blue, ya, x, mark)
                below_ok = self._road_side_ok(val, sat, blue, yb, x, mark)
                # A near bar grows taller toward the camera. A floor fill is
                # taller still, and it does not drop on both sides.
                max_h = 16 + int(40 * (y0 / max(h - 1, 1)))
                short = 2 <= height <= max_h
                if short and above_ok and below_ok:
                    ridge[y0:y1 + 1, x] = 255
                elif short and (above_ok or below_ok) and (bool(blue[ya, x]) or bool(blue[yb, x])):
                    ridge[y0:y1 + 1, x] = 255
                elif height > max_h and above_ok and below_ok:
                    ridge[y0:min(h, y0 + 3), x] = 255
                    ridge[max(0, y1 - 2):y1 + 1, x] = 255

        # A thin bay line can break out of the white run. Keep the local peak.
        span = 10
        for x in range(w):
            for y in range(y_top, h):
                if not white[y, x] or ridge[y, x]:
                    continue
                mark = int(val[y, x])
                up = y - 1
                while up > max(0, y - span) and white[up, x]:
                    up -= 1
                dn = y + 1
                while dn < min(h - 1, y + span) and white[dn, x]:
                    dn += 1
                up = min(max(up, 0), h - 1)
                dn = min(max(dn, 0), h - 1)
                above_ok = self._road_side_ok(val, sat, blue, up, x, mark)
                below_ok = self._road_side_ok(val, sat, blue, dn, x, mark)
                if above_ok and below_ok:
                    ridge[y, x] = 255
                elif (bool(blue[up, x]) or bool(blue[dn, x])) and (above_ok or below_ok):
                    ridge[y, x] = 255

        joined = cv2.morphologyEx(
            ridge,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3)),
        )
        found = np.zeros((h, w), np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (joined > 0).astype(np.uint8), 8
        )
        near = cv2.dilate(white.astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
        blue_d = cv2.dilate(blue.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        for idx in range(1, count):
            x, y, bw, bh, area = (int(v) for v in stats[idx])
            if area < 18 or bw < 16:
                continue
            comp = labels == idx
            touch = int(np.count_nonzero(comp & blue_d))
            med_y = float(np.median(np.nonzero(comp)[0]))
            # A long strip on the wall line, with no bay paint, is the wall base.
            if touch < 6 and med_y < 0.50 * h and bw >= int(0.42 * w) and bh <= 16:
                continue
            found[np.logical_and(comp, near > 0)] = 255
        found[:y_top, :] = 0
        return found

    def process(self, bgr: np.ndarray, section: int = 0) -> VisionDebug:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        white = self._mask(hsv, 'white')
        yellow = self._mask(hsv, 'yellow')
        kernel = np.ones((3, 3), np.uint8)
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN, kernel)
        yellow = cv2.morphologyEx(yellow, cv2.MORPH_OPEN, kernel)
        # A bend shifts the edge by several pixels each row. Close rejoins
        # the thin diagonal that the open would otherwise break.
        white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, kernel)
        yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, kernel)
        white_horiz = self._horizontal_bars(white)
        yellow_horiz = self._horizontal_bars(yellow)
        # PARKING and DOOR still need the white cross marks. Steering still
        # ignores those marks: the edge search uses a mask with the bars removed.
        kept_white_marks = int(section) in (8, 10)
        white_edges = cv2.bitwise_and(white, cv2.bitwise_not(white_horiz))
        yellow_edges = cv2.bitwise_and(yellow, cv2.bitwise_not(yellow_horiz))
        if kept_white_marks:
            white_clean = white.copy()
            horiz = yellow_horiz.copy()
        else:
            white_clean = white_edges.copy()
            horiz = cv2.bitwise_or(white_horiz, yellow_horiz)
        yellow_clean = yellow_edges.copy()

        h, w = white.shape
        # Horizontal bars are measured on the full frame, then the crop hides
        # neighboring lane paint and the surroundings above and below the road.
        crop_top, crop_bot, crop_open, near_left, far_left, near_right, far_right = self.crop_window(h, w)
        self._apply_crop(
            white_clean, crop_top, crop_bot, crop_open, near_left, far_left, near_right, far_right
        )
        self._apply_crop(
            yellow_clean, crop_top, crop_bot, crop_open, near_left, far_left, near_right, far_right
        )
        self._apply_crop(
            white_edges, crop_top, crop_bot, crop_open, near_left, far_left, near_right, far_right
        )
        self._apply_crop(
            yellow_edges, crop_top, crop_bot, crop_open, near_left, far_left, near_right, far_right
        )
        self._apply_crop(
            horiz, crop_top, crop_bot, crop_open, near_left, far_left, near_right, far_right
        )
        if int(section) == 8:
            # Steering still ignores the white marks. The parking view keeps the
            # road-level white bar, including the near bar below the lane crop.
            if str(self.p.get('vision_profile', 'sim')) == 'real':
                # Real frames: keep the thin white road line. The older masks
                # also painted the pale floor and the blue bay.
                horiz = road_white_bars(hsv)
            else:
                horiz = cv2.bitwise_or(horiz, self._road_white_bars(hsv))
        y0 = crop_top
        y1 = crop_bot
        # A short visible segment can fall between sparse rows. Scan the crop.
        row_count = max(int(self.p.get('lane_rows', 10)), max(1, y1 - y0))
        rows = np.linspace(y0, max(y0, y1 - 1), num=row_count, dtype=int)
        value = hsv[:, :, 2]
        white_pts: List[Point] = []
        yellow_pts: List[Point] = []
        prev_white: Optional[float] = None
        prev_yellow: Optional[float] = None
        prev_white_y: Optional[int] = None
        prev_yellow_y: Optional[int] = None
        max_jump = float(self.p.get('edge_track_jump_px', 22.0)) * (w / 640.0)
        # Walk from the near row upward so a bend is followed from the edge
        # already under the camera, instead of a fixed half-frame gate.
        for y in sorted((int(v) for v in rows), reverse=True):
            x_lo, x_hi = self._row_crop_x(
                y, crop_top, crop_open, near_left, far_left, near_right, far_right
            )
            # A wide horizontal bar on this row is a stop or cross mark, not the road edge.
            crop_w = max(x_hi - x_lo, 1)
            bar_cover = float(np.count_nonzero(white_horiz[y, x_lo:x_hi]))
            bar_cover += float(np.count_nonzero(yellow_horiz[y, x_lo:x_hi]))
            if bar_cover > 0.22 * crop_w:
                continue
            white_cands = self._white_candidates(
                white_edges, value, y, x_lo, x_hi, prev_white is not None
            )
            yellow_cands = self._yellow_candidates(
                yellow_edges, value, y, x_lo, x_hi, prev_yellow is not None
            )
            white_gap = 1 if prev_white_y is None else max(1, prev_white_y - y)
            yellow_gap = 1 if prev_yellow_y is None else max(1, prev_yellow_y - y)
            wx = self._follow_edge(
                white_cands, prev_white, max_jump + 3.5 * (white_gap - 1), True
            )
            yx = self._follow_edge(
                yellow_cands, prev_yellow, max_jump + 3.5 * (yellow_gap - 1), False
            )
            if wx is not None:
                white_pts.append((wx, float(y)))
                prev_white = wx
                prev_white_y = y
            if yx is not None:
                yellow_pts.append((yx, float(y)))
                prev_yellow = yx
                prev_yellow_y = y

        min_pts = int(self.p.get('min_fit_points', 3))
        white_fit = _fit(white_pts, min_pts)
        yellow_fit = _fit(yellow_pts, min_pts)
        scale_x = w / 640.0
        ref_white = LineFit(
            float(self.p['ref_white_x0']) * scale_x,
            float(self.p['ref_white_slope']) * scale_x,
            [],
            True,
        )
        ref_yellow = LineFit(
            float(self.p['ref_yellow_x0']) * scale_x,
            float(self.p['ref_yellow_slope']) * scale_x,
            [],
            True,
        )
        near_y = int(h * float(self.p.get('near_row_frac', 0.62)))
        near_y = int(min(max(near_y, y0), max(y0, y1 - 1)))

        heading = 0.0
        lateral = 0.0
        used_white = False
        used_yellow = False
        yellow_agrees: Optional[bool] = None
        reasons: List[str] = []

        slope_norm = float(self.p.get('slope_norm', 1.20))
        lat_norm = float(self.p.get('lateral_norm_px', 80.0)) * scale_x
        heading_gain = float(self.p.get('heading_gain', 0.55))
        lateral_gain = float(self.p.get('lateral_gain', 0.90))
        center_norm = float(self.p.get('center_heading_norm_px', 40.0)) * scale_x

        def _row_on_fit(fit: LineFit, wanted: int) -> int:
            if not fit.points:
                return wanted
            ys = [pt[1] for pt in fit.points]
            return int(min(max(wanted, min(ys)), max(ys)))

        white_heading = 0.0
        white_lateral = 0.0
        yellow_heading = 0.0
        yellow_lateral = 0.0
        white_row = _row_on_fit(white_fit, near_y)
        yellow_row = _row_on_fit(yellow_fit, near_y)
        if white_fit.ok:
            used_white = True
            white_heading = (ref_white.slope - white_fit.slope) / max(slope_norm, 1e-3)
            white_lateral = (ref_white.x_at(white_row) - white_fit.x_at(white_row)) / max(lat_norm, 1.0)
            reasons.append(
                f'white slope={white_fit.slope:.3f} ref={ref_white.slope:.3f} '
                f'x@{white_row}={white_fit.x_at(white_row):.1f} refx={ref_white.x_at(white_row):.1f}'
            )
        if yellow_fit.ok:
            used_yellow = True
            yellow_heading = (ref_yellow.slope - yellow_fit.slope) / max(slope_norm, 1e-3)
            yellow_lateral = (ref_yellow.x_at(yellow_row) - yellow_fit.x_at(yellow_row)) / max(lat_norm, 1.0)
            reasons.append(
                f'yellow slope={yellow_fit.slope:.3f} ref={ref_yellow.slope:.3f} '
                f'x@{yellow_row}={yellow_fit.x_at(yellow_row):.1f} refx={ref_yellow.x_at(yellow_row):.1f}'
            )

        center_drift = 0.0
        if used_white and used_yellow:
            # Compare the lane center with the reference center. A spawn slope
            # is not reused as heading on another straight: the same camera can
            # see a different line slope while the car is still centered.
            ys_w = [pt[1] for pt in white_fit.points]
            ys_y = [pt[1] for pt in yellow_fit.points]
            lo = max(min(ys_w), min(ys_y))
            hi = min(max(ys_w), max(ys_y))
            if hi - lo >= 12.0:
                far_y = lo + 0.25 * (hi - lo)
                near_c = lo + 0.80 * (hi - lo)
            else:
                far_y = near_c = 0.5 * (lo + hi)
            mid_far = 0.5 * (white_fit.x_at(far_y) + yellow_fit.x_at(far_y))
            mid_near = 0.5 * (white_fit.x_at(near_c) + yellow_fit.x_at(near_c))
            ref_far = 0.5 * (ref_white.x_at(far_y) + ref_yellow.x_at(far_y))
            ref_near = 0.5 * (ref_white.x_at(near_c) + ref_yellow.x_at(near_c))
            lateral = (ref_near - mid_near) / max(lat_norm, 1.0)
            center_drift = mid_near - mid_far
            heading = (center_drift - (ref_near - ref_far)) / max(center_norm, 1.0)
            yellow_agrees = abs(white_lateral - yellow_lateral) < 0.55
            near_y = int(near_c)
            reasons.append(
                f'lane center {mid_far:.1f}->{mid_near:.1f} ref {ref_far:.1f}->{ref_near:.1f}'
            )
            if yellow_agrees:
                reasons.append('yellow cross-check agrees')
            else:
                reasons.append('yellow cross-check disagrees; lane center kept')
        elif used_white:
            heading = white_heading
            lateral = white_lateral
            near_y = white_row
            reasons.append('white edge only')
        elif used_yellow:
            heading = yellow_heading
            lateral = yellow_lateral
            near_y = yellow_row
            reasons.append('white edge missing; yellow cross-check used')
        else:
            reasons.append('no road edge')

        slope_tol = float(self.p.get('straight_slope_tol', 0.85))
        going_straight = bool(
            used_white and abs(white_fit.slope - ref_white.slope) <= slope_tol
        )
        if used_white and used_yellow and abs(center_drift) <= 12.0:
            going_straight = True
        if going_straight:
            reasons.append('straight: white slope is close to the reference')
        elif used_white:
            reasons.append('not straight: white slope differs from the reference')

        raw = heading_gain * heading + lateral_gain * lateral
        if not used_white and not used_yellow:
            raw = 0.0

        curve_mode = False
        curve_turn = 0.0
        edge_hold = 0.0
        white_near_x: Optional[float] = None
        white_far_x: Optional[float] = None
        yellow_near_x: Optional[float] = None
        yellow_far_x: Optional[float] = None

        def _band(points: List[Point], y_lo: float, y_hi: float) -> Tuple[Optional[float], Optional[float]]:
            chosen = [pt for pt in points if y_lo <= pt[1] <= y_hi]
            if len(chosen) < 2:
                return None, None
            return (
                float(np.median([pt[0] for pt in chosen])),
                float(np.median([pt[1] for pt in chosen])),
            )

        split_y = float(crop_open)
        white_near_x, white_near_y = _band(white_pts, split_y, float(crop_bot))
        white_far_x, white_far_y = _band(white_pts, float(crop_top), split_y)
        yellow_near_x, yellow_near_y = _band(yellow_pts, split_y, float(crop_bot))
        yellow_far_x, yellow_far_y = _band(yellow_pts, float(crop_top), split_y)
        bends: List[float] = []
        if None not in (white_near_x, white_far_x, white_near_y, white_far_y):
            measured = white_far_x - white_near_x
            expected = ref_white.x_at(white_far_y) - ref_white.x_at(white_near_y)
            bends.append(measured - expected)
        if None not in (yellow_near_x, yellow_far_x, yellow_near_y, yellow_far_y):
            measured = yellow_far_x - yellow_near_x
            expected = ref_yellow.x_at(yellow_far_y) - ref_yellow.x_at(yellow_near_y)
            bends.append(measured - expected)
        travel = float(np.mean(bends)) if bends else 0.0
        bend_px = float(self.p.get('curve_travel_px', 18.0)) * scale_x
        # A turn starts only on FREE_MOVE, after the straight trial flag.
        # Seeing the next bend during SPEED_UP, BREAK, BUMPY_ROAD, or DOOR
        # is not permission to turn.
        free_move = int(section) in (3, 5, 7, 9, 11)
        bent = abs(travel) >= bend_px
        if free_move and bent and bends and (used_white or used_yellow):
            # Edge ribbon: compare how each visible edge travels from the near
            # band to the far band with the same travel on a straight reference.
            # A left bend puts the far edge left of that reference, so the turn
            # term is positive. This follows the edges, not a road center.
            curve_mode = True
            turn_norm = float(self.p.get('curve_turn_norm_px', 46.0)) * scale_x
            curve_turn = -travel / max(turn_norm, 1.0)
            holds: List[float] = []
            if white_near_x is not None and white_near_y is not None:
                holds.append((ref_white.x_at(white_near_y) - white_near_x) / max(lat_norm, 1.0))
            if yellow_near_x is not None and yellow_near_y is not None:
                holds.append((ref_yellow.x_at(yellow_near_y) - yellow_near_x) / max(lat_norm, 1.0))
            edge_hold = float(np.mean(holds)) if holds else 0.0
            turn_gain = float(self.p.get('curve_turn_gain', 0.85))
            hold_gain = float(self.p.get('curve_hold_gain', 0.40))
            # A straight reference hold fights a bend, so it only trims the
            # near edge while the lookahead turn does the steering.
            if abs(curve_turn) > 0.20:
                hold_gain *= 0.45
            raw = turn_gain * curve_turn + hold_gain * edge_hold
            heading = curve_turn
            lateral = edge_hold
            going_straight = abs(curve_turn) < 0.18 and abs(edge_hold) < 0.25
            reasons.append(
                f'curve ribbon turn={curve_turn:+.3f} hold={edge_hold:+.3f} '
                f'travel={travel:+.1f}px section={int(section)}'
            )
            if white_near_x is not None and white_far_x is not None:
                reasons.append(f'white edge {white_near_x:.1f}->{white_far_x:.1f}')
            if yellow_near_x is not None and yellow_far_x is not None:
                reasons.append(f'yellow edge {yellow_near_x:.1f}->{yellow_far_x:.1f}')

        if str(self.p.get('vision_profile', 'sim')) == 'real' and int(section) not in (8, 10):
            # Real frames: the pale floor and the blue wall fill a global white
            # mask. Steer from the tracked tape ridges instead.
            yellow_track, white_track = track_lane(
                hsv, crop_top, crop_bot, yellow_s=max(55, int(self.p.get('yellow_s_low', 40)))
            )
            yellow_clean = np.zeros_like(yellow_clean)
            white_clean = np.zeros_like(white_clean)
            paint(yellow_clean, yellow_track)
            paint(white_clean, white_track)
            ridge_error, ridge_reason = ridge_steer(
                yellow_track, white_track, crop_top, crop_bot, w
            )
            raw = ridge_error
            used_yellow = len(yellow_track) >= 4
            used_white = len(white_track) >= 4
            yellow_pts = [(pt[0], float(y)) for y, pt in sorted(yellow_track.items())]
            white_pts = [(pt[0], float(y)) for y, pt in sorted(white_track.items())]
            yellow_fit = _fit(yellow_pts, min_pts)
            white_fit = _fit(white_pts, min_pts)
            reasons.append(ridge_reason)

        return VisionDebug(
            white_mask=white,
            yellow_mask=yellow,
            white_clean=white_clean,
            yellow_clean=yellow_clean,
            horiz_mask=horiz,
            white_fit=white_fit,
            yellow_fit=yellow_fit,
            ref_white=ref_white,
            ref_yellow=ref_yellow,
            near_y=near_y,
            heading_term=float(heading),
            lateral_term=float(lateral),
            raw_error=float(raw),
            going_straight=going_straight,
            used_white=used_white,
            used_yellow=used_yellow,
            yellow_agrees=yellow_agrees,
            marker_cx=self._marker_cx(bgr),
            bay_blue_left=self._bay_blue_left(hsv),
            bay_blue_bottom=self._bay_blue_bottom(hsv),
            bay_blue_center=self._bay_blue_center(hsv),
            bay_blue_cx=self._bay_blue_cx(hsv),
            reason='; '.join(reasons),
            crop_top=crop_top,
            crop_bottom=crop_bot,
            crop_near_left=near_left,
            crop_far_left=far_left,
            crop_near_right=near_right,
            crop_far_right=far_right,
            crop_open=crop_open,
            curve_mode=curve_mode,
            curve_turn=float(curve_turn),
            edge_hold=float(edge_hold),
            white_near_x=white_near_x,
            white_far_x=white_far_x,
            yellow_near_x=yellow_near_x,
            yellow_far_x=yellow_far_x,
            kept_white_marks=kept_white_marks,
            section=int(section),
        )
