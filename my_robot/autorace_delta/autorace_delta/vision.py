"""Extract road-edge lines and compare them with a straight reference."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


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
    center_points: List[Point] = field(default_factory=list)
    curve_term: float = 0.0
    lookahead_term: float = 0.0
    used_center: bool = False
    crop_top: int = 0
    crop_bottom: int = 0
    crop_near_left: int = 0
    crop_far_left: int = 0
    crop_right: int = 0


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

    def _horizontal_bars(self, white: np.ndarray) -> np.ndarray:
        h, w = white.shape
        k = max(12, int(self.p.get('stop_bar_open_px', 28)))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, 3))
        horiz = cv2.morphologyEx(white, cv2.MORPH_OPEN, kernel)
        # Drop short leftovers. A stop or parking bar is wide.
        min_width = float(self.p.get('horiz_bar_width_frac', 0.28)) * w
        cleaned = np.zeros_like(horiz)
        for y in range(h):
            xs = np.flatnonzero(horiz[y] > 0)
            for a, b in _runs(xs, 4):
                if (b - a + 1) >= min_width:
                    cleaned[y, a:b + 1] = 255
        return cleaned

    def _param_frac(self, key: str, fallback: str, default: float) -> float:
        if key in self.p and self.p[key] is not None:
            return float(self.p[key])
        if fallback in self.p and self.p[fallback] is not None:
            return float(self.p[fallback])
        return float(default)

    def crop_window(self, h: int, w: int, section: int = 0) -> Tuple[int, int, int, int, int]:
        """Return crop_top, crop_bottom, near_left, far_left, right in pixels."""
        top_f = self._param_frac('crop_top_frac', 'roi_top_frac', 0.46)
        bot_f = self._param_frac('crop_bottom_frac', 'roi_bottom_frac', 0.70)
        left_f = float(self.p.get('crop_left_frac', 0.0))
        right_f = float(self.p.get('crop_right_frac', 1.0))
        far_f = float(self.p.get('crop_far_left_frac', left_f))
        if int(section) == 5:
            top_f = float(self.p.get('zigzag_crop_top_frac', self.p.get('zigzag_roi_top_frac', top_f)))
            left_f = float(self.p.get('zigzag_crop_left_frac', left_f))
            far_f = float(self.p.get('zigzag_crop_far_left_frac', far_f))
            bot_f = float(self.p.get('zigzag_crop_bottom_frac', bot_f))
            right_f = float(self.p.get('zigzag_crop_right_frac', right_f))
        top = int(round(h * min(max(top_f, 0.0), 0.95)))
        bot = int(round(h * min(max(bot_f, top_f + 0.02), 1.0)))
        near_left = int(round(w * min(max(left_f, 0.0), 0.45)))
        far_left = int(round(w * min(max(far_f, left_f), 0.55)))
        right = int(round(w * min(max(right_f, 0.55), 1.0)))
        if right <= far_left + 8:
            right = min(w, far_left + 8)
        return top, bot, near_left, far_left, right

    def _row_crop_x(self, y: int, top: int, bot: int, near_left: int, far_left: int, right: int) -> Tuple[int, int]:
        span = max(bot - top, 1)
        t = min(1.0, max(0.0, (float(y) - float(top)) / float(span)))
        left = int(round((1.0 - t) * far_left + t * near_left))
        return left, right

    def _apply_crop(
        self,
        mask: np.ndarray,
        top: int,
        bot: int,
        near_left: int,
        far_left: int,
        right: int,
    ) -> None:
        h, w = mask.shape
        mask[:top, :] = 0
        mask[bot:, :] = 0
        for y in range(top, min(bot, h)):
            left, x1 = self._row_crop_x(y, top, bot, near_left, far_left, right)
            if left > 0:
                mask[y, :left] = 0
            if x1 < w:
                mask[y, x1:] = 0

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
        max_w = int(self.p.get('max_line_width_px', 36))
        min_w = int(self.p.get('min_line_width_px', 3))
        dark = float(self.p.get('road_dark_v', 130))
        chosen = None
        for a, b in _runs(np.flatnonzero(white[y] > 0)):
            if a < x_lo or a >= x_hi:
                continue
            width = b - a + 1
            if width < min_w or width > max_w:
                continue
            left = max(0, a - 14)
            if a - left < 4:
                continue
            if float(np.median(value[y, left:a])) > dark:
                continue
            # Outer road edge stays on the right half while the car is on the lane.
            if a < int(0.38 * w):
                continue
            chosen = float(a)
        return chosen

    def _yellow_inner(
        self,
        yellow: np.ndarray,
        value: np.ndarray,
        y: int,
        x_lo: int = 0,
        x_hi: Optional[int] = None,
        white_x: Optional[float] = None,
    ) -> Optional[float]:
        w = yellow.shape[1]
        if x_hi is None:
            x_hi = w
        max_w = int(self.p.get('max_line_width_px', 36)) + 6
        min_w = int(self.p.get('min_line_width_px', 3))
        dark = float(self.p.get('road_dark_v', 130))
        chosen = None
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
            if b > int(0.62 * w):
                continue
            # A second yellow further left belongs to the next road section.
            # Keep the yellow closest to the current white edge.
            if white_x is not None and b >= white_x - 18.0:
                continue
            chosen = float(b)
        return chosen

    def _left_yellow(
        self,
        yellow: np.ndarray,
        value: np.ndarray,
        y: int,
        x_lo: int,
        x_hi: int,
    ) -> Optional[float]:
        w = yellow.shape[1]
        max_w = int(self.p.get('max_line_width_px', 36)) + 6
        min_w = int(self.p.get('min_line_width_px', 3))
        dark = float(self.p.get('road_dark_v', 130))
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
            return float(b)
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

    def process(self, bgr: np.ndarray, section: int = 0) -> VisionDebug:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        white = self._mask(hsv, 'white')
        yellow = self._mask(hsv, 'yellow')
        kernel = np.ones((3, 3), np.uint8)
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN, kernel)
        yellow = cv2.morphologyEx(yellow, cv2.MORPH_OPEN, kernel)
        horiz = self._horizontal_bars(white)
        white_clean = cv2.bitwise_and(white, cv2.bitwise_not(horiz))
        # Yellow brake bars are wide and horizontal. Remove those the same way.
        yellow_horiz = self._horizontal_bars(yellow)
        yellow_clean = cv2.bitwise_and(yellow, cv2.bitwise_not(yellow_horiz))

        h, w = white.shape
        crop_top, crop_bot, near_left, far_left, crop_right = self.crop_window(h, w, section)
        self._apply_crop(white_clean, crop_top, crop_bot, near_left, far_left, crop_right)
        self._apply_crop(yellow_clean, crop_top, crop_bot, near_left, far_left, crop_right)
        y0 = crop_top
        y1 = crop_bot
        # A short visible segment can fall between sparse rows. Scan the ROI.
        row_count = max(int(self.p.get('lane_rows', 10)), max(1, y1 - y0))
        rows = np.linspace(y0, max(y0, y1 - 1), num=row_count, dtype=int)
        value = hsv[:, :, 2]
        white_pts: List[Point] = []
        yellow_pts: List[Point] = []
        row_edges: List[Tuple[int, Optional[float], Optional[float]]] = []
        rejected_yellow = 0
        for y in rows:
            # A wide horizontal bar on this row is a stop or parking mark, not the road edge.
            if float(np.count_nonzero(horiz[y])) > 0.22 * w:
                continue
            x_lo, x_hi = self._row_crop_x(int(y), crop_top, crop_bot, near_left, far_left, crop_right)
            wx = self._white_inner(white_clean, value, int(y), x_lo, x_hi)
            yx = self._yellow_inner(yellow_clean, value, int(y), x_lo, x_hi, wx)
            left_yellow = self._left_yellow(yellow_clean, value, int(y), x_lo, x_hi)
            if yx is not None and left_yellow is not None and left_yellow < yx - 8.0:
                rejected_yellow += 1
            if wx is not None:
                white_pts.append((wx, float(y)))
            if yx is not None:
                yellow_pts.append((yx, float(y)))
            if wx is not None or yx is not None:
                row_edges.append((int(y), wx, yx))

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

        # Steer from the road center measured between the two edges.
        # A straight edge-to-reference compare fights a bend: the edges move
        # even while the car is still in the middle of the lane.
        center_points: List[Point] = []
        half_samples: List[float] = []
        pair_rows = 0
        for y, wx, yx in row_edges:
            if wx is not None and yx is not None and wx > yx + 18.0:
                half_samples.append(0.5 * (wx - yx))
                pair_rows += 1
        half_default = float(self.p.get('lane_half_width_px', 100.0)) * scale_x
        half_px = float(np.median(np.asarray(half_samples, dtype=np.float64))) if half_samples else half_default
        pair_half_y: List[float] = []
        pair_half_v: List[float] = []
        for y, wx, yx in row_edges:
            if wx is not None and yx is not None and wx > yx + 18.0:
                pair_half_y.append(float(y))
                pair_half_v.append(0.5 * (wx - yx))

        def _half_at(y: float) -> float:
            ref_half = 0.5 * (ref_white.x_at(y) - ref_yellow.x_at(y))
            # Lane width in the image shrinks with distance. A single median
            # half-width puts a far one-edge center on the wrong side of the lane.
            if len(pair_half_y) >= 2:
                half = float(np.interp(y, pair_half_y, pair_half_v))
            elif pair_half_v:
                half = float(pair_half_v[0])
            else:
                half = max(ref_half, half_default * 0.45)
            return max(half, 18.0 * scale_x)

        for y, wx, yx in row_edges:
            half = _half_at(float(y))
            if wx is not None and yx is not None and wx > yx + 18.0:
                center_points.append((0.5 * (wx + yx), float(y)))
            elif wx is not None:
                center_points.append((wx - half, float(y)))
            elif yx is not None:
                center_points.append((yx + half, float(y)))

        # Drop centers that left the image or jumped away from the lane.
        # A bad far row otherwise tilts the heading on a straight.
        cleaned: List[Point] = []
        for cx, cy in center_points:
            if 0.04 * w <= cx <= 0.96 * w:
                cleaned.append((cx, cy))
        if len(cleaned) >= min_pts:
            xs = np.asarray([pt[0] for pt in cleaned], dtype=np.float64)
            med = float(np.median(xs))
            mad = float(np.median(np.abs(xs - med))) + 1.0
            limit = max(42.0 * scale_x, 4.5 * mad)
            cleaned = [pt for pt in cleaned if abs(pt[0] - med) <= limit]
        if len(cleaned) >= min_pts:
            center_points = cleaned

        def _band_x(points: List[Point], y_lo: float, y_hi: float) -> float:
            xs = [pt[0] for pt in points if y_lo <= pt[1] <= y_hi]
            if not xs:
                xs = [pt[0] for pt in points]
            return float(np.median(np.asarray(xs, dtype=np.float64)))

        curve_term = 0.0
        lookahead_term = 0.0
        used_center = False
        min_center = max(3, min_pts)
        if len(center_points) >= min_center:
            used_center = True
            ys_c = [pt[1] for pt in center_points]
            lo_c = min(ys_c)
            hi_c = max(ys_c)
            span_c = max(hi_c - lo_c, 1.0)
            far_c = lo_c + 0.22 * span_c
            mid_c = lo_c + 0.52 * span_c
            near_c = lo_c + 0.82 * span_c
            band = max(6.0, 0.10 * span_c)
            # Median bands follow a bend. A straight fit cuts the curve and
            # then reports the car as centered while a wheel sits on the paint.
            mid_far = _band_x(center_points, far_c - band, far_c + band)
            mid_mid = _band_x(center_points, mid_c - band, mid_c + band)
            mid_near = _band_x(center_points, near_c - band, near_c + band)
            ref_far = 0.5 * (ref_white.x_at(far_c) + ref_yellow.x_at(far_c))
            ref_near = 0.5 * (ref_white.x_at(near_c) + ref_yellow.x_at(near_c))
            lat_norm_c = float(self.p.get('center_lateral_norm_px', self.p.get('lateral_norm_px', 80.0))) * scale_x
            head_norm_c = float(self.p.get('center_heading_norm_px', 40.0)) * scale_x
            curve_norm = float(self.p.get('curve_norm_px', 36.0)) * scale_x
            lateral = (ref_near - mid_near) / max(lat_norm_c, 1.0)
            heading = ((mid_near - mid_far) - (ref_near - ref_far)) / max(head_norm_c, 1.0)
            # Image y grows downward. A bend that moves the far center changes
            # the second difference of the sampled road center.
            curve_px = mid_near - 2.0 * mid_mid + mid_far
            curve_term = -curve_px / max(curve_norm, 1.0)
            lookahead_term = (ref_far - mid_far) / max(lat_norm_c, 1.0)
            center_drift = mid_near - mid_far
            near_y = int(near_c)
            center_heading_gain = float(self.p.get('center_heading_gain', heading_gain))
            center_lateral_gain = float(self.p.get('center_lateral_gain', lateral_gain))
            raw = center_heading_gain * heading + center_lateral_gain * lateral
            reasons.append(
                f'road center {mid_far:.1f}->{mid_near:.1f} ref {ref_far:.1f}->{ref_near:.1f} '
                f'pairs={pair_rows} half={half_px:.1f}'
            )
            if pair_rows >= min_center:
                reasons.append('center from both edges')
            elif used_white and not used_yellow:
                reasons.append('center from white edge and lane half-width')
            elif used_yellow and not used_white:
                reasons.append('center from yellow edge and lane half-width')
            going_straight = abs(center_drift) <= float(self.p.get('center_straight_px', 14.0))
            if going_straight:
                reasons.append('straight: road center stays near the reference')
            else:
                reasons.append('bend: road center shifts along the look-ahead')
        else:
            raw = heading_gain * heading + lateral_gain * lateral
            if not used_white and not used_yellow:
                raw = 0.0
            reasons.append('road center missing; edge fallback')

        reasons.append(
            f'crop y={y0}:{y1} x={far_left}:{near_left}->{crop_right}'
        )
        if rejected_yellow:
            reasons.append(f'rejected second yellow on {rejected_yellow} rows')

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
            center_points=center_points,
            curve_term=float(curve_term),
            lookahead_term=float(lookahead_term),
            used_center=used_center,
            crop_top=int(y0),
            crop_bottom=int(y1),
            crop_near_left=int(near_left),
            crop_far_left=int(far_left),
            crop_right=int(crop_right),
        )
