"""Real-camera lane ridges and the near/far steer that uses them.

Global white masks catch the pale floor and the blue wall. A road tape is a
local ridge: brighter than the asphalt beside it, and continuous from the
near row upward. Steering uses the lane center up close and the bend ahead.
Positive error means turn left.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

Track = Dict[int, Tuple[float, int, int]]


def _runs(xs: np.ndarray, gap: int = 3):
    runs = []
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


def ridge_rows(hsv: np.ndarray, y0: int, y1: int, yellow_s: int = 55):
    """Yellow and white ridge candidates on each crop row."""
    h, w = hsv.shape[:2]
    val = hsv[:, :, 2].astype(np.int16)
    sat = hsv[:, :, 1]
    hue = hsv[:, :, 0]
    yellow_rows = {}
    white_rows = {}
    y0 = int(max(0, y0))
    y1 = int(min(h, y1))
    for y in range(y0, y1):
        y_cands = []
        w_cands = []
        y_flags = (hue[y] >= 10) & (hue[y] <= 36) & (sat[y] >= yellow_s) & (val[y] >= 90)
        for a, b in _runs(np.flatnonzero(y_flags), 2):
            width = b - a + 1
            if width < 2 or width > 46 or a > int(0.62 * w):
                continue
            mark = float(np.median(val[y, a:b + 1]))
            left = float(np.median(val[y, max(0, a - 12):a])) if a >= 4 else mark - 20
            right = float(np.median(val[y, b + 1:min(w, b + 13)])) if b < w - 4 else mark
            if mark < left + 10 and mark < right + 10:
                continue
            # Left tape has the road on its right. A warm right edge does not.
            if b < w - 4 and right > mark - 8 and left < right:
                continue
            y_cands.append((0.5 * (a + b), a, b))
        w_flags = (val[y] >= 150) & (sat[y] <= 72)
        for a, b in _runs(np.flatnonzero(w_flags), 2):
            width = b - a + 1
            if width < 2 or width > 48:
                continue
            if float(np.median(sat[y, a:b + 1])) >= 58 and float(np.median(hue[y, a:b + 1])) <= 36:
                continue
            mark = float(np.median(val[y, a:b + 1]))
            if a < 4:
                continue
            left = float(np.median(val[y, max(0, a - 14):a]))
            if left > mark - 14:
                continue
            w_cands.append((0.5 * (a + b), a, b))
        yellow_rows[y] = y_cands
        white_rows[y] = w_cands
    return yellow_rows, white_rows


def _seed_row_ok(rows, y: int, y0: int, y1: int, yellow: bool, width: int) -> bool:
    """A far tape may seed the track only when the next rows stay on it."""
    need = 6
    prev = None
    seen = 0
    for yy in range(y, max(y0 - 1, y - 14), -1):
        cands = list(rows.get(yy, []))
        if yellow:
            cands = [c for c in cands if c[0] < 0.62 * width]
        if not cands:
            if seen:
                break
            continue
        pick = min(cands, key=lambda c: c[0]) if prev is None else min(cands, key=lambda c: abs(c[0] - prev))
        if prev is not None and abs(pick[0] - prev) > 34:
            break
        prev = pick[0]
        seen += 1
        if seen >= need:
            return True
    return False


def track_yellow(rows, y0: int, y1: int, width: int = 640) -> Track:
    chosen: Track = {}
    prev = None
    near_seed = y0 + 0.45 * (y1 - y0)
    for y in range(y1 - 1, y0 - 1, -1):
        cands = [c for c in rows.get(y, []) if c[0] < 0.62 * width]
        if not cands:
            continue
        if prev is None:
            if y < near_seed and not _seed_row_ok(rows, y, y0, y1, True, width):
                continue
            pick = min(cands, key=lambda c: c[0])
        else:
            pick = min(cands, key=lambda c: abs(c[0] - prev))
            if abs(pick[0] - prev) > 34:
                continue
        chosen[y] = pick
        prev = pick[0]
    return chosen


def track_white(rows, yellow: Track, y0: int, y1: int, width: int = 640) -> Track:
    chosen: Track = {}
    prev = None
    for y in range(y1 - 1, y0 - 1, -1):
        cands = list(rows.get(y, []))
        yx = yellow[y][0] if y in yellow else None
        if yx is not None:
            cands = [c for c in cands if c[0] > yx + 36]
        else:
            cands = [c for c in cands if c[0] > 0.42 * width]
        if not cands:
            continue
        if prev is None:
            near_seed = y0 + 0.40 * (y1 - y0)
            if y < near_seed and not _seed_row_ok(rows, y, y0, y1, False, width):
                continue
            pick = min(cands, key=lambda c: c[0])
        else:
            pick = min(cands, key=lambda c: abs(c[0] - prev))
            if abs(pick[0] - prev) > 34:
                continue
        chosen[y] = pick
        prev = pick[0]
    return chosen


def paint(mask: np.ndarray, chosen: Track) -> None:
    for y, (_x, a, b) in chosen.items():
        mask[y, a:b + 1] = 255


def track_lane(hsv: np.ndarray, y0: int, y1: int, yellow_s: int = 55):
    yellow_rows, white_rows = ridge_rows(hsv, y0, y1, yellow_s=yellow_s)
    width = int(hsv.shape[1])
    yellow = track_yellow(yellow_rows, y0, y1, width)
    white = track_white(white_rows, yellow, y0, y1, width)
    return yellow, white


def mask_track(mask: np.ndarray, y0: int, y1: int, yellow: bool, other: Optional[Track] = None) -> Track:
    """Rebuild a ridge track from a mask that already holds only the tape."""
    rows = {}
    h, w = mask.shape[:2]
    y0 = int(max(0, y0))
    y1 = int(min(h, y1))
    for y in range(y0, y1):
        cands = []
        for a, b in _runs(np.flatnonzero(mask[y] > 0), 2):
            if b - a + 1 < 1:
                continue
            cands.append((0.5 * (a + b), a, b))
        rows[y] = cands
    if yellow:
        return track_yellow(rows, y0, y1, w)
    return track_white(rows, other or {}, y0, y1, w)


def band_x(chosen: Track, y_lo: int, y_hi: int) -> Optional[float]:
    xs = [chosen[y][0] for y in chosen if y_lo <= y < y_hi]
    if len(xs) < 3:
        return None
    return float(np.median(xs))


def half_at(y: float, y0: int, y1: int, width: int) -> float:
    t = (float(y) - float(y0)) / float(max(y1 - y0, 1))
    return (0.20 + 0.16 * min(max(t, 0.0), 1.0)) * width


def _continuous(track: Track, y_lo: int, y_hi: int, min_rows: int = 5, max_gap: int = 12) -> bool:
    ys = sorted(y for y in track if y_lo <= y < y_hi)
    if len(ys) < min_rows:
        return False
    if ys[-1] - ys[0] < min_rows - 1:
        return False
    return max((b - a) for a, b in zip(ys, ys[1:])) <= max_gap


def pair_half_width(yellow: Track, white: Track, y0: int, y1: int, width: int) -> Optional[float]:
    """Half lane width from a valid near pair. None when the pair is not a lane."""
    split = y0 + (y1 - y0) // 2
    yn = band_x(yellow, split, y1)
    wn = band_x(white, split, y1)
    yf = band_x(yellow, y0, split)
    wf = band_x(white, y0, split)
    if yn is None or wn is None:
        return None
    if yn > 0.50 * width or wn < 0.52 * width or wn - yn < 40.0:
        return None
    yellow_rows = 4 if yn < 30.0 else 5
    if not _continuous(yellow, split, y1, min_rows=yellow_rows) or not _continuous(white, split, y1):
        return None
    if yf is not None and wf is not None and (wn - yn) + 8.0 < (wf - yf):
        return None
    return 0.5 * (wn - yn)


def ridge_steer(
    yellow: Track,
    white: Track,
    y0: int,
    y1: int,
    width: int,
    last_half: Optional[float] = None,
) -> Tuple[float, str]:
    """Near two-edge midpoint, or a moderate recovery when one edge is gone.

    Positive error means turn left. Half-width is not substituted while both
    edges form a valid pair.
    """
    split = y0 + max(y1 - y0, 1) // 2
    yn = band_x(yellow, split, y1)
    yf = band_x(yellow, y0, split)
    wn = band_x(white, split, y1)
    wf = band_x(white, y0, split)
    half = pair_half_width(yellow, white, y0, y1, width)
    cam = 0.5 * float(width)

    if half is not None and yn is not None and wn is not None:
        c_near = 0.5 * (yn + wn)
        lateral = -(c_near - cam) / max(cam, 1.0)
        heading = 0.0
        c_far = c_near
        if yf is not None and wf is not None and wf - yf > 40.0:
            c_far = 0.5 * (yf + wf)
            drift = c_near - c_far
            # A real curve walks the far edge along the same side. A jump
            # across the lane center is the neighboring arc.
            jumped = (wf < cam and wn > cam) or (yf > cam and yn < cam)
            if not jumped and abs(drift) >= 36.0:
                heading = float(np.clip(drift / 130.0, -1.0, 1.0))
                # A far bend must not reverse a clear near-center correction.
                if lateral * heading < 0.0 and abs(lateral) > 0.06:
                    heading *= 0.25
        error = float(np.clip(0.85 * lateral + 0.55 * heading, -1.0, 1.0))
        return error, (
            f'ridge pair center {c_near:.1f}->{c_far:.1f} lat={lateral:+.3f} '
            f'head={heading:+.3f} half={half:.1f}'
        )

    near_yellow = yn is not None and _continuous(yellow, split, y1, min_rows=4)
    near_white = wn is not None and _continuous(white, split, y1, min_rows=5)
    if near_yellow and near_white:
        # Both near edges exist, but they are not one lane. Do not invent a turn.
        return 0.0, 'ridge: pair rejected'

    use_half = float(last_half) if last_half is not None else half_at(0.5 * (split + y1), y0, y1, width)
    if wn is not None or (wf is not None and yn is None and yf is None):
        white_x = wn if wn is not None else wf
        if white_x is None or float(white_x) < 0.52 * width:
            return 0.0, 'ridge: white edge is not the right lane edge'
        expected = cam + use_half
        # Yellow edge lost: recover left. Keep the command moderate.
        error = 0.22
        if white_x is not None and abs(float(white_x) - expected) < 28.0:
            error = 0.08
        # Near center already close: do not boost a single-white bend.
        if white_x is not None and abs((float(white_x) - use_half) - cam) < 24.0:
            error = min(error, 0.10)
        return float(np.clip(error, 0.0, 0.28)), (
            f'ridge white only recover left Wx={float(white_x):.1f} half={use_half:.1f}'
        )
    if yn is not None or yf is not None:
        yellow_x = yn if yn is not None else yf
        if yellow_x is None or float(yellow_x) > 0.45 * width:
            return 0.0, 'ridge: yellow edge is not the left lane edge'
        expected = cam - use_half
        # White edge lost: recover right. Keep the command moderate.
        error = -0.22
        walks_right = yf is not None and yn is not None and yf > yn + 40.0
        if yellow_x is not None and float(yellow_x) < 70.0 and walks_right:
            # The left tape is still where a centered straight puts it.
            error = -0.06
        elif yellow_x is not None and abs(float(yellow_x) - expected) < 28.0:
            error = -0.08
        return float(np.clip(error, -0.28, 0.0)), (
            f'ridge yellow only recover right Yx={float(yellow_x):.1f} half={use_half:.1f}'
        )
    return 0.0, 'ridge: both edges lost'


def cross_bars(hsv: np.ndarray) -> np.ndarray:
    """Horizontal white bar on the road or across a blue bay.

    A bar is a short bright stack that drops onto blue paint or dark asphalt.
    Ceiling, pale floor, and glass glare do not drop onto the road.
    """
    h, w = hsv.shape[:2]
    val = hsv[:, :, 2].astype(np.int16)
    sat = hsv[:, :, 1]
    hue = hsv[:, :, 0]
    blue = (hue >= 90) & (hue <= 130) & (sat >= 40)
    bright = (val >= 165) & (sat <= 62)
    thin = np.zeros((h, w), np.uint8)
    y_top = int(0.46 * h)
    for x in range(w):
        y = y_top
        while y < h:
            if not bright[y, x]:
                y += 1
                continue
            ya = y
            while y < h and bright[y, x]:
                y += 1
            yb = y - 1
            thick = yb - ya + 1
            if thick < 2 or thick > 16:
                continue
            below = min(h - 1, yb + 4)
            mark = int(np.median(val[ya:yb + 1, x]))
            drop = mark - int(val[below, x])
            if drop < 16:
                continue
            below_blue = bool(blue[below, x])
            below_dark = int(val[below, x]) <= 140 and int(sat[below, x]) >= 18
            if not (below_blue or below_dark):
                continue
            thin[ya:yb + 1, x] = 255
    found = np.zeros((h, w), np.uint8)
    for y in range(y_top, h):
        xs = np.flatnonzero(thin[y] > 0)
        for a, b in _runs(xs, 6):
            if b - a + 1 >= 56:
                found[y, a:b + 1] = 255
    return found
