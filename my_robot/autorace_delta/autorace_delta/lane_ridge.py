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


def track_yellow(rows, y0: int, y1: int, width: int = 640) -> Track:
    chosen: Track = {}
    prev = None
    for y in range(y1 - 1, y0 - 1, -1):
        cands = [c for c in rows.get(y, []) if c[0] < 0.62 * width]
        if not cands:
            continue
        if prev is None:
            if y < y0 + 0.45 * (y1 - y0) and not chosen:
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
            if y < y0 + 0.40 * (y1 - y0) and not chosen:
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


def ridge_steer(yellow: Track, white: Track, y0: int, y1: int, width: int) -> Tuple[float, str]:
    """Near lane center plus the bend ahead. Positive means turn left."""
    ys = sorted(set(yellow) | set(white))
    if len(ys) < 4:
        return 0.0, 'ridge: too few edge rows'
    split = ys[len(ys) // 2]
    yn = band_x(yellow, split, y1)
    yf = band_x(yellow, y0, split)
    wn = band_x(white, split, y1)
    wf = band_x(white, y0, split)

    # Yellow only. A straight yellow already walks right as it goes away.
    # A shrinking half-lane would turn that perspective into a false right steer.
    if wn is None and wf is None and yn is not None:
        near_term = -((yn - 48.0) / 150.0)
        far_term = 0.0 if yf is None else -((yf - 168.0) / 170.0)
        error = float(np.clip(0.62 * near_term + 0.55 * far_term, -1.0, 1.0))
        return error, (
            f'ridge yellow only Yn={yn:.1f} '
            f'Yf={"none" if yf is None else f"{yf:.1f}"}'
        )

    def center(yx, wx, y_lo, y_hi):
        half = half_at(0.5 * (y_lo + y_hi), y0, y1, width)
        if yx is not None and wx is not None and wx - yx > 40:
            return 0.5 * (yx + wx)
        if wx is not None:
            return wx - half
        if yx is not None:
            return yx + half
        return None

    c_near = center(yn, wn, split, y1)
    c_far = center(yf, wf, y0, split)
    if c_near is None:
        c_near = center(band_x(yellow, y0, y1), band_x(white, y0, y1), y0, y1)
    if c_near is None:
        return 0.0, 'ridge: no lane center'
    if c_far is None:
        c_far = c_near
    lateral = -(c_near - width * 0.5) / (width * 0.5)
    drift = c_near - c_far
    bend = 0.0 if abs(drift) < 36.0 else float(np.clip(drift / 130.0, -1.0, 1.0))
    error = float(np.clip(0.75 * lateral + 0.90 * bend, -1.0, 1.0))
    # Far yellow missing: the half-lane center hides a left bend that the
    # white edge itself still shows. A straight white loses less than 145 px.
    if yf is None and wn is not None and wf is not None:
        travel = wf - wn
        if travel <= -145.0 and error < 0.40:
            bend = float(np.clip((-travel - 120.0) / 50.0, 0.0, 1.0))
            error = float(np.clip(0.55 * lateral + 0.95 * bend, -1.0, 1.0))
    return error, (
        f'ridge center {c_near:.1f}->{c_far:.1f} drift={drift:.1f} bend={bend:+.2f}'
    )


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
