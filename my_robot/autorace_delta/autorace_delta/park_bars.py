"""Road-level white parking marks for the real camera.

A parking mark is a thin white ridge that drops onto dark asphalt or blue bay
paint. Ceiling, pale floor, and glass glare stay bright and are rejected.
"""

from __future__ import annotations

import cv2
import numpy as np


def _runs(xs, gap=2):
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


def road_line(hsv):
    h, w = hsv.shape[:2]
    val = hsv[:, :, 2].astype(np.int16)
    sat = hsv[:, :, 1]
    hue = hsv[:, :, 0]
    blue = (hue >= 90) & (hue <= 132) & (sat >= 70) & (val >= 50) & (val <= 210)
    blue_soft = (hue >= 90) & (hue <= 132) & (sat >= 40) & (val >= 50) & (val <= 200)
    yellow = (hue >= 10) & (hue <= 42) & (sat >= 45) & (val >= 100)
    y_top = 206
    y_bot = min(h, 400)
    paint = (val >= 158) & (sat <= 70) & ~blue & ~yellow

    vpeak = np.zeros((h, w), np.uint8)
    for x in range(w):
        y = y_top
        while y < y_bot:
            if not paint[y, x]:
                y += 1
                continue
            y0 = y
            while y < y_bot and paint[y, x]:
                y += 1
            y1 = y - 1
            peak = y0 + int(np.argmax(val[y0:y1 + 1, x]))
            mark = int(val[peak, x])
            core0 = peak
            while core0 > y0 and int(val[core0 - 1, x]) >= mark - 16:
                core0 -= 1
            core1 = peak
            while core1 < y1 and int(val[core1 + 1, x]) >= mark - 16:
                core1 += 1
            thick = core1 - core0 + 1
            near = peak >= 300
            if thick < 2 or thick > (22 if near else 11):
                continue
            ya = max(0, core0 - 4)
            yb = min(h - 1, core1 + 4)
            above = int(val[ya, x])
            below = int(val[yb, x])
            down = (mark >= below + 16 and below <= 168) or (bool(blue[yb, x]) and mark >= below + 10)
            up = mark >= above + 12 or bool(blue[ya, x]) or near
            if down and up:
                vpeak[core0:core1 + 1, x] = 255

    found = np.zeros((h, w), np.uint8)
    for y in range(y_top, y_bot):
        for a, b in _runs(np.flatnonzero(vpeak[y] > 0), 5):
            if b - a + 1 >= (24 if y >= 300 else 30):
                found[y, a:b + 1] = 255

    for y in range(y_top, y_bot):
        row = val[y]
        for x in range(1, w - 1):
            if not paint[y, x]:
                continue
            mark = int(row[x])
            if mark < int(row[x - 1]) or mark < int(row[x + 1]):
                continue
            a = x
            while a > 0 and paint[y, a - 1] and int(row[a - 1]) >= mark - 18:
                a -= 1
            b = x
            while b < w - 1 and paint[y, b + 1] and int(row[b + 1]) >= mark - 18:
                b += 1
            width = b - a + 1
            near = y >= 300
            if width < 2 or width > (22 if near else 14):
                continue
            left = int(np.median(row[max(0, a - 8):a])) if a >= 2 else mark
            right = int(np.median(row[b + 1:min(w, b + 9)])) if b + 2 < w else mark
            dark_l = left <= 165 and mark >= left + 16
            dark_r = right <= 165 and mark >= right + 16
            blue_l = a >= 1 and bool(np.any(blue[y, max(0, a - 4):a])) and mark >= left + 10
            blue_r = b + 1 < w and bool(np.any(blue[y, b + 1:min(w, b + 5)])) and mark >= right + 10
            if not (dark_l or dark_r or blue_l or blue_r):
                continue
            span_l = int(np.count_nonzero(paint[y, max(0, a - 20):a]))
            span_r = int(np.count_nonzero(paint[y, b + 1:min(w, b + 21)]))
            if span_l >= 16 and span_r >= 16:
                continue
            found[y, a:b + 1] = 255

    bar = np.zeros((h, w), np.uint8)
    for y in range(y_top, min(y_bot, 280)):
        flags = np.zeros(w, dtype=bool)
        for x in range(w):
            if int(val[y, x]) < 188 or int(sat[y, x]) > 55 or yellow[y, x]:
                continue
            yb = min(h - 1, y + 7)
            if not blue_soft[yb, x]:
                continue
            if int(val[y, x]) < int(val[yb, x]) + 12:
                continue
            flags[x] = True
        for a, b in _runs(np.flatnonzero(flags), 4):
            if b - a + 1 >= 48:
                bar[y, a:b + 1] = 255
    bar_keep = np.zeros_like(bar)
    for x in range(w):
        ys = np.flatnonzero(bar[:, x] > 0)
        for a, b in _runs(ys, 1):
            if 1 <= (b - a + 1) <= 12:
                bar_keep[a:b + 1, x] = 255
    found = cv2.bitwise_or(found, bar_keep)

    found = cv2.morphologyEx(found, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((found > 0).astype(np.uint8), 8)
    clean = np.zeros_like(found)
    for idx in range(1, count):
        _x, yy, bw, bh, area = (int(v) for v in stats[idx])
        if area < 18:
            continue
        comp = labels == idx
        thicks = [int(np.count_nonzero(comp[:, x])) for x in np.flatnonzero(comp.any(axis=0))[::2]]
        widths = [int(np.count_nonzero(comp[y])) for y in np.flatnonzero(comp.any(axis=1))[::2]]
        med_t = float(np.median(thicks)) if thicks else 99.0
        med_w = float(np.median(widths)) if widths else 99.0
        horiz = bw >= 24 and med_t <= (20.0 if yy >= 300 else 12.0)
        diag = bh >= 10 and med_w <= 16.0
        if horiz or diag:
            clean[comp] = 255
    clean[val < 150] = 0
    clean[:180] = 0
    clean[400:] = 0
    clean[blue] = 0
    clean[yellow] = 0

    kept = np.zeros_like(clean)
    ys, xs = np.nonzero(clean)
    for y, x in zip(ys, xs):
        mark = int(val[y, x])
        y0 = max(0, y - 6)
        y1 = min(h - 1, y + 6)
        x0 = max(0, x - 8)
        x1 = min(w - 1, x + 8)
        down = int(val[y1, x]) <= mark - 12 or bool(blue_soft[y1, x])
        up = int(val[y0, x]) <= mark - 12 or bool(blue_soft[y0, x])
        left = int(np.min(val[y, x0:x + 1])) <= mark - 14
        right = int(np.min(val[y, x:x1 + 1])) <= mark - 14
        if down or up or left or right or y >= 300:
            kept[y, x] = 255
    return kept


def thin(hsv, mask):
    h, w = mask.shape
    val = hsv[:, :, 2].astype(np.int16)
    sat = hsv[:, :, 1]
    hue = hsv[:, :, 0]
    blue = (hue >= 90) & (hue <= 132) & (sat >= 40) & (val <= 210)
    kept = np.zeros_like(mask)
    ys, xs = np.nonzero(mask)
    for y, x in zip(ys, xs):
        if y < 180 or y >= 400:
            continue
        mark = int(val[y, x])
        near_blue = bool(np.any(blue[max(0, y - 3):min(h, y + 10), max(0, x - 4):min(w, x + 5)]))
        y0 = y
        while y0 > 0 and mask[y0 - 1, x]:
            y0 -= 1
        y1 = y
        while y1 + 1 < h and mask[y1 + 1, x]:
            y1 += 1
        thick = y1 - y0 + 1
        yb = min(h - 1, y1 + 5)
        ya = max(0, y0 - 5)
        drop_below = int(val[yb, x]) <= mark - 12 or bool(blue[yb, x])
        drop_above = int(val[ya, x]) <= mark - 12 or bool(blue[ya, x])
        left = int(np.min(val[y, max(0, x - 12):x + 1]))
        right = int(np.min(val[y, x:min(w, x + 13)]))
        side = left <= mark - 16 or right <= mark - 16
        if y < 250 and thick > 6:
            if y < y1 - 2:
                continue
            if not (drop_below or near_blue):
                continue
        if y < 280 and not near_blue:
            plateau = int(val[max(0, y - 6), x]) >= 184 and int(val[min(h - 1, y + 6), x]) >= 184
            if plateau and not side:
                continue
            if not drop_below and not side:
                continue
        if y >= 300 or drop_below or drop_above or side or near_blue:
            kept[y, x] = 255

    closed = cv2.morphologyEx(kept, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((closed > 0).astype(np.uint8), 8)
    out = np.zeros_like(kept)
    for idx in range(1, count):
        _x, yy, bw, bh, area = (int(v) for v in stats[idx])
        if area < 24:
            continue
        comp = labels == idx
        cols = np.flatnonzero(comp.any(axis=0))
        thicks = [int(np.count_nonzero(comp[:, x])) for x in cols[::2]]
        med_t = float(np.median(thicks)) if thicks else 99.0
        if bw < 18 and bh < 12:
            continue
        if yy < 250 and med_t > 10 and bw < 80:
            continue
        out[np.logical_and(comp, kept > 0)] = 255
    out[:180] = 0
    out[400:] = 0
    return out


def _park38(hsv):
    return thin(hsv, road_line(hsv))



def floor_reject(hsv, mask):
    h, w = mask.shape
    val = hsv[:, :, 2].astype(np.int16)
    sat = hsv[:, :, 1]
    hue = hsv[:, :, 0]
    blue = (hue >= 90) & (hue <= 132) & (sat >= 40) & (val <= 210)
    kept = np.zeros_like(mask)
    ys, xs = np.nonzero(mask)
    for y, x in zip(ys, xs):
        if y < 180 or y >= 400:
            continue
        mark = int(val[y, x])
        y0 = y
        while y0 > 0 and mask[y0 - 1, x]:
            y0 -= 1
        y1 = y
        while y1 + 1 < h and mask[y1 + 1, x]:
            y1 += 1
        thick = y1 - y0 + 1
        yb = min(h - 1, y1 + 6)
        ya = max(0, y0 - 6)
        below = int(val[yb, x])
        above = int(val[ya, x])
        blue_below = bool(np.any(blue[y1:min(h, y1 + 8), max(0, x - 2):min(w, x + 3)]))
        blue_above = bool(np.any(blue[max(0, y0 - 8):y0 + 1, max(0, x - 2):min(w, x + 3)]))
        drop_below = below <= mark - 14 or blue_below
        drop_above = above <= mark - 14 or blue_above
        left = int(np.min(val[y, max(0, x - 14):x + 1]))
        right = int(np.min(val[y, x:min(w, x + 15)]))
        side = left <= mark - 18 or right <= mark - 18
        # Pale floor stays bright both ways. A road line drops.
        plateau = above >= 176 and below >= 176 and not blue_below and not blue_above
        if plateau and not side:
            continue
        if y < 290 and thick > 8 and not blue_below:
            continue
        if y < 260 and not (drop_below or blue_below) and not side:
            continue
        if y >= 300 or drop_below or drop_above or side or blue_below:
            kept[y, x] = 255

    closed = cv2.morphologyEx(kept, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((closed > 0).astype(np.uint8), 8)
    out = np.zeros_like(kept)
    blue_d = cv2.dilate(blue.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    for idx in range(1, count):
        _x, yy, bw, bh, area = (int(v) for v in stats[idx])
        if area < 20:
            continue
        comp = labels == idx
        cols = np.flatnonzero(comp.any(axis=0))
        thicks = [int(np.count_nonzero(comp[:, x])) for x in cols[::2]]
        med_t = float(np.median(thicks)) if thicks else 99.0
        touch_blue = int(np.count_nonzero(comp & blue_d))
        # Wide floor patches are thick. A road line stays thin.
        if yy < 280 and med_t > 9 and touch_blue < 8:
            continue
        if bw < 16 and bh < 10:
            continue
        if yy < 250 and med_t > 11 and bw < 90 and touch_blue < 8:
            continue
        out[np.logical_and(comp, kept > 0)] = 255
    out[:180] = 0
    out[400:] = 0
    return out


def _park39(hsv):
    return floor_reject(hsv, _park38(hsv))


def _park41(hsv):
    mask = _park39(hsv)
    h, w = mask.shape
    val = hsv[:, :, 2].astype(np.int16)
    sat = hsv[:, :, 1]
    hue = hsv[:, :, 0]
    blue = (hue >= 90) & (hue <= 132) & (sat >= 40) & (val <= 210)
    kept = np.zeros_like(mask)
    ys, xs = np.nonzero(mask)
    for y, x in zip(ys, xs):
        mark = int(val[y, x])
        y0 = y
        while y0 > 0 and mask[y0 - 1, x]:
            y0 -= 1
        y1 = y
        while y1 + 1 < h and mask[y1 + 1, x]:
            y1 += 1
        thick = y1 - y0 + 1
        below = int(val[min(h - 1, y1 + 5), x])
        above = int(val[max(0, y0 - 5), x])
        blue_near = bool(np.any(blue[max(0, y0 - 4):min(h, y1 + 8), max(0, x - 3):min(w, x + 4)]))
        drop = below <= mark - 12 or above <= mark - 12 or blue_near
        # A far floor band is thick and stays bright. Keep the lower rim only
        # when that rim drops onto darker road or blue paint.
        if y < 290 and thick > 7 and not blue_near:
            if y < y1 - 2:
                continue
            if not drop:
                continue
        if y < 270 and not drop and not blue_near:
            continue
        kept[y, x] = 255

    closed = cv2.morphologyEx(kept, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((closed > 0).astype(np.uint8), 8)
    out = np.zeros_like(kept)
    blue_d = cv2.dilate(blue.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    for idx in range(1, count):
        _x, yy, bw, bh, area = (int(v) for v in stats[idx])
        if area < 16:
            continue
        comp = labels == idx
        cols = np.flatnonzero(comp.any(axis=0))
        thicks = [int(np.count_nonzero(comp[:, x])) for x in cols[::2]]
        med_t = float(np.median(thicks)) if thicks else 99.0
        touch = int(np.count_nonzero(comp & blue_d))
        if yy < 280 and med_t > 8 and touch < 6 and bw < 160:
            continue
        if bw < 14 and bh < 8:
            continue
        out[np.logical_and(comp, kept > 0)] = 255
    out[:180] = 0
    out[400:] = 0
    return out


def _park42(hsv):
    mask = _park41(hsv)
    h, w = mask.shape
    val = hsv[:, :, 2].astype(np.int16)
    sat = hsv[:, :, 1]
    hue = hsv[:, :, 0]
    blue = (hue >= 90) & (hue <= 132) & (sat >= 40) & (val <= 210)
    pale = (val >= 168) & (sat <= 48) & ~blue
    kept = np.zeros_like(mask)
    ys, xs = np.nonzero(mask)
    for y, x in zip(ys, xs):
        if y < 180 or y >= 400:
            continue
        mark = int(val[y, x])
        y0 = y
        while y0 > 0 and mask[y0 - 1, x]:
            y0 -= 1
        y1 = y
        while y1 + 1 < h and mask[y1 + 1, x]:
            y1 += 1
        thick = y1 - y0 + 1
        above = int(val[max(0, y0 - 5), x])
        below = int(val[min(h - 1, y1 + 5), x])
        blue_near = bool(np.any(blue[max(0, y0 - 6):min(h, y1 + 8), max(0, x - 3):min(w, x + 4)]))
        left = int(np.min(val[y, max(0, x - 10):x + 1]))
        right = int(np.min(val[y, x:min(w, x + 11)]))
        side = left <= mark - 16 or right <= mark - 16
        drop = below <= mark - 14 or above <= mark - 14 or blue_near
        # Pale floor stays bright and wide. A road line is a thin ridge.
        if y < 300 and pale[y, x] and not blue_near:
            if thick > 5 and not side:
                continue
            if not drop and not side:
                continue
            # A floor band can be thin after the first filter and still sit
            # on a wide pale run. Keep it only if the paint drops beside it.
            pale_run = int(np.count_nonzero(pale[y, max(0, x - 18):min(w, x + 19)]))
            if pale_run >= 22 and not drop:
                continue
        kept[y, x] = 255

    closed = cv2.morphologyEx(kept, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((closed > 0).astype(np.uint8), 8)
    out = np.zeros_like(kept)
    blue_d = cv2.dilate(blue.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    for idx in range(1, count):
        _x, yy, bw, bh, area = (int(v) for v in stats[idx])
        if area < 14:
            continue
        comp = labels == idx
        cols = np.flatnonzero(comp.any(axis=0))
        thicks = [int(np.count_nonzero(comp[:, x])) for x in cols[::2]]
        med_t = float(np.median(thicks)) if thicks else 99.0
        touch = int(np.count_nonzero(comp & blue_d))
        pale_frac = float(np.count_nonzero(comp & pale)) / float(max(area, 1))
        if yy < 290 and med_t > 7 and touch < 8 and pale_frac > 0.55:
            continue
        if bw < 12 and bh < 8:
            continue
        # Far wall-base strips sit high and stay pale, with no bay paint.
        if yy < 236 and touch < 6 and pale_frac > 0.4 and med_t > 4:
            continue
        out[np.logical_and(comp, kept > 0)] = 255
    out[:180] = 0
    out[400:] = 0
    return out


def _park44(hsv):
    base = _park42(hsv)
    h, w = base.shape
    val = hsv[:, :, 2].astype(np.int16)
    sat = hsv[:, :, 1]
    hue = hsv[:, :, 0]
    blue = (hue >= 90) & (hue <= 132) & (sat >= 40) & (val <= 210)
    blue_d = cv2.dilate(blue.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    kept = np.zeros_like(base)
    for x in range(w):
        y = 180
        while y < min(h, 400):
            if base[y, x] == 0:
                y += 1
                continue
            y0 = y
            while y < min(h, 400) and base[y, x]:
                y += 1
            y1 = y - 1
            thick = y1 - y0 + 1
            seg = val[y0:y1 + 1, x]
            peak = int(np.argmax(seg))
            mark = int(seg[peak])
            blue_near = bool(np.any(blue_d[max(0, y0 - 3):min(h, y1 + 5), max(0, x - 2):min(w, x + 3)]))
            below = int(val[min(h - 1, y1 + 4), x])
            above = int(val[max(0, y0 - 4), x])
            # Thin paint, or paint sitting on the blue bay, stays.
            limit = 5 if y0 < 300 else 8
            if thick <= limit or (blue_near and thick <= limit + 3):
                kept[y0:y1 + 1, x] = 255
                continue
            # A floor band is thick. Keep the bright rim that drops onto the road
            # or the blue bay, not the pale interior.
            if below <= mark - 12 or bool(blue_d[min(h - 1, y1 + 3), x]):
                kept[max(y0, y1 - 2):y1 + 1, x] = 255
            elif above <= mark - 12 or bool(blue_d[max(0, y0 - 3), x]):
                kept[y0:min(y1, y0 + 2) + 1, x] = 255
            else:
                py = y0 + peak
                kept[max(y0, py - 1):min(y1, py + 1) + 1, x] = 255

    # Drop isolated rim pixels that never join a horizontal line.
    joined = np.zeros_like(kept)
    for y in range(180, min(h, 400)):
        xs = np.flatnonzero(kept[y] > 0)
        if xs.size == 0:
            continue
        start = prev = int(xs[0])
        runs = []
        for x in xs[1:]:
            xi = int(x)
            if xi <= prev + 3:
                prev = xi
            else:
                runs.append((start, prev))
                start = prev = xi
        runs.append((start, prev))
        for a, b in runs:
            if b - a + 1 >= 8 or bool(np.any(blue_d[y, a:b + 1])):
                joined[y, a:b + 1] = 255
    # Diagonal bay edges walk sideways. Restore short runs that touch blue.
    for y in range(180, min(h, 400)):
        xs = np.flatnonzero((kept[y] > 0) & (joined[y] == 0) & blue_d[y])
        if xs.size:
            joined[y, xs] = 255
    joined[:180] = 0
    joined[400:] = 0
    return joined


def _park45(hsv):
    base = _park44(hsv)
    h, w = base.shape
    val = hsv[:, :, 2].astype(np.int16)
    sat = hsv[:, :, 1]
    hue = hsv[:, :, 0]
    blue = (hue >= 90) & (hue <= 132) & (sat >= 40) & (val <= 210)
    blue_d = cv2.dilate(blue.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    kept = np.zeros_like(base)
    ys, xs = np.nonzero(base)
    for y, x in zip(ys, xs):
        if blue_d[y, x]:
            kept[y, x] = 255
            continue
        mark = int(val[y, x])
        below = int(val[min(h - 1, y + 5), x])
        above = int(val[max(0, y - 5), x])
        # Pale floor stays bright on both sides. A road line drops onto asphalt.
        if y < 270 and above >= mark - 8 and below >= mark - 8:
            continue
        if y < 250 and below >= 168 and int(sat[min(h - 1, y + 5), x]) <= 40 and not blue_d[min(h - 1, y + 5), x]:
            # Still on the pale band. Keep only a pixel that is the lower rim.
            lower = int(val[min(h - 1, y + 8), x])
            if lower >= mark - 10:
                continue
        kept[y, x] = 255
    kept[:180] = 0
    kept[400:] = 0
    return kept


def _park46(hsv):
    base = _park45(hsv)
    h, w = base.shape
    val = hsv[:, :, 2].astype(np.int16)
    sat = hsv[:, :, 1]
    hue = hsv[:, :, 0]
    blue = (hue >= 90) & (hue <= 132) & (sat >= 40) & (val <= 210)
    kept = np.zeros_like(base)
    ys, xs = np.nonzero(base)
    for y, x in zip(ys, xs):
        mark = int(val[y, x])
        # Near bars are taller. Far floor is bright for many rows above the line.
        reach = 8 if y >= 300 else 3
        dropped = False
        for dy in range(1, reach + 1):
            yy = min(h - 1, y + dy)
            if int(val[yy, x]) <= mark - 12 or bool(blue[yy, x]):
                dropped = True
                break
        if y < 300 and not dropped:
            # Diagonal bay edges drop sideways onto blue or dark road.
            side = False
            for dx in (-4, -3, -2, 2, 3, 4):
                xx = x + dx
                if xx < 0 or xx >= w:
                    continue
                if int(val[y, xx]) <= mark - 16 or bool(blue[y, xx]):
                    side = True
                    break
            if not side:
                continue
        kept[y, x] = 255
    # Rejoin short gaps, then drop specks.
    closed = cv2.morphologyEx(kept, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((closed > 0).astype(np.uint8), 8)
    out = np.zeros_like(kept)
    for idx in range(1, count):
        _x, _y, bw, bh, area = (int(v) for v in stats[idx])
        if area < 12 or (bw < 10 and bh < 8):
            continue
        out[labels == idx] = 255
    out = cv2.bitwise_and(out, cv2.dilate(kept, np.ones((3, 3), np.uint8)))
    out[:180] = 0
    out[400:] = 0
    return out


def follow_white(hsv, mask):
    """Keep the white road line. Drop pale floor, blue bay fill, and wall glare."""
    h, w = mask.shape
    val = hsv[:, :, 2].astype(np.int16)
    sat = hsv[:, :, 1]
    hue = hsv[:, :, 0]
    blue = (hue >= 90) & (hue <= 132) & (sat >= 40) & (val <= 210)
    blue_d = cv2.dilate(blue.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    # Blue bay paint is not the white mark. White paint on the bay stays pale.
    mask = mask.copy()
    mask[blue & (sat >= 50) & (val <= 190)] = 0
    kept = np.zeros_like(mask)
    ys, xs = np.nonzero(mask)
    for y, x in zip(ys, xs):
        if y < 180 or y >= 400:
            continue
        mark = int(val[y, x])
        y0 = int(y)
        while y0 > 180 and mask[y0 - 1, x]:
            y0 -= 1
        y1 = int(y)
        while y1 + 1 < min(h, 400) and mask[y1 + 1, x]:
            y1 += 1
        thick = y1 - y0 + 1
        dropped = False
        reach = 8 if y >= 300 else 4
        for dy in range(1, reach + 1):
            yy = min(h - 1, y + dy)
            if int(val[yy, x]) <= mark - 14 or bool(blue[yy, x]):
                dropped = True
                break
        side = False
        for dx in (-6, -4, -3, 3, 4, 6):
            xx = int(x) + dx
            if 0 <= xx < w and (int(val[y, xx]) <= mark - 16 or bool(blue[y, xx])):
                side = True
                break
        below = int(val[min(h - 1, y1 + 4), x])
        above = int(val[max(0, y0 - 4), x])
        blue_near = bool(blue_d[y, x])
        # A floor band stays bright for many rows. Keep the rim that drops.
        limit = 10 if y >= 300 else 6
        if thick > limit and not (blue_near and thick <= limit + 3):
            if y < y1 - 2:
                continue
            if below > mark - 12 and not bool(blue[min(h - 1, y1 + 3), x]) and not side:
                continue
        if y < 250 and not dropped and not side and not blue_near:
            continue
        if y < 280 and above >= mark - 8 and below >= mark - 8 and not side and not blue_near:
            continue
        # A far floor band sits above the road line. Eight rows down it is still pale.
        if y < 248 and not blue_near:
            farther = int(val[min(h - 1, y + 8), x])
            if farther >= mark - 10 and not bool(blue[min(h - 1, y + 6), x]):
                continue
        kept[y, x] = 255

    closed = cv2.morphologyEx(kept, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((closed > 0).astype(np.uint8), 8)
    out = np.zeros_like(kept)
    for idx in range(1, count):
        _x, yy, bw, bh, area = (int(v) for v in stats[idx])
        if area < 14 or (bw < 10 and bh < 8):
            continue
        comp = labels == idx
        touch = int(np.count_nonzero(comp & blue_d))
        if yy < 226 and touch < 8 and bw >= 40 and bh <= 12:
            ys2, xs2 = np.nonzero(comp)
            drops = 0
            for y2, x2 in zip(ys2[::3], xs2[::3]):
                mark = int(val[y2, x2])
                if int(val[min(h - 1, y2 + 5), x2]) <= mark - 14:
                    drops += 1
            if drops < 4:
                continue
        out[np.logical_and(comp, kept > 0)] = 255
    out[:180] = 0
    out[400:] = 0
    return out


def road_white_bars(hsv):
    return follow_white(hsv, _park46(hsv))


def clahe_l(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    return cv2.createCLAHE(3.0, (8, 8)).apply(lab[:, :, 0]).astype(np.int16)


def _smooth_track(chosen, max_jump=10):
    if len(chosen) < 12:
        return {}
    ys = sorted(chosen)
    xs = np.array([chosen[y] for y in ys], dtype=np.float32)
    sm = xs.copy()
    for i in range(len(xs)):
        sm[i] = float(np.median(xs[max(0, i - 3):i + 4]))
    jumps = np.abs(np.diff(sm))
    if jumps.size and float(np.median(jumps)) > max_jump:
        return {}
    # Keep a smooth perspective line. Large residuals are floor glare.
    coeff = np.polyfit(np.array(ys, dtype=np.float32), sm, 1)
    pred = coeff[0] * np.array(ys, dtype=np.float32) + coeff[1]
    keep = np.abs(sm - pred) <= 12
    if int(np.count_nonzero(keep)) < 12:
        return {}
    return {int(ys[i]): int(round(sm[i])) for i in range(len(ys)) if keep[i]}


def recover_yellow(bgr, hsv, y0, y1):
    """Follow the left tape. Washed yellow keeps a warm hue at low saturation."""
    h, w = hsv.shape[:2]
    light = clahe_l(bgr)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    chosen = {}
    prev = None
    gap = 0
    y_start = min(h - 1, int(y1) + 8)
    for y in range(y_start, max(0, int(y0)) - 1, -1):
        if prev is None:
            x_lo, x_hi = 1, int(0.42 * w)
        else:
            x_lo = max(1, int(prev) - 20)
            x_hi = min(int(0.50 * w), int(prev) + 20)
        best = None
        for x in range(x_lo, max(x_lo + 1, x_hi)):
            warm = 8 <= int(hue[y, x]) <= 45 and int(sat[y, x]) >= 14 and int(val[y, x]) >= 70
            mark = int(light[y, x])
            right = int(np.median(light[y, min(w - 1, x + 6):min(w, x + 18)]))
            left = int(np.median(light[y, max(0, x - 12):max(1, x)])) if x >= 3 else mark
            rise = mark - right
            # The lane tape has dark asphalt on the right. Floor glare stays bright.
            if right > mark - 4 and not warm:
                continue
            if not warm and rise < 7:
                continue
            if not warm and int(val[y, x]) < 95:
                continue
            if not warm and int(sat[y, x]) > 55:
                continue
            wide = int(np.count_nonzero(light[y, max(0, x - 8):min(w, x + 9)] >= mark - 3))
            if wide > 18 and not warm:
                continue
            score = (28 if warm else 0) + 0.45 * int(sat[y, x]) + 0.5 * max(rise, 0)
            if prev is None:
                # Prefer the road-edge tape over a pale patch in the middle of the lane.
                score -= 0.01 * x
            else:
                score -= 0.55 * abs(x - prev)
            if best is None or score > best[0]:
                best = (score, x, warm)
        if best is None or (best[0] < 7 and not best[2]):
            gap += 1
            if prev is not None and gap > 12:
                break
            continue
        gap = 0
        chosen[y] = best[1]
        prev = best[1]
    track = {y: x for y, x in chosen.items() if int(y0) <= y < int(y1)}
    return _smooth_track(track, max_jump=10)


def recover_white(bgr, hsv, y0, y1):
    """Follow the right white tape. It is only a little brighter than the floor."""
    h, w = hsv.shape[:2]
    light = clahe_l(bgr)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2].astype(np.int16)
    chosen = {}
    prev = None
    gap = 0
    y_start = min(h - 1, int(y1) + 8)
    for y in range(y_start, max(0, int(y0)) - 1, -1):
        # Near rows sit toward the right edge. Far rows walk left with the lane.
        t = 0.0 if y1 <= y0 else (y - y0) / max(1, y1 - y0)
        if prev is None:
            x_lo = int((0.70 + 0.12 * t) * w)
            x_hi = w - 2
        else:
            x_lo = max(int(0.62 * w), int(prev) - 16)
            x_hi = min(w - 2, int(prev) + 16)
        best = None
        for x in range(x_lo, x_hi):
            if int(sat[y, x]) > 58:
                continue
            mark = int(light[y, x])
            left = int(np.median(light[y, max(0, x - 16):max(1, x - 4)]))
            right = int(np.median(light[y, min(w - 1, x + 3):min(w, x + 12)]))
            rise_l = mark - left
            if rise_l < 5:
                continue
            if right > mark + 10:
                continue
            wide = int(np.count_nonzero(light[y, max(0, x - 8):min(w, x + 9)] >= mark - 2))
            if wide > 16 and mark - right < 3:
                continue
            score = rise_l + 0.5 * max(mark - right, 0) + 0.03 * int(val[y, x])
            if prev is not None:
                score -= 0.55 * abs(x - prev)
            else:
                score += 0.015 * x
            if best is None or score > best[0]:
                best = (score, x)
        if best is None or best[0] < 6:
            gap += 1
            if prev is not None and gap > 8:
                break
            continue
        gap = 0
        chosen[y] = best[1]
        prev = best[1]
    track = {y: x for y, x in chosen.items() if int(y0) <= y < int(y1)}
    if track and float(np.median(list(track.values()))) < 0.68 * w:
        return {}
    return _smooth_track(track, max_jump=8)
