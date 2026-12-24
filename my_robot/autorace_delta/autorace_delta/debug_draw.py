"""Debug images. The trial does not read these topics."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from autorace_delta.lidar import LidarSituation
from autorace_delta.vision import LineFit, VisionDebug


def _color_mask(mask: np.ndarray, bgr: tuple[int, int, int]) -> np.ndarray:
    out = np.zeros((mask.shape[0], mask.shape[1], 3), np.uint8)
    out[mask > 0] = bgr
    return out


def _draw_fit(img: np.ndarray, fit: LineFit, color: tuple[int, int, int], y0: int, y1: int) -> None:
    if not fit.ok and not fit.points:
        if fit.slope == 0.0 and fit.x0 == 0.0:
            return
    p0 = (int(round(fit.x_at(y0))), int(y0))
    p1 = (int(round(fit.x_at(y1))), int(y1))
    cv2.line(img, p0, p1, color, 2)
    for x, y in fit.points:
        cv2.circle(img, (int(x), int(y)), 3, color, -1)


def _draw_crop(img: np.ndarray, vision: VisionDebug) -> None:
    h, w = img.shape[:2]
    y0 = int(vision.crop_top or int(0.42 * h))
    y1 = int(vision.crop_bottom or int(0.74 * h))
    y_open = int(vision.crop_open or y1)
    far_left = int(vision.crop_far_left)
    near_left = int(vision.crop_near_left)
    far_right = int(vision.crop_far_right or w)
    near_right = int(vision.crop_near_right or w)
    color = (255, 128, 0)
    cv2.line(img, (far_left, y0), (near_left, y_open), color, 1)
    cv2.line(img, (near_left, y_open), (near_left, y1), color, 1)
    cv2.line(img, (far_right - 1, y0), (near_right - 1, y_open), color, 1)
    cv2.line(img, (near_right - 1, y_open), (near_right - 1, y1), color, 1)
    cv2.line(img, (far_left, y0), (far_right - 1, y0), color, 1)
    cv2.line(img, (near_left, y1), (near_right - 1, y1), color, 1)


def overlay_image(
    bgr: np.ndarray,
    vision: VisionDebug,
    error: float,
    section: int,
    park_status: int,
    reason: str,
) -> np.ndarray:
    img = bgr.copy()
    h, _w = img.shape[:2]
    y0 = int(vision.crop_top or int(0.42 * h))
    y1 = int(vision.crop_bottom or int(0.74 * h))
    _draw_crop(img, vision)
    _draw_fit(img, vision.ref_white, (0, 255, 255), y0, y1)
    _draw_fit(img, vision.white_fit, (255, 255, 255), y0, y1)
    _draw_fit(img, vision.ref_yellow, (0, 180, 255), y0, y1)
    _draw_fit(img, vision.yellow_fit, (0, 220, 255), y0, y1)
    if vision.curve_mode:
        for near_x, far_x, color in (
            (vision.white_near_x, vision.white_far_x, (255, 255, 255)),
            (vision.yellow_near_x, vision.yellow_far_x, (0, 220, 255)),
        ):
            if near_x is None or far_x is None:
                continue
            cv2.arrowedLine(
                img,
                (int(round(near_x)), int(vision.near_y)),
                (int(round(far_x)), int(y0 + 8)),
                color,
                2,
                tipLength=0.08,
            )
    cv2.line(img, (0, vision.near_y), (img.shape[1] - 1, vision.near_y), (80, 80, 80), 1)
    if 'turn TURN' in reason or 'turn ZIGZAG' in reason:
        mode = 'white-only turn'
    elif vision.curve_mode:
        mode = 'curve'
    else:
        mode = 'straight'
    lines = [
        f'C_Section={section} err={error:+.3f} park={park_status} {mode}',
        (
            f'straight={vision.going_straight} heading={vision.heading_term:+.3f} '
            f'lat={vision.lateral_term:+.3f} turn={vision.curve_turn:+.3f} hold={vision.edge_hold:+.3f}'
        ),
        reason[:140],
    ]
    y = 18
    for text in lines:
        cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)
        y += 16
    return img


def stages_image(vision: VisionDebug) -> np.ndarray:
    white = _color_mask(vision.white_mask, (220, 220, 220))
    yellow = _color_mask(vision.yellow_mask, (0, 220, 255))
    horiz = _color_mask(vision.horiz_mask, (0, 0, 255))
    clean = _color_mask(vision.white_clean, (255, 255, 255))
    clean[vision.yellow_clean > 0] = (0, 220, 255)
    top = np.hstack([white, yellow])
    bot = np.hstack([horiz, clean])
    mosaic = np.vstack([top, bot])
    labels = [
        (8, 18, 'white mask'),
        (white.shape[1] + 8, 18, 'yellow mask'),
        (8, white.shape[0] + 18, 'horizontal marks removed'),
        (
            white.shape[1] + 8,
            white.shape[0] + 18,
            'kept marks, parking/door' if vision.kept_white_marks else 'kept road edges inside crop',
        ),
    ]
    for x, y, text in labels:
        cv2.putText(mosaic, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return mosaic


def compare_image(bgr: np.ndarray, vision: VisionDebug) -> np.ndarray:
    img = bgr.copy()
    h, w = img.shape[:2]
    y0 = int(vision.crop_top or int(0.42 * h))
    y1 = int(vision.crop_bottom or int(0.74 * h))
    _draw_crop(img, vision)
    _draw_fit(img, vision.ref_white, (0, 255, 255), y0, y1)
    _draw_fit(img, vision.white_fit, (255, 0, 255), y0, y1)
    if vision.white_fit.ok:
        xr = int(round(vision.ref_white.x_at(vision.near_y)))
        xm = int(round(vision.white_fit.x_at(vision.near_y)))
        cv2.circle(img, (xr, vision.near_y), 6, (0, 255, 255), 2)
        cv2.circle(img, (xm, vision.near_y), 6, (255, 0, 255), 2)
        cv2.arrowedLine(img, (xr, vision.near_y), (xm, vision.near_y), (0, 255, 0), 2)
        cv2.putText(
            img,
            f'ref x={xr} real x={xm} dslope={vision.white_fit.slope - vision.ref_white.slope:+.3f}',
            (8, h - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(img, 'yellow=reference  magenta=real white edge', (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
    _ = w
    return img


def lidar_image(lidar: Optional[LidarSituation], size: int = 420) -> np.ndarray:
    img = np.zeros((size, size, 3), np.uint8)
    cx = cy = size // 2
    scale = 90.0
    cv2.circle(img, (cx, cy), 4, (0, 255, 0), -1)
    cv2.arrowedLine(img, (cx, cy), (cx, cy - 40), (0, 255, 0), 2)
    if lidar is None:
        cv2.putText(img, 'no scan', (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        return img
    for xf, yl in lidar.points:
        u = int(cx - yl * scale)
        v = int(cy - xf * scale)
        if 0 <= u < size and 0 <= v < size:
            img[v, u] = (180, 180, 180)
    text = (
        f'front={lidar.front_min:.2f} L={lidar.left_min:.2f} R={lidar.right_min:.2f} '
        f'rear={lidar.rear_min:.2f} block={lidar.block_side} free={lidar.free_side}'
    )
    cv2.putText(img, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 240, 240), 1, cv2.LINE_AA)
    if lidar.marker_fwd is not None and lidar.marker_left is not None:
        cv2.putText(
            img,
            f'marker fwd={lidar.marker_fwd:.2f} left={lidar.marker_left:.2f}',
            (8, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (80, 220, 80),
            1,
            cv2.LINE_AA,
        )
    return img
