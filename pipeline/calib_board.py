#!/usr/bin/env python3
"""The calibration checkerboard: finding it, and how it sits before a camera.

Shared by capture_calibration_pairs.py (live) and run_stereo_calibration.py
(the solve), so both number the corners the same way.
"""
import math
from collections import namedtuple

import cv2
import numpy as np

COLS, ROWS = 9, 6             # inner corners = the 10 x 7 squares on the /board page
NOMINAL_F = 630.0             # focal length in px at 640 wide, good to a few %: guidance only
SPACING_M = 0.103             # between the two lenses, by ruler, 2026-12-21

# dist in metres; turn > 0: right edge farther away; tip > 0: top edge farther
# away; x, y: middle of the board, 0..1 of the picture; span: its width, 0..1;
# middle: the same point in metres from the camera
Pose = namedtuple("Pose", "dist turn tip x y span middle R")


def grid(square_m, cols=COLS, rows=ROWS):
    """The corners on the board itself, metres, in the order find() returns."""
    p = np.zeros((rows * cols, 3), np.float32)
    p[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    return p


def find(gray, cols=COLS, rows=ROWS, quick=False):
    """(n, 2) corners, top-left first and row by row, or None unless the whole
    board is visible.

    quick searches a half-size picture: 0.1 s instead of 1.3 s on the Pi, and
    good to about half a pixel. Enough to guide someone, not to calibrate."""
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE
    if quick:
        gray = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    else:
        flags |= cv2.CALIB_CB_ACCURACY
    ok, c = cv2.findChessboardCornersSB(gray, (cols, rows), flags=flags)
    if not ok or c is None or len(c) != cols * rows:
        return None
    c = c.reshape(-1, 2).astype(np.float32)
    if (c[-1] - c[0]).sum() < 0:       # found from the other end
        c = c[::-1].copy()
    return (c + 0.5) * 2 - 0.5 if quick else c


def pose(corners, square_m, size=(640, 480), cols=COLS, rows=ROWS):
    """Roughly where the board is, assuming a typical lens."""
    w, h = size
    f = NOMINAL_F * w / 640
    K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
    obj = grid(square_m, cols, rows)
    ok, rv, t = cv2.solvePnP(obj, corners.reshape(-1, 1, 2), K, None)
    R = cv2.Rodrigues(rv)[0]
    middle = R @ (obj[0] + obj[-1]) / 2 + t.ravel()
    x, y = corners.mean(0) / (w, h)
    return Pose(float(np.linalg.norm(middle)), math.degrees(math.asin(np.clip(R[2, 0], -1, 1))),
                math.degrees(math.asin(np.clip(-R[2, 1], -1, 1))), float(x), float(y),
                float(np.linalg.norm(corners[cols - 1] - corners[0]) / w), middle, R)


def _axes(towards, across):
    a = towards / np.linalg.norm(towards)
    b = np.cross(a, across)
    b /= np.linalg.norm(b)
    return np.column_stack([a, b, np.cross(a, b)])


def aim(left, right):
    """(degrees right, degrees up) the right webcam points away from the left
    one, from one board seen by both (two Pose). Good to 1 or 2 degrees.

    Uses the direction to the middle of the board and its top edge. Comparing
    the board's tilt would be simpler, but from 1 m that is only known to
    several degrees."""
    R = (_axes(right.middle, right.R[:, 0])
         @ _axes(left.middle - [SPACING_M, 0, 0], left.R[:, 0]).T)
    axis = R[2]                    # where the right webcam looks, seen from the left one
    return (math.degrees(math.atan2(axis[0], axis[2])),
            math.degrees(math.atan2(-axis[1], axis[2])))
