#!/usr/bin/env python3
"""Work out both lenses, and how the webcams sit, from the checkerboard pictures.

    python3 run_stereo_calibration.py              # writes stereo_calibration.npz
    python3 run_stereo_calibration.py --dry-run    # only shows the result

Reads ./calib_pairs/ (from capture_calibration_pairs.py) and needs no camera.
Takes a few minutes on the Pi. The previous calibration moves to ./archive/.

HOW IT SOLVES
    Compared on made-up rigs whose true answer is known (2026-12-22; webcams
    10.3 cm apart, 32 pairs of pictures):
      * Both webcams at once: lenses and position together. Solving each lens
        first and the position afterwards gave about twice the distance error.
      * No sixth-order lens term (k3 = 0). These webcams do not need it and a
        few dozen pictures cannot pin it down.
      * The shape of the screen is solved as well. A screen bent by 1 mm gave
        1.6 to 1.9% distance error when it was taken as flat, 0.1 to 0.2% this
        way. With a flat screen nothing is lost.
      * Pairs that do not fit the others are left out, at most one in five.

WHAT TO LOOK AT IN THE RESULT
    rows          After correction a point must sit on the same row in both
                  pictures, because that is where the matcher looks for it.
    spacing       Must agree with a ruler held between the two lenses. If not,
                  the squares were measured wrong, and every distance is off
                  by the same percentage.
    uncertainty   How far the distances move when a part of the pictures is
                  left out. On the made-up rigs this matched the real error. It
                  cannot see a wrong square size: check that with a tape
                  (depth_correction.py).
"""
import argparse
import glob
import json
import os
import re
import shutil
import sys
import time
from collections import namedtuple

import cv2
import numpy as np

import calib_board as cb

HERE = os.path.dirname(os.path.abspath(__file__))
IN_DIR = os.path.join(HERE, "calib_pairs")
OUT_NPZ = os.path.join(HERE, "stereo_calibration.npz")
RULER_CM = cb.SPACING_M * 100
RULER_TOLERANCE = 0.04
MIN_PAIRS, GOOD_PAIRS = 12, 20
OUTLIER, MAX_DROP = 3.0, 0.2  # times the typical error; share of the pairs
MAX_BEND_M = 0.006            # a solved shape beyond these two is not believed
MAX_SHAPE_GAP_M = 0.0015
GROUPS = 6                    # for the uncertainty: solve again without each sixth
CHECK_AT_M = (0.5, 1.0, 2.0)
CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-6)
LENS_FLAGS = cv2.CALIB_FIX_K3 | cv2.CALIB_USE_INTRINSIC_GUESS
# OpenCV 5 stops with an error in calibrateCameraRO without its second flag.
SHAPE_FLAGS = LENS_FLAGS | cv2.CALIB_USE_LU | getattr(cv2, "CALIB_DISABLE_SCHUR_COMPLEMENT", 0)

# X_right = R @ X_left + T. view_err: (pairs, 2) typical error in px, left and right
Solution = namedtuple("Solution", "rms KL DL KR DR R T E F view_err")


def read_pairs():
    """(numbers, left corners, right corners, picture size, flat board)"""
    try:
        with open(os.path.join(IN_DIR, "calib_meta.json")) as f:
            meta = json.load(f)
    except FileNotFoundError:
        sys.exit("No checkerboard pictures yet. Run capture_calibration_pairs.py first.")
    cols, rows = meta["cols"], meta["rows"]
    print(f"Board: {cols + 1} x {rows + 1} squares of {meta['square_m'] * 1000:.2f} mm")
    numbers = sorted(int(re.search(r"(\d+)\.png$", p).group(1))
                     for p in glob.glob(os.path.join(IN_DIR, "chessboard-L*.png")))
    size, ids, left, right, bad = None, [], [], [], []
    print("Finding the corners ", end="", flush=True)
    for n in numbers:
        pair = []
        for side in "LR":
            gray = cv2.imread(os.path.join(IN_DIR, f"chessboard-{side}{n}.png"),
                              cv2.IMREAD_GRAYSCALE)
            size = size or (gray.shape[::-1] if gray is not None else None)
            c = cb.find(gray, cols, rows) if gray is not None and gray.shape[::-1] == size else None
            if c is None:
                break
            pair.append(c.reshape(-1, 1, 2))
        if len(pair) == 2:
            ids.append(n)
            left.append(pair[0])
            right.append(pair[1])
        else:
            bad.append(n)
        print("." if len(pair) == 2 else "x", end="", flush=True)
    print(f"\n{len(ids)} of {len(numbers)} pairs usable"
          + (f" (no complete board in {', '.join(map(str, bad))})" if bad else ""))
    return ids, left, right, size, cb.grid(meta["square_m"], cols, rows), cols


# ------------------------------------------------------------ the screen's shape
def bend_of(grid, z):
    """Depth of the corners as a smooth surface, without its overall tilt (that
    belongs to the pose, not to the shape)."""
    x, y = (grid[:, :2] / grid[:, :2].max(0) - 0.5).T
    plane = np.column_stack([x, y, np.ones_like(x)])
    surface = np.column_stack([x * x, x * y, y * y, plane])
    z = surface @ np.linalg.lstsq(surface, z, rcond=None)[0]
    return z - plane @ np.linalg.lstsq(plane, z, rcond=None)[0]


def lens_and_bend(grid, pts, size, cols):
    """One webcam by itself: its lens, and how the board is bent."""
    w, h = size
    f = cb.NOMINAL_F * w / 640
    K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
    r = cv2.calibrateCameraRO([grid] * len(pts), pts, size, cols - 1, K, None,
                              flags=SHAPE_FLAGS, criteria=CRITERIA)
    return r[1], r[2], bend_of(grid, r[5].reshape(-1, 3)[:, 2])


# ------------------------------------------------------------------- the solve
def solve(board, left, right, size, lenses, position=None):
    """Both lenses and the position of the right webcam, all at once."""
    flags = LENS_FLAGS | (cv2.CALIB_USE_EXTRINSIC_GUESS if position else 0)
    R, T = position or (np.eye(3), np.zeros((3, 1)))
    r = cv2.stereoCalibrateExtended(
        [board] * len(left), left, right, *(np.array(m) for m in lenses), size,
        np.array(R), np.array(T), flags=flags, criteria=CRITERIA)
    return Solution(*r[:9], r[11])


def drop_misfits(board, ids, left, right, size, lenses):
    """(solution, numbers of the pairs left out). Removes them from the lists."""
    dropped, limit, position = [], int(MAX_DROP * len(ids)), None
    while True:
        s = solve(board, left, right, size, lenses, position)
        err = s.view_err.max(axis=1)
        worst = int(err.argmax())
        if len(dropped) >= limit or err[worst] <= OUTLIER * np.median(err):
            return s, dropped
        dropped.append(ids.pop(worst))
        left.pop(worst)
        right.pop(worst)
        lenses, position = (s.KL, s.DL, s.KR, s.DR), (s.R, s.T)


def rectify(s, size):
    return cv2.stereoRectify(s.KL, s.DL, s.KR, s.DR, size, s.R, s.T,
                             flags=cv2.CALIB_ZERO_DISPARITY, alpha=-1)[:5]


def distance_change(ref, other, size):
    """Relative change of a distance straight ahead when `other` is used on
    pictures that `ref` describes exactly."""
    X = np.array([[0, 0, z] for z in CHECK_AT_M])
    zero = np.zeros(3)
    l = cv2.projectPoints(X, zero, zero, ref.KL, ref.DL)[0]
    r = cv2.projectPoints(X @ ref.R.T + ref.T.ravel(), zero, zero, ref.KR, ref.DR)[0]
    RL, RR, PL, PR, _ = rectify(other, size)
    l = cv2.undistortPoints(l, other.KL, other.DL, R=RL, P=PL).reshape(-1, 2)
    r = cv2.undistortPoints(r, other.KR, other.DR, R=RR, P=PR).reshape(-1, 2)
    z = PL[0, 0] * np.linalg.norm(other.T) / (l[:, 0] - r[:, 0])
    p = np.column_stack([(l - PL[:2, 2]) / PL[0, 0] * z[:, None], z])
    return (p @ RL)[:, 2] / X[:, 2] - 1


def uncertainty(board, s, left, right, size):
    """Expected error at CHECK_AT_M, from solving again without each group of
    pairs (delete-a-group jackknife)."""
    g = min(GROUPS, len(left))
    d = []
    for j in range(g):
        keep = [i for i in range(len(left)) if i % g != j]
        d.append(distance_change(s, solve(
            board, [left[i] for i in keep], [right[i] for i in keep], size,
            (s.KL, s.DL, s.KR, s.DR), (s.R, s.T)), size))
    d = np.array(d)
    return np.sqrt((g - 1) / g * ((d - d.mean(0)) ** 2).sum(0))


def row_errors(s, rect, left, right):
    """How far the same corner is from sitting on one row, px."""
    RL, RR, PL, PR, _ = rect
    return np.abs(np.concatenate([
        cv2.undistortPoints(a, s.KL, s.DL, R=RL, P=PL)[:, 0, 1]
        - cv2.undistortPoints(b, s.KR, s.DR, R=RR, P=PR)[:, 0, 1]
        for a, b in zip(left, right)]))


# --------------------------------------------------------------------- result
def warnings(s, rows, spacing_cm, square_mm, n):
    out = []
    if s.T[0, 0] > 0:
        out.append("Left and right are swapped. Correct rig_devices.py and take new pictures.")
    off = spacing_cm / RULER_CM - 1
    if abs(off) > RULER_TOLERANCE:
        out.append(f"The spacing should be {RULER_CM:.1f} cm by ruler. If that still holds, one "
                   f"square is {square_mm / (1 + off):.2f} mm and not {square_mm:.2f} mm. Measure "
                   f"the line under the board again, in full screen.")
    for name, K in (("left", s.KL), ("right", s.KR)):
        if abs(K[0, 0] / K[1, 1] - 1) > 0.02:
            out.append(f"The {name} lens came out uneven, so the pictures say too little about "
                       f"it. Take more tilted and close views.")
    if rows.mean() > 0.3:
        out.append("The rows do not line up well. Was a webcam moved, or the board not still?")
    if n < GOOD_PAIRS:
        out.append(f"Only {n} pairs. {GOOD_PAIRS} or more give a dependable result.")
    return out


def save(s, rect, size, square_m, rows):
    RL, RR, PL, PR, Q = rect
    maps = [cv2.initUndistortRectifyMap(K, D, R, P, size, cv2.CV_16SC2)
            for K, D, R, P in ((s.KL, s.DL, RL, PL), (s.KR, s.DR, RR, PR))]
    if os.path.exists(OUT_NPZ):
        old = os.path.join(HERE, "archive", time.strftime("stereo_calibration_%Y%m%dT%H%M%S.npz"))
        os.makedirs(os.path.dirname(old), exist_ok=True)
        shutil.copy2(OUT_NPZ, old)
        print(f"The previous calibration is kept as {os.path.relpath(old, HERE)}")
    tmp = OUT_NPZ[:-4] + "_new.npz"
    np.savez(tmp, mtxL=s.KL, distL=s.DL, mtxR=s.KR, distR=s.DR,
             MLS=s.KL, dLS=s.DL, MRS=s.KR, dRS=s.DR, R=s.R, T=s.T, E=s.E, F=s.F,
             RL=RL, RR=RR, PL=PL, PR=PR, Q=Q,
             Left_Map1=maps[0][0], Left_Map2=maps[0][1],
             Right_Map1=maps[1][0], Right_Map2=maps[1][1],
             # lets later tools see what they are relying on
             image_size=np.array(size), square_size_m=np.float64(square_m),
             stereo_rms=np.float64(s.rms), rect_vertical_err_px=np.float64(rows.mean()))
    os.replace(tmp, OUT_NPZ)
    print(f"Saved {os.path.basename(OUT_NPZ)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="show the result, save nothing")
    args = ap.parse_args()

    ids, left, right, size, grid, cols = read_pairs()
    if len(ids) < MIN_PAIRS:
        sys.exit(f"At least {MIN_PAIRS} are needed. Take more with capture_calibration_pairs.py.")
    square_m = float(grid[1, 0])

    print("Solving the lenses and the shape of the screen...", flush=True)
    KL, DL, bend_l = lens_and_bend(grid, left, size, cols)
    KR, DR, bend_r = lens_and_bend(grid, right, size, cols)
    board, bend = grid.copy(), (bend_l + bend_r) / 2
    gap = float(np.abs(bend_l - bend_r).max())
    believed = gap <= MAX_SHAPE_GAP_M and np.ptp(bend) <= MAX_BEND_M
    if believed:
        board[:, 2] = bend

    print("Solving both webcams together...", flush=True)
    n = len(ids)
    s, dropped = drop_misfits(board, ids, left, right, size, (KL, DL, KR, DR))
    unsure = uncertainty(board, s, left, right, size)
    rect = rectify(s, size)
    rows = row_errors(s, rect, left, right)
    spacing_cm = float(np.linalg.norm(s.T)) * 100
    axis = s.R[2]                       # where the right webcam looks, seen from the left one
    side, up = np.degrees([np.arctan2(axis[0], axis[2]), np.arctan2(-axis[1], axis[2])])

    print(f"\n  pairs used     {len(ids)} of {n}"
          + (f" (left out: {', '.join(map(str, dropped))})" if dropped else ""))
    print(f"  screen         " + (f"bent by {np.ptp(bend) * 1000:.1f} mm, taken into account" if believed
                                  else "shape unclear, taken as flat"))
    print(f"  fit            {s.rms:.2f} px")
    print(f"  rows           {rows.mean():.2f} px off on average, {np.percentile(rows, 95):.2f} px "
          f"for the worst 5%. Good: under 0.3")
    print(f"  lenses         focal length {s.KL[0, 0]:.0f} px left, {s.KR[0, 0]:.0f} px right")
    print(f"  spacing        {spacing_cm:.2f} cm. By ruler: {RULER_CM:.1f} cm")
    print(f"  right webcam   points {abs(side):.1f}° to the {'right' if side > 0 else 'left'} and "
          f"{abs(up):.1f}° {'up' if up > 0 else 'down'}, compared with the left one")
    print("  uncertainty    " + ", ".join(f"{100 * u:.1f}% at {z:g} m"
                                          for u, z in zip(unsure, CHECK_AT_M)))
    for w in warnings(s, rows, spacing_cm, square_m * 1000, len(ids)):
        print(f"\nWARNING: {w}")
    print()
    if args.dry_run:
        print("Dry run: nothing saved.")
        return
    save(s, rect, size, square_m, rows)
    print("Recordings made from now on use it. Next, check it with a tape:\n"
          "  python3 depth_correction.py measure --true 1.000     (--help says how)")


if __name__ == "__main__":
    main()
