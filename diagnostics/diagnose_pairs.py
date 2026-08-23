#!/usr/bin/env python3
"""Per-pair diagnostic: flag likely L/R corner-correspondence mismatches.

Under a small stereo baseline with both cameras facing roughly the same
direction, all 48 corners of one flat chessboard should shift by a
similar, smooth displacement vector between the L and R image (classic
horizontal parallax, maybe some small vertical/rotational component).

If findChessboardCornersSB orders the corners starting from a different
physical corner in L vs R for a given pose (a real, known failure mode),
the per-corner L->R displacement vectors for THAT pair become wildly
inconsistent -- some corners appear to shift one way, others the
opposite way, well beyond what parallax on a flat board can produce.
That inconsistency (std of displacement vectors, or a large min/max
range) is a cheap, direct fingerprint for the bad pair(s), without
re-running the expensive stereoCalibrate over and over.
"""
import glob
import os
import cv2
import numpy as np

BOARD_COLS = 8
BOARD_ROWS = 6
IN_DIR = "calib_pairs"
CORNER_FLAGS = cv2.CALIB_CB_ACCURACY


def find_pairs():
    left_files = sorted(
        glob.glob(os.path.join(IN_DIR, "chessboard-L*.png")),
        key=lambda p: int("".join(filter(str.isdigit, os.path.basename(p))))
    )
    pairs = []
    for lf in left_files:
        idx = "".join(filter(str.isdigit, os.path.basename(lf)))
        rf = os.path.join(IN_DIR, f"chessboard-R{idx}.png")
        if os.path.exists(rf):
            pairs.append((idx, lf, rf))
    return pairs


def main():
    pairs = find_pairs()
    print(f"{'pair':>4}  {'mean_disp':>10}  {'std_disp':>10}  {'max_disp':>10}  {'range':>10}  flag")

    results = []
    for idx, lf, rf in pairs:
        img_l = cv2.imread(lf, cv2.IMREAD_GRAYSCALE)
        img_r = cv2.imread(rf, cv2.IMREAD_GRAYSCALE)

        ret_l, corners_l = cv2.findChessboardCornersSB(img_l, (BOARD_COLS, BOARD_ROWS), flags=CORNER_FLAGS)
        ret_r, corners_r = cv2.findChessboardCornersSB(img_r, (BOARD_COLS, BOARD_ROWS), flags=CORNER_FLAGS)

        if not (ret_l and ret_r):
            print(f"{idx:>4}  DETECTION FAILED (L={ret_l}, R={ret_r})")
            continue

        cl = corners_l.reshape(-1, 2)
        cr = corners_r.reshape(-1, 2)
        disp = cl - cr  # per-corner displacement vector, L minus R
        mags = np.linalg.norm(disp, axis=1)

        mean_disp = mags.mean()
        std_disp = mags.std()
        max_disp = mags.max()
        rng = mags.max() - mags.min()

        # a smooth, single-pose parallax shift should have low relative std;
        # a correspondence-order flip produces some corners with near-zero
        # or reversed displacement mixed with others of normal magnitude,
        # blowing up std/range relative to the mean
        suspicious = std_disp > 0.5 * mean_disp or rng > mean_disp

        flag = "SUSPECT" if suspicious else ""
        print(f"{idx:>4}  {mean_disp:10.2f}  {std_disp:10.2f}  {max_disp:10.2f}  {rng:10.2f}  {flag}")
        results.append((idx, mean_disp, std_disp, max_disp, rng, suspicious))

    suspects = [r for r in results if r[5]]
    print(f"\n{len(suspects)} suspect pair(s) out of {len(results)} checked:")
    for idx, mean_disp, std_disp, max_disp, rng, _ in suspects:
        print(f"  pair {idx}: mean={mean_disp:.1f} std={std_disp:.1f} range={rng:.1f}")


if __name__ == "__main__":
    main()
