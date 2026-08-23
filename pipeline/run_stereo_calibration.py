#!/usr/bin/env python3
"""
Stereo calibration -- adapted from the DIY-Depth-Camera reference repo's
Calibrate.py, with three changes:
  1. Confirmed board params for this build (8x6 corners, 26.67mm squares)
     instead of the repo's original 9x6 / 16mm assumption.
  2. No GUI dependency anywhere (headless-safe).
  3. Reads from ./calib_pairs/ (matching capture_calibration_pairs.py output)
     instead of the current directory.

Run on the Pi, after capture_calibration_pairs.py has produced pairs:
    python3 run_stereo_calibration.py

Outputs stereo_calibration.npz with the same key schema as the reference
repo, so downstream tools (e.g. a click-to-measure viewer) stay portable.
"""
import glob
import os
import cv2
import numpy as np

# --- confirmed board parameters (must match capture script) ---
BOARD_COLS = 8
BOARD_ROWS = 6
SQUARE_SIZE = 0.02667  # meters, ruler-measured

IN_DIR = "calib_pairs"
MIN_PAIRS_FOR_WARNING = 15  # below this, warn -- calibration may be unstable

CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
CRITERIA_STEREO = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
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
            pairs.append((lf, rf))
    return pairs


def main():
    pairs = find_pairs()
    if not pairs:
        print(f"No pairs found in ./{IN_DIR}/. Run capture_calibration_pairs.py first.")
        return
    print(f"Found {len(pairs)} candidate pairs.")
    if len(pairs) < MIN_PAIRS_FOR_WARNING:
        print(f"WARNING: fewer than {MIN_PAIRS_FOR_WARNING} pairs. Calibration "
              f"may be numerically unstable, especially the distortion "
              f"coefficients. Consider capturing more before trusting results.")

    objp = np.zeros((BOARD_ROWS * BOARD_COLS, 3), np.float32)
    objp[:, :2] = np.mgrid[0:BOARD_COLS, 0:BOARD_ROWS].T.reshape(-1, 2) * SQUARE_SIZE

    objpoints = []
    imgpoints_l = []
    imgpoints_r = []
    img_shape = None

    for lf, rf in pairs:
        img_l = cv2.imread(lf, cv2.IMREAD_GRAYSCALE)
        img_r = cv2.imread(rf, cv2.IMREAD_GRAYSCALE)
        if img_l is None or img_r is None:
            print(f"  skip {lf}/{rf}: failed to read")
            continue
        if img_shape is None:
            img_shape = img_l.shape[::-1]  # (w, h)

        ret_l, corners_l = cv2.findChessboardCornersSB(
            img_l, (BOARD_COLS, BOARD_ROWS), flags=CORNER_FLAGS)
        ret_r, corners_r = cv2.findChessboardCornersSB(
            img_r, (BOARD_COLS, BOARD_ROWS), flags=CORNER_FLAGS)

        if not (ret_l and ret_r):
            print(f"  skip {os.path.basename(lf)}: corners not detected "
                  f"(L={ret_l}, R={ret_r})")
            continue
        if corners_l.shape[0] != BOARD_ROWS * BOARD_COLS or \
           corners_r.shape[0] != BOARD_ROWS * BOARD_COLS:
            print(f"  skip {os.path.basename(lf)}: wrong corner count")
            continue

        corners_l = cv2.cornerSubPix(img_l, corners_l, (5, 5), (-1, -1), CRITERIA)
        corners_r = cv2.cornerSubPix(img_r, corners_r, (5, 5), (-1, -1), CRITERIA)

        objpoints.append(objp)
        imgpoints_l.append(corners_l)
        imgpoints_r.append(corners_r)
        print(f"  ok {os.path.basename(lf)}")

    usable = len(objpoints)
    print(f"\n{usable}/{len(pairs)} pairs usable for calibration.")
    if usable < 6:
        print("Too few usable pairs to calibrate meaningfully. Stopping.")
        return
    if usable < MIN_PAIRS_FOR_WARNING:
        print(f"WARNING: proceeding with only {usable} usable pairs -- "
              f"treat resulting distortion coefficients with caution.")

    # --- per-camera calibration ---
    ret_l, mtx_l, dist_l, _, _ = cv2.calibrateCamera(
        objpoints, imgpoints_l, img_shape, None, None)
    ret_r, mtx_r, dist_r, _, _ = cv2.calibrateCamera(
        objpoints, imgpoints_r, img_shape, None, None)

    # --- stereo calibration ---
    # NOTE: stereoCalibrate must receive the camera matrix and distortion
    # coefficients as they came out of calibrateCamera together -- they are
    # not independently swappable. getOptimalNewCameraMatrix produces a
    # *different* matrix meant for use after undistortion; pairing it with
    # the original distortion coefficients here previously fed stereoCalibrate
    # a self-inconsistent camera model, which is what caused the earlier
    # RMS=73 / baseline=88cm blowup. stereoRectify (below) already provides
    # the alpha/crop control that getOptimalNewCameraMatrix would have been
    # used for, so it isn't needed here at all.
    flags = cv2.CALIB_FIX_INTRINSIC
    ret_s, mls, dls, mrs, drs, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgpoints_l, imgpoints_r,
        mtx_l, dist_l, mtx_r, dist_r,
        img_shape,
        criteria=CRITERIA_STEREO,
        flags=flags,
    )

    # --- stereo rectification ---
    rectify_scale = 0  # 0 = crop to valid region, 1 = keep all pixels
    RL, RR, PL, PR, Q, roi_l, roi_r = cv2.stereoRectify(
        mls, dls, mrs, drs, img_shape, R, T, rectify_scale, (0, 0))

    left_map = cv2.initUndistortRectifyMap(mls, dls, RL, PL, img_shape, cv2.CV_16SC2)
    right_map = cv2.initUndistortRectifyMap(mrs, drs, RR, PR, img_shape, cv2.CV_16SC2)

    np.savez(
        "stereo_calibration.npz",
        mtxL=mtx_l, distL=dist_l,
        mtxR=mtx_r, distR=dist_r,
        MLS=mls, dLS=dls, MRS=mrs, dRS=drs,
        R=R, T=T, E=E, F=F,
        RL=RL, RR=RR, PL=PL, PR=PR, Q=Q,
        Left_Map1=left_map[0], Left_Map2=left_map[1],
        Right_Map1=right_map[0], Right_Map2=right_map[1],
    )

    baseline = np.linalg.norm(T)
    print("\n--- Calibration complete ---")
    print(f"Pairs used: {usable}/{len(pairs)}")
    print(f"Left  RMS reprojection error: {ret_l:.4f}")
    print(f"Right RMS reprojection error: {ret_r:.4f}")
    print(f"Stereo RMS reprojection error: {ret_s:.4f}")
    print(f"Baseline (measured from calibration): {baseline*100:.2f} cm")
    print(f"Saved to stereo_calibration.npz")
    print("\nRule of thumb: RMS < 0.5 is good, 0.5-1.0 is usable but check "
          "results carefully, > 1.0 means re-shoot more/better pairs before "
          "trusting any depth output from this calibration.")


if __name__ == "__main__":
    main()
