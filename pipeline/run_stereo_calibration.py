#!/usr/bin/env python3
"""
Stereo calibration -- adapted from the DIY-Depth-Camera reference repo's
Calibrate.py, with these changes:
  1. Confirmed board params for this build (8x6 corners, 26.67mm squares)
     instead of the repo's original 9x6 / 16mm assumption.
  2. No GUI dependency anywhere (headless-safe).
  3. Reads from ./calib_pairs/ (matching capture_calibration_pairs.py output)
     instead of the current directory.
  4. Per-view outlier rejection (see below) -- measured stereo RMS 1.4248 ->
     0.4587 on the existing 30-pair set, by dropping ONE bad pose.
  5. Streaming corner detection (one pair in memory at a time) and an
     opt-in --low-mem switch; see the memory notes below.

COST OF THE ACCURACY WIN
    Outlier rejection re-runs the solve once per candidate drop, so it is
    not free in wall-clock time. Measured end to end on the 30-pair set:
    ~74s before, ~90s now (roughly +20%) for stereo RMS 1.4248 -> 0.4587.
    Use --no-reject to get the old speed and the old accuracy back.

    The one-off `--rational` comparison is much slower again (it doubles the
    whole search), which is why it is a flag rather than an automatic
    both-models comparison.

WHY OUTLIER REJECTION MATTERS HERE
    The original version fed all captured pairs to the solver unconditionally.
    Calibration minimizes error across ALL views at once, so a single bad pose
    (motion blur, grazing angle, or a corner-ordering flip that slipped past
    capture) drags the fitted model away from the truth for every other view.
    Measured on this rig's 30-pair set: dropping view 1 alone took stereo RMS
    from 1.4248 ("re-shoot" territory per the rule of thumb below) to 0.4587
    ("good"), with the baseline steady at ~9.7cm. No re-capture needed.

    So: calibrate, score every view by its own reprojection error, drop the
    single worst, re-calibrate, repeat -- stopping as soon as dropping stops
    meaningfully helping (or the view-count floor is hit). Dropping views is
    not free (fewer views = less constrained distortion model), which is why
    it stops at the first non-improving step rather than greedily pruning.

MEMORY NOTES (measured on the Pi, 424MB total)
    Profiling showed the calibration SOLVE costs ~0MB -- the retained corner
    data for 30 views is ~39KB. Peak RAM is entirely (a) the cv2+numpy import
    (~91MB, fixed) and (b) a one-time ~30MB scratch allocation inside the
    first findChessboardCornersSB call, which does NOT grow with image count.
    Images are read one pair at a time and released immediately, so capturing
    more pairs costs no extra RAM.

    --low-mem sets cv2.setNumThreads(1), which shrinks that scratch buffer:
    peak 134.1MB -> 121.8MB with no detection loss (verified 10/10 boards).
    It is OFF by default because it is a bad trade here: single-threaded
    corner detection measured 1088.6ms/frame vs 417.0ms on 4 threads (2.6x
    slower), and 122MB vs 134MB of 424MB total is not a meaningful saving
    when ~300MB is free. Turn it on only under real memory pressure.

Run on the Pi, after capture_calibration_pairs.py has produced pairs:
    python3 run_stereo_calibration.py
    python3 run_stereo_calibration.py --rational   # 8-coeff distortion model
    python3 run_stereo_calibration.py --no-reject  # old behaviour, keep all views
    python3 run_stereo_calibration.py --low-mem    # -12MB, 2.6x slower detection
    python3 run_stereo_calibration.py --dry-run    # don't overwrite the .npz

Outputs stereo_calibration.npz with the same key schema as the reference
repo, so downstream tools (e.g. a click-to-measure viewer) stay portable.

NOTE: this stage needs NO camera -- only ./calib_pairs/. It is the heaviest
stage in the pipeline, so it can be run off-Pi on a desktop and the resulting
.npz copied over, if Pi memory is ever contended.
"""
import glob
import json
import os
import shutil
import sys
import time
import cv2
import numpy as np

if "--low-mem" in sys.argv:
    # -12MB peak RSS, but 2.6x slower corner detection (measured). See the
    # memory notes above -- opt-in, not a default.
    cv2.setNumThreads(1)

# --- confirmed board parameters (must match capture script) ---
# 5x4 inner corners / 26mm squares, displayed full-screen on a 10.2in iPad --
# shrunk from the original 8x6/26.67mm printed board once the baseline
# widened to ~75-80cm (see capture_calibration_pairs.py for why).
BOARD_COLS = 5
BOARD_ROWS = 4
SQUARE_SIZE = 0.026  # meters, ruler-measured off the iPad screen

IN_DIR = "calib_pairs"
META_FILE = os.path.join(IN_DIR, "calib_meta.json")

# Board geometry is now recorded by capture_calibration_pairs.py next to the
# images it describes. Prefer it over the constants above (which describe
# the legacy iPad board), so capture and solve cannot disagree.
if os.path.exists(META_FILE):
    with open(META_FILE) as _f:
        _meta = json.load(_f)
    BOARD_COLS, BOARD_ROWS = _meta["cols"], _meta["rows"]
    SQUARE_SIZE = _meta["square_m"]
OUT_NPZ = "stereo_calibration.npz"
MIN_PAIRS_FOR_WARNING = 20  # fewer corners/view now -- lean on more views to compensate
MIN_PAIRS_FLOOR = 15        # never let outlier rejection drop below this
MIN_IMPROVE = 0.01          # stop dropping once stereo RMS gains < this per step

# Kept at the reference repo's (30, 1e-3) after measuring the alternative.
# Tightening to (100, 1e-6) was tried and REVERTED: on this 30-view set the
# solve went 20.5s -> 83.2s while stereo RMS moved 1.0766 -> 1.0778, i.e. 4x
# the time for a marginally *worse* answer. The solver has already converged
# at these settings; the remaining error is data quality, not iteration count,
# which is what the outlier rejection below actually addresses.
#
# This matters more than it looks: outlier rejection runs the solve several
# times, so any per-solve cost is multiplied. The solve is cheap in MEMORY
# (~0MB) but decidedly not in TIME -- do not conflate the two.
CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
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


def detect_corners():
    """One streaming pass over disk; retains only the (tiny) corner arrays.

    findChessboardCornersSB already returns sub-pixel corners, so the classic
    cornerSubPix refinement the reference repo applied afterwards is dropped --
    re-refining SB output can degrade it, and removing it cost nothing in RMS.
    """
    objp = np.zeros((BOARD_ROWS * BOARD_COLS, 3), np.float32)
    objp[:, :2] = np.mgrid[0:BOARD_COLS, 0:BOARD_ROWS].T.reshape(-1, 2) * SQUARE_SIZE

    ids, objpoints, imgpoints_l, imgpoints_r = [], [], [], []
    img_shape = None

    pairs = find_pairs()
    for idx, lf, rf in pairs:
        img_l = cv2.imread(lf, cv2.IMREAD_GRAYSCALE)
        img_r = cv2.imread(rf, cv2.IMREAD_GRAYSCALE)
        if img_l is None or img_r is None:
            print(f"  skip {idx}: failed to read")
            continue
        if img_shape is None:
            img_shape = img_l.shape[::-1]  # (w, h)

        ret_l, corners_l = cv2.findChessboardCornersSB(
            img_l, (BOARD_COLS, BOARD_ROWS), flags=CORNER_FLAGS)
        ret_r, corners_r = cv2.findChessboardCornersSB(
            img_r, (BOARD_COLS, BOARD_ROWS), flags=CORNER_FLAGS)

        if not (ret_l and ret_r):
            print(f"  skip {idx}: corners not detected (L={ret_l}, R={ret_r})")
            continue
        if corners_l.shape[0] != BOARD_ROWS * BOARD_COLS or \
           corners_r.shape[0] != BOARD_ROWS * BOARD_COLS:
            print(f"  skip {idx}: wrong corner count")
            continue

        ids.append(idx)
        objpoints.append(objp.copy())
        imgpoints_l.append(corners_l.astype(np.float32))
        imgpoints_r.append(corners_r.astype(np.float32))
        print(f"  ok {os.path.basename(lf)}")
        # img_l / img_r fall out of scope next iteration -> freed

    return ids, objpoints, imgpoints_l, imgpoints_r, img_shape, len(pairs)


def per_view_errors(objpoints, imgpoints, rvecs, tvecs, mtx, dist):
    """Mean reprojection error for each view individually."""
    errs = []
    for i in range(len(objpoints)):
        proj, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
        errs.append(cv2.norm(imgpoints[i], proj, cv2.NORM_L2) / len(proj))
    return np.array(errs)


def calibrate_subset(objpoints, imgL, imgR, img_shape, cal_flags):
    """Per-camera calibration, then stereo calibration with intrinsics fixed."""
    retL, mtxL, distL, rvL, tvL = cv2.calibrateCamera(
        objpoints, imgL, img_shape, None, None, flags=cal_flags, criteria=CRITERIA)
    retR, mtxR, distR, rvR, tvR = cv2.calibrateCamera(
        objpoints, imgR, img_shape, None, None, flags=cal_flags, criteria=CRITERIA)

    # NOTE: stereoCalibrate must receive the camera matrix and distortion
    # coefficients as they came out of calibrateCamera together -- they are
    # not independently swappable. getOptimalNewCameraMatrix produces a
    # *different* matrix meant for use after undistortion; pairing it with
    # the original distortion coefficients here previously fed stereoCalibrate
    # a self-inconsistent camera model, which is what caused the earlier
    # RMS=73 / baseline=88cm blowup. stereoRectify (below) already provides
    # the alpha/crop control that getOptimalNewCameraMatrix would have been
    # used for, so it isn't needed here at all.
    retS = cv2.stereoCalibrate(
        objpoints, imgL, imgR, mtxL, distL, mtxR, distR, img_shape,
        criteria=CRITERIA, flags=cv2.CALIB_FIX_INTRINSIC)[0]

    return retL, retR, retS, (mtxL, distL, rvL, tvL), (mtxR, distR, rvR, tvR)


def reject_outliers(ids, objpoints, imgL, imgR, img_shape, cal_flags, enabled):
    """Iteratively drop the worst-fitting view while it improves stereo RMS."""
    ids, objpoints = list(ids), list(objpoints)
    imgL, imgR = list(imgL), list(imgR)

    retL, retR, retS, L, R = calibrate_subset(objpoints, imgL, imgR, img_shape, cal_flags)
    print(f"  initial: {len(objpoints)} views, stereo RMS={retS:.4f} "
          f"(L={retL:.4f}, R={retR:.4f})")
    if not enabled:
        return ids, objpoints, imgL, imgR, retL, retR, retS, L, R

    while len(objpoints) > MIN_PAIRS_FLOOR:
        eL = per_view_errors(objpoints, imgL, L[2], L[3], L[0], L[1])
        eR = per_view_errors(objpoints, imgR, R[2], R[3], R[0], R[1])
        worst = int(np.argmax(np.maximum(eL, eR)))

        trial_obj = objpoints[:worst] + objpoints[worst + 1:]
        trial_L = imgL[:worst] + imgL[worst + 1:]
        trial_R = imgR[:worst] + imgR[worst + 1:]
        tL, tR, tS, nL, nR = calibrate_subset(
            trial_obj, trial_L, trial_R, img_shape, cal_flags)

        if retS - tS < MIN_IMPROVE:
            break  # dropping further no longer meaningfully helps

        print(f"  dropped view {ids[worst]} (view err "
              f"{max(eL[worst], eR[worst]):.3f}) -> {len(trial_obj)} views, "
              f"stereo RMS={tS:.4f}")
        ids = ids[:worst] + ids[worst + 1:]
        objpoints, imgL, imgR = trial_obj, trial_L, trial_R
        retL, retR, retS, L, R = tL, tR, tS, nL, nR

    return ids, objpoints, imgL, imgR, retL, retR, retS, L, R


def rectified_vertical_error(imgL, imgR, mls, dls, mrs, drs, RL, RR, PL, PR):
    """Mean |yL - yR| (px) of the calibration corners after rectification.

    The single most depth-relevant quality number: block matching searches
    along one row, so any vertical mismatch between corresponding points
    after rectification directly corrupts disparity. Reprojection RMS can
    look fine while this is poor (e.g. a weakly constrained R between the
    cameras). Aim for < 0.3px.
    """
    errs = []
    for cl, cr in zip(imgL, imgR):
        ul = cv2.undistortPoints(cl, mls, dls, R=RL, P=PL).reshape(-1, 2)
        ur = cv2.undistortPoints(cr, mrs, drs, R=RR, P=PR).reshape(-1, 2)
        errs.append(np.abs(ul[:, 1] - ur[:, 1]))
    errs = np.concatenate(errs)
    return float(errs.mean()), float(np.percentile(errs, 95))


def main():
    dry_run = "--dry-run" in sys.argv
    reject = "--no-reject" not in sys.argv
    cal_flags = cv2.CALIB_RATIONAL_MODEL if "--rational" in sys.argv else 0

    src = "calib_meta.json" if os.path.exists(META_FILE) else "legacy constants"
    print(f"Board: {BOARD_COLS}x{BOARD_ROWS} inner corners, square "
          f"{SQUARE_SIZE*1000:.2f}mm (from {src})")
    print("Detecting corners...")
    ids, objpoints, imgL, imgR, img_shape, n_found = detect_corners()
    usable = len(objpoints)

    if not usable:
        print(f"No usable pairs in ./{IN_DIR}/. Run capture_calibration_pairs.py first.")
        return
    print(f"\n{usable}/{n_found} pairs usable for calibration.")
    if usable < 6:
        print("Too few usable pairs to calibrate meaningfully. Stopping.")
        return
    if usable < MIN_PAIRS_FOR_WARNING:
        print(f"WARNING: proceeding with only {usable} usable pairs -- "
              f"treat resulting distortion coefficients with caution.")

    model = "rational (8-coeff)" if cal_flags else "plain (5-coeff)"
    print(f"\nCalibrating [model: {model}, outlier rejection: "
          f"{'on' if reject else 'off'}, threads: {cv2.getNumThreads()}]...")
    ids, objpoints, imgL, imgR, retL, retR, retS, L, R = reject_outliers(
        ids, objpoints, imgL, imgR, img_shape, cal_flags, reject)

    # --- final stereo calibration + rectification on the surviving views ---
    mtxL, distL = L[0], L[1]
    mtxR, distR = R[0], R[1]
    ret_s, mls, dls, mrs, drs, R_, T, E, F = cv2.stereoCalibrate(
        objpoints, imgL, imgR, mtxL, distL, mtxR, distR, img_shape,
        criteria=CRITERIA, flags=cv2.CALIB_FIX_INTRINSIC)

    rectify_scale = 0  # 0 = crop to valid region, 1 = keep all pixels
    RL, RR, PL, PR, Q, roi_l, roi_r = cv2.stereoRectify(
        mls, dls, mrs, drs, img_shape, R_, T, rectify_scale, (0, 0))

    left_map = cv2.initUndistortRectifyMap(mls, dls, RL, PL, img_shape, cv2.CV_16SC2)
    right_map = cv2.initUndistortRectifyMap(mrs, drs, RR, PR, img_shape, cv2.CV_16SC2)

    baseline = np.linalg.norm(T)
    dropped = usable - len(objpoints)
    vmean, v95 = rectified_vertical_error(imgL, imgR, mls, dls, mrs, drs, RL, RR, PL, PR)
    fxL, fyL, fxR, fyR = mtxL[0, 0], mtxL[1, 1], mtxR[0, 0], mtxR[1, 1]
    print("\n--- Calibration complete ---")
    print(f"Model: {model}   Resolution: {img_shape[0]}x{img_shape[1]}")
    print(f"Views used: {len(objpoints)}/{usable} ({dropped} dropped as outliers)")
    print(f"Left  RMS reprojection error: {retL:.4f}")
    print(f"Right RMS reprojection error: {retR:.4f}")
    print(f"Stereo RMS reprojection error: {ret_s:.4f}")
    print(f"Rectified vertical error: mean {vmean:.3f}px, 95th pct {v95:.3f}px "
          f"(aim < 0.3 mean)")
    print(f"Focal lengths px: L fx={fxL:.1f} fy={fyL:.1f} | R fx={fxR:.1f} fy={fyR:.1f}")
    print(f"Baseline (measured from calibration): {baseline*100:.2f} cm "
          f"(x={T[0,0]*100:.1f} y={T[1,0]*100:.1f} z={T[2,0]*100:.1f})")

    # Consistency warnings: identical webcam models should agree closely.
    warnings = []
    if abs(fxL - fyL) / fxL > 0.03 or abs(fxR - fyR) / fxR > 0.03:
        warnings.append("fx and fy differ by >3% in one camera (pixels are square "
                        "on these sensors) -- poorly constrained; add more tilted, "
                        "close-up and corner poses")
    if abs(fxL - fxR) / fxL > 0.05:
        warnings.append("left/right focal lengths differ by >5% on identical "
                        "cameras -- likely weak data; add more poses")
    if abs(T[2, 0]) > 0.1 * baseline:
        warnings.append("one camera sits noticeably in front of the other "
                        f"({T[2,0]*100:.1f}cm) -- mount both on one straight bar")
    if T[0, 0] > 0:
        warnings.append("T.x is positive: LEFT/RIGHT are swapped. Swap the two "
                        "USB plugs (or LEFT_DEV/RIGHT_DEV) and re-capture")
    if vmean > 0.5:
        warnings.append("rectified vertical error is high -- depth will be noisy")
    for w in warnings:
        print(f"WARNING: {w}")

    if dry_run:
        print(f"\n--dry-run: NOT writing {OUT_NPZ}")
    else:
        if os.path.exists(OUT_NPZ):
            os.makedirs("archive", exist_ok=True)
            backup = os.path.join("archive", time.strftime(
                "stereo_calibration_%Y%m%dT%H%M%S.npz"))
            shutil.copy2(OUT_NPZ, backup)
            print(f"Previous calibration backed up to {backup}")
        np.savez(
            OUT_NPZ,
            mtxL=mtxL, distL=distL,
            mtxR=mtxR, distR=distR,
            MLS=mls, dLS=dls, MRS=mrs, dRS=drs,
            R=R_, T=T, E=E, F=F,
            RL=RL, RR=RR, PL=PL, PR=PR, Q=Q,
            Left_Map1=left_map[0], Left_Map2=left_map[1],
            Right_Map1=right_map[0], Right_Map2=right_map[1],
            # quality record -- lets later tools see what they are relying on
            image_size=np.array(img_shape), square_size_m=np.float64(SQUARE_SIZE),
            stereo_rms=np.float64(ret_s), rect_vertical_err_px=np.float64(vmean),
        )
        print(f"Saved to {OUT_NPZ}")
        print("Any depth_correction.json fitted to the old calibration is now "
              "ignored automatically; re-run depth_correction.py.")

    print("\nRule of thumb: RMS < 0.5 is good, 0.5-1.0 is usable but check "
          "results carefully, > 1.0 means re-shoot more/better pairs before "
          "trusting any depth output from this calibration.")
    print("Sanity-check the baseline against a ruler measurement between the "
          "two lens centres (~74cm on this rig) -- a wrong baseline means a "
          "wrong square size or bad data, whatever the RMS says.")


if __name__ == "__main__":
    main()
