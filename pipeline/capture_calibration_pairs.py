#!/usr/bin/env python3
"""
Dual-camera calibration pair capture -- headless, auto-save on clean detection.

No imshow (SSH/headless environment, no reliable display). A pose is saved
automatically the moment both cameras cleanly detect the full board, the
image is sharp, and the pose differs enough from every pose already saved.

BOARD (2026-12-10 accuracy rework)
    The previous board was 5x4 inner corners / 26mm squares shown on an iPad.
    At this rig's ~74cm baseline both cameras only overlap from ~1m out, where
    a 26mm square is a handful of pixels, so corner positions were imprecise
    and the resulting calibration was inconsistent (left/right focal lengths
    9% apart on identical webcams; ~8% depth bias). Use a large PRINTED board:
        * 9x6 inner corners (10x7 squares), ~55mm squares -> ~55x39cm,
          printed on A2 (or bigger) and glued FLAT to foam board or glass.
        * Measure a full row of squares with a ruler/calipers and divide,
          rather than trusting the printer's scaling. Pass it as --square-mm.
          A 1% error in square size is a 1% error in every distance.
    Board geometry is saved to calib_pairs/calib_meta.json, which
    run_stereo_calibration.py reads -- the two scripts cannot disagree.

RESOLUTION
    Default is now 640x480 (was 352x288). Depth error per pixel of disparity
    error scales with 1/focal_px, so ~1.8x the focal length in pixels gives
    ~1.8x finer depth steps. Calibration and recording MUST use the same
    resolution; record_session.py now reads it from the calibration itself.

COVERAGE
    Lens distortion is only measured where the board has been. The frame is
    split into a 3x3 grid and the script reports which cells (in BOTH
    cameras) are still uncovered, so the corners/edges don't get skipped.
    Also vary distance (about 1.2m to 4m) and tilt (+-30 deg) between poses.

Run on the Pi (rig in its final, rigid mounting -- calibration is only valid
until either camera moves):
    python3 lock_cameras.py                      # fix exposure first
    python3 capture_calibration_pairs.py --square-mm 55.2
    python3 capture_calibration_pairs.py --square-mm 55.2 --cols 9 --rows 6 --target 50

Ctrl+C to stop early. Saves land in ./calib_pairs/ as chessboard-L{n}.png /
chessboard-R{n}.png. Any existing pairs are moved to calib_pairs_old_<time>/
first, so a new session never mixes old and new rig geometry.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

# --- confirmed L/R device mapping (from cover-lens test) ---
from rig_devices import LEFT_DEV, RIGHT_DEV  # port mapping lives in rig_devices.py

WARMUP_FRAMES = 10         # absorb the known ~300-400ms startup USB reset
COOLDOWN_SECONDS = 1.0     # min gap between saves
OUT_DIR = "calib_pairs"
META_FILE = "calib_meta.json"
MIN_SHARPNESS = 60.0       # Laplacian variance inside the board; lower = blurred
MIN_POSE_CHANGE = 0.08     # fraction of frame width the board must move/scale

CORNER_FLAGS = cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE


def open_cam(dev, width, height):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open {dev}")
    got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if got != (width, height):
        raise RuntimeError(f"{dev} gave {got[0]}x{got[1]}, asked {width}x{height}")
    return cap


def grab_pair(left, right):
    """Grab-then-retrieve on both cameras to minimize inter-camera skew."""
    gl = left.grab()
    gr = right.grab()
    if not (gl and gr):
        return None, None
    ok_l, frame_l = left.retrieve()
    ok_r, frame_r = right.retrieve()
    if not (ok_l and ok_r):
        return None, None
    return frame_l, frame_r


def detect(gray, pattern):
    ok, corners = cv2.findChessboardCornersSB(gray, pattern, flags=CORNER_FLAGS)
    if not ok or corners.shape[0] != pattern[0] * pattern[1]:
        return None
    return corners.reshape(-1, 2)


def board_sharpness(gray, corners):
    x0, y0 = np.floor(corners.min(0)).astype(int)
    x1, y1 = np.ceil(corners.max(0)).astype(int)
    roi = gray[max(y0, 0):y1, max(x0, 0):x1]
    return float(cv2.Laplacian(roi, cv2.CV_64F).var()) if roi.size else 0.0


def pose_signature(corners, width):
    """(cx, cy, size, tilt) normalised by frame width -- cheap pose descriptor."""
    c = corners.mean(0) / width
    span = (corners.max(0) - corners.min(0)) / width
    first_row = corners[1] - corners[0]
    tilt = np.arctan2(first_row[1], first_row[0]) / np.pi
    return np.array([c[0], c[1], span[0], span[1], tilt])


def grid_cells(corners, width, height):
    cells = set()
    for x, y in corners:
        cells.add((min(int(3 * y / height), 2), min(int(3 * x / width), 2)))
    return cells


def coverage_text(cov_l, cov_r):
    missing = []
    names = [["top-left", "top", "top-right"], ["left", "centre", "right"],
             ["bottom-left", "bottom", "bottom-right"]]
    for r in range(3):
        for c in range(3):
            if (r, c) not in cov_l or (r, c) not in cov_r:
                missing.append(names[r][c])
    return "all 9 regions covered" if not missing else "still uncovered: " + ", ".join(missing)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--square-mm", type=float, required=True,
                    help="measured square size in mm (REQUIRED -- measure it)")
    ap.add_argument("--cols", type=int, default=9, help="inner corners across (default 9)")
    ap.add_argument("--rows", type=int, default=6, help="inner corners down (default 6)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--target", type=int, default=45, help="pairs to capture (default 45)")
    args = ap.parse_args()
    pattern = (args.cols, args.rows)

    try:
        import lock_cameras
        lock_cameras.apply_settings()
    except Exception as e:
        print(f"NOTE: could not apply locked camera settings ({e})")

    if os.path.isdir(OUT_DIR) and os.listdir(OUT_DIR):
        old = f"{OUT_DIR}_old_{time.strftime('%Y%m%dT%H%M%S')}"
        os.rename(OUT_DIR, old)
        print(f"Moved previous pairs to ./{old}/ (never mix old and new rig geometry)")
    os.makedirs(OUT_DIR, exist_ok=True)
    meta = {"cols": args.cols, "rows": args.rows,
            "square_m": args.square_mm / 1000.0,
            "width": args.width, "height": args.height,
            "captured": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(os.path.join(OUT_DIR, META_FILE), "w") as f:
        json.dump(meta, f, indent=2)

    left = open_cam(LEFT_DEV, args.width, args.height)
    right = open_cam(RIGHT_DEV, args.width, args.height)

    print(f"Board: {args.cols}x{args.rows} inner corners, square {args.square_mm:.2f}mm, "
          f"{args.width}x{args.height}")
    print(f"Warming up ({WARMUP_FRAMES} frames)...")
    for _ in range(WARMUP_FRAMES):
        grab_pair(left, right)
    print("Hold the board STILL in each pose; it saves automatically. Vary position "
          "(cover every region), distance (~1.2-4m) and tilt (up to ~30 deg).")
    print(f"Target: {args.target} pairs. Ctrl+C to stop early.\n")

    saved, last_save, streak = 0, 0.0, 0
    poses, cov_l, cov_r = [], set(), set()
    last_reason, last_reason_t = "", 0.0

    def note(reason):
        nonlocal last_reason, last_reason_t
        now = time.time()
        if reason != last_reason or now - last_reason_t > 5:
            print(f"   ({reason})")
            last_reason, last_reason_t = reason, now

    try:
        while saved < args.target:
            frame_l, frame_r = grab_pair(left, right)
            if frame_l is None or time.time() - last_save < COOLDOWN_SECONDS:
                continue
            gray_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)
            cl, cr = detect(gray_l, pattern), detect(gray_r, pattern)
            if cl is None or cr is None:
                streak = 0
                continue
            # require 2 consecutive clean detections -- debounce mid-motion frames
            streak += 1
            if streak < 2:
                continue
            sharp = min(board_sharpness(gray_l, cl), board_sharpness(gray_r, cr))
            if sharp < MIN_SHARPNESS:
                note(f"board blurred (sharpness {sharp:.0f} < {MIN_SHARPNESS:.0f}) -- hold still")
                continue
            sig = pose_signature(cl, args.width)
            if poses and min(np.abs(sig - p).max() for p in poses) < MIN_POSE_CHANGE:
                note("pose too similar to one already saved -- move/tilt the board")
                continue

            cv2.imwrite(os.path.join(OUT_DIR, f"chessboard-L{saved}.png"), frame_l)
            cv2.imwrite(os.path.join(OUT_DIR, f"chessboard-R{saved}.png"), frame_r)
            poses.append(sig)
            cov_l |= grid_cells(cl, args.width, args.height)
            cov_r |= grid_cells(cr, args.width, args.height)
            saved += 1
            last_save = time.time()
            streak = 0
            print(f"[{saved}/{args.target}] saved -- {coverage_text(cov_l, cov_r)}")
    except KeyboardInterrupt:
        print(f"\nStopped early by user. {saved} pairs saved.")

    left.release()
    right.release()
    print(f"\nDone. {saved} pairs in ./{OUT_DIR}/ ({coverage_text(cov_l, cov_r)})")
    print("Next: python3 run_stereo_calibration.py")


if __name__ == "__main__":
    main()
