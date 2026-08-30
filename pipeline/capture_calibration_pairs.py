#!/usr/bin/env python3
"""
Dual-camera calibration pair capture -- headless, auto-save on clean detection.

No imshow (SSH/headless environment, no reliable display). A pose is saved
automatically the moment both cameras cleanly detect the full board, with a
cooldown so the same physical pose isn't saved multiple times while you're
still holding the board in one place.

Confirmed board: 6x5 squares -> 5x4 inner corners (20 points/image), displayed
full-screen on an iPad (7th/8th/9th gen, 10.2in, 2160x1620 @264ppi -- all
three share this panel). Chosen this small after the baseline widened to
~75-80cm: at the ~1.0-1.5m distance needed for both cameras' fields of view
to overlap at that baseline, the original 9x7 printed board's squares would
be a few pixels wide and undetectable, so the grid was shrunk to keep squares
large even though that means fewer corners per view (compensate by capturing
more pairs).
Confirmed square size: 26mm, measured with a ruler directly off the iPad
screen (not assumed from the display's rated PPI).

Run on the Pi:
    python3 capture_calibration_pairs.py

Ctrl+C to stop early (e.g. once you have enough pairs). Saves land in
./calib_pairs/ as chessboard-L{n}.png / chessboard-R{n}.png, matching the
naming convention Calibrate.py (the companion script) expects.
"""
import os
import sys
import time
import cv2

# --- confirmed board parameters ---
BOARD_COLS = 5   # inner corners, horizontal
BOARD_ROWS = 4   # inner corners, vertical
SQUARE_SIZE_M = 0.026  # measured with ruler off the iPad screen -> meters

# --- confirmed L/R device mapping (from cover-lens test) ---
LEFT_DEV  = "/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.3:1.0-video-index0"
RIGHT_DEV = "/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.2:1.0-video-index0"

WIDTH, HEIGHT = 352, 288
TARGET_PAIRS = 40          # more views than before -- compensates for fewer
                           # corners/view (20 vs the old board's 48)
WARMUP_FRAMES = 10         # absorb the known ~300-400ms startup USB reset
COOLDOWN_SECONDS = 1.5     # min gap between saves, so one pose = one save
OUT_DIR = "calib_pairs"

CORNER_FLAGS = cv2.CALIB_CB_ACCURACY  # kept from the reference implementation
CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def open_cam(dev):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open {dev}")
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


def detect_both(frame_l, frame_r):
    gray_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)

    ret_l, corners_l = cv2.findChessboardCornersSB(
        gray_l, (BOARD_COLS, BOARD_ROWS), flags=CORNER_FLAGS)
    ret_r, corners_r = cv2.findChessboardCornersSB(
        gray_r, (BOARD_COLS, BOARD_ROWS), flags=CORNER_FLAGS)

    if not (ret_l and ret_r):
        return False
    if corners_l.shape[0] != BOARD_ROWS * BOARD_COLS:
        return False
    if corners_r.shape[0] != BOARD_ROWS * BOARD_COLS:
        return False
    return True


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    left = open_cam(LEFT_DEV)
    right = open_cam(RIGHT_DEV)

    print(f"Board: {BOARD_COLS}x{BOARD_ROWS} inner corners, "
          f"square size {SQUARE_SIZE_M*1000:.2f}mm")
    print(f"Warming up ({WARMUP_FRAMES} frames, absorbs known startup USB reset)...")
    for _ in range(WARMUP_FRAMES):
        grab_pair(left, right)
    print("Warmup done. Starting capture -- hold the board steady in different "
          "poses (angles, distances, positions across the frame).")
    print(f"Target: {TARGET_PAIRS} pairs. Ctrl+C to stop early.\n")

    saved = 0
    last_save = 0.0
    attempts = 0
    detected_streak = 0

    try:
        while saved < TARGET_PAIRS:
            frame_l, frame_r = grab_pair(left, right)
            if frame_l is None:
                attempts += 1
                continue
            attempts += 1

            now = time.time()
            if now - last_save < COOLDOWN_SECONDS:
                continue

            if detect_both(frame_l, frame_r):
                detected_streak += 1
                # require 2 consecutive clean detections before saving --
                # cheap debounce against a single lucky frame mid-motion
                if detected_streak >= 2:
                    path_l = os.path.join(OUT_DIR, f"chessboard-L{saved}.png")
                    path_r = os.path.join(OUT_DIR, f"chessboard-R{saved}.png")
                    cv2.imwrite(path_l, frame_l)
                    cv2.imwrite(path_r, frame_r)
                    saved += 1
                    last_save = now
                    detected_streak = 0
                    print(f"[{saved}/{TARGET_PAIRS}] saved (after {attempts} "
                          f"grab attempts) -- move to a new pose")
            else:
                detected_streak = 0

    except KeyboardInterrupt:
        print(f"\nStopped early by user. {saved} pairs saved.")

    left.release()
    right.release()
    print(f"\nDone. {saved} pairs in ./{OUT_DIR}/")
    print("Next: run run_stereo_calibration.py against this folder.")


if __name__ == "__main__":
    main()
