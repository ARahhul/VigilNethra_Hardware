#!/usr/bin/env python3
"""Combined recording session: stereo depth + IMU in ONE log, Pi Camera video
kept as a separate file with no log data mixed into it.

WHY THIS EXISTS (vs. running mpu6500.py / picam_record.py separately)
    picam_record.py's per-frame CSV is a sync-verification tool -- useful
    while proving the shared clock works (see sensors/sync_clock.py), but
    not what you actually want as a deliverable: a video file that also
    carries a same-sized CSV of nothing but timestamps is just clutter.
    This script instead produces exactly two outputs:
        1. a video file (Pi Camera, --video)          -- footage only
        2. ONE CSV (--log) with a row per depth sample -- diagnostics only
    Each log row carries a depth estimate (from the stereo webcam pair,
    via stereo_params.py -- the same matcher pipeline/disparity_test.py
    uses) AND the IMU reading taken at that same instant, so "was the rig
    moving/tilting when this depth reading looked wrong" is answerable
    from one file instead of cross-referencing three.

LOOP RATE
    Bounded by StereoBM compute time, not IMU or video: disparity_test.py's
    docstring measured ~54ms/frame (18.4fps) for this resolution/blockSize
    on the Pi's 4 threads. --rate defaults to 10Hz to leave headroom for
    the concurrent video encode; requesting a higher rate than the matcher
    can sustain just makes each loop iteration take as long as it takes
    (frames are captured fresh each iteration, never queued/dropped).

Run on the Pi (needs stereo_calibration.npz in the cwd -- see pipeline/):
    python3 sync_clock.py --start
    python3 record_session.py --seconds 60 --rate 10 \
        --log depth_imu_log.csv --video clip.h264
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 os.pardir, "pipeline"))
import stereo_params as sp  # noqa: E402

import sync_clock
from mpu6500 import MPU6500

LEFT_DEV = "/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.2:1.0-video-index0"
RIGHT_DEV = "/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.3:1.0-video-index0"
WIDTH, HEIGHT = 352, 288   # must match the resolution stereo_calibration.npz was built at
WARMUP_FRAMES = 10
SAMPLE_FRAC = 0.15         # centered ROI fraction, same convention as disparity_test.py


def open_cam(dev):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open {dev}")
    return cap


def start_picam_recording(video_path, width, height):
    """Start Pi Camera recording in the background; returns (picam2, encoder)
    to stop later, or (None, None) if picamera2 isn't available/requested."""
    from picamera2 import Picamera2
    from picamera2.encoders import H264Encoder

    picam2 = Picamera2()
    config = picam2.create_video_configuration(main={"size": (width, height)})
    picam2.configure(config)
    encoder = H264Encoder()
    picam2.start_recording(encoder, video_path)
    return picam2


def estimate_depth_m(gray_l, gray_r, stereo, Q):
    """Median depth (metres) in the centered ROI, or None if nothing usable."""
    disp = sp.compute_disparity(gray_l, gray_r, stereo=stereo)
    depth_m = sp.depth_from_disparity(disp, Q)
    roi_depth = sp.sample_roi_depth(depth_m, disp, *sp.centered_roi(SAMPLE_FRAC))
    valid_pct = (disp > 0).mean() * 100
    if len(roi_depth) == 0:
        return None, valid_pct
    return float(np.median(roi_depth)), valid_pct


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--rate", type=float, default=10.0, help="target log rows/sec")
    ap.add_argument("--log", default="depth_imu_log.csv")
    ap.add_argument("--video", default=None,
                     help="Pi Camera output path; omit to skip video recording")
    ap.add_argument("--video-width", type=int, default=1296)
    ap.add_argument("--video-height", type=int, default=972)
    ap.add_argument("--calib", default="stereo_calibration.npz")
    args = ap.parse_args()

    session = sync_clock.create_session()
    print(f"Attached to session {session['session_id']}")

    calib = np.load(args.calib)
    Q = calib["Q"]
    stereo = sp.make_matcher()

    left = open_cam(LEFT_DEV)
    right = open_cam(RIGHT_DEV)
    print(f"Warming up ({WARMUP_FRAMES} frames)...")
    for _ in range(WARMUP_FRAMES):
        left.grab()
        right.grab()
        left.retrieve()
        right.retrieve()

    imu = MPU6500()

    picam2 = None
    if args.video:
        picam2 = start_picam_recording(args.video, args.video_width, args.video_height)
        print(f"Recording video -> {args.video} (no log data mixed in)")

    period = 1.0 / args.rate
    rows_written = 0
    t_start = sync_clock.now()

    try:
        with open(args.log, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch_time", "elapsed_s", "depth_m", "depth_valid_pct",
                              "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"])
            print(f"Logging depth+IMU to {args.log} at ~{args.rate}Hz for {args.seconds}s")

            while (sync_clock.now() - t_start) < args.seconds:
                loop_t0 = sync_clock.now()

                gl = left.grab()
                gr = right.grab()
                ok_l, frame_l = left.retrieve()
                ok_r, frame_r = right.retrieve()
                if not (gl and gr and ok_l and ok_r):
                    print("WARNING: dropped a stereo pair capture", file=sys.stderr)
                    continue

                rect_l = cv2.remap(frame_l, calib["Left_Map1"], calib["Left_Map2"],
                                    cv2.INTER_LINEAR)
                rect_r = cv2.remap(frame_r, calib["Right_Map1"], calib["Right_Map2"],
                                    cv2.INTER_LINEAR)
                gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
                gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)

                depth_m, valid_pct = estimate_depth_m(gray_l, gray_r, stereo, Q)
                ax, ay, az, gx, gy, gz = imu.read()
                ts = sync_clock.now()

                # 3 decimal places on IMU fields: the MPU-6500 is not more
                # precise than that (see mpu6500.py's ACCEL_SCALE/GYRO_SCALE
                # -- 1/16384 g and 1/131 deg/s per LSB), so the raw Python
                # float's 8-9 trailing digits were noise, not signal.
                writer.writerow([f"{ts:.6f}", f"{sync_clock.elapsed(session):.6f}",
                                  "" if depth_m is None else f"{depth_m:.3f}",
                                  f"{valid_pct:.1f}",
                                  f"{ax:.3f}", f"{ay:.3f}", f"{az:.3f}",
                                  f"{gx:.3f}", f"{gy:.3f}", f"{gz:.3f}"])
                rows_written += 1

                sleep_left = period - (sync_clock.now() - loop_t0)
                if sleep_left > 0:
                    time.sleep(sleep_left)
    finally:
        left.release()
        right.release()
        if picam2 is not None:
            picam2.stop_recording()
            picam2.close()

    print(f"Wrote {rows_written} depth+IMU rows to {args.log}")


if __name__ == "__main__":
    main()
