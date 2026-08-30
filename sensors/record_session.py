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

OUTPUT LAYOUT
    Every run creates its own timestamped folder so nothing is overwritten:

        ~/sessions/20260830T224228_hallway15m/
            depth_imu_log.csv   raw measurements, one row per sample
            clip.h264           Pi Camera footage (no log data mixed in)
            summary.txt         which rows are trustworthy -- see
                                describe_session.py

    Defaults previously wrote fixed filenames into the current directory,
    so a second run silently clobbered the first.

Run on the Pi (needs stereo_calibration.npz in the cwd -- see pipeline/):
    python3 sync_clock.py --start
    python3 record_session.py --seconds 60 --rate 10
    python3 record_session.py --seconds 60 --tag hallway15m
    python3 record_session.py --seconds 60 --no-video     # log only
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

# Each run gets its own timestamped folder here, so nothing is ever silently
# overwritten by the next run and a session's log, video and summary stay
# together. Previously everything defaulted to fixed names in the current
# directory, which meant a second run clobbered the first.
SESSIONS_DIR = os.path.expanduser("~/sessions")


def make_run_dir(sessions_dir, tag=None):
    """Create and return ~/sessions/<timestamp>[_tag]/ for this run."""
    name = time.strftime("%Y%m%dT%H%M%S", time.localtime())
    if tag:
        # keep the folder name shell-friendly
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in tag)
        name = f"{name}_{safe}"
    path = os.path.join(sessions_dir, name)
    os.makedirs(path, exist_ok=True)
    return path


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


def grab_rectified_gray(left, right, calib):
    """One synchronized pair, rectified and greyscaled. (None, None) on failure."""
    gl = left.grab()
    gr = right.grab()
    ok_l, frame_l = left.retrieve()
    ok_r, frame_r = right.retrieve()
    if not (gl and gr and ok_l and ok_r):
        return None, None
    rect_l = cv2.remap(frame_l, calib["Left_Map1"], calib["Left_Map2"],
                       cv2.INTER_LINEAR)
    rect_r = cv2.remap(frame_r, calib["Right_Map1"], calib["Right_Map2"],
                       cv2.INTER_LINEAR)
    return (cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY))


def estimate_depth_m(gray_l, gray_r, stereo, Q):
    """(median depth in metres or None, coverage %, ROI sample count).

    roi_samples is returned because it is the one per-row quantity that
    correlates with trustworthiness: depth_valid_pct does NOT separate good
    rows from the ~10% gross failures (both sit near 0.5-1.0%), whereas
    failures skew toward low sample counts. It is a weak signal, not a gate
    -- a failure has been observed at 111 samples -- so it is recorded for
    downstream filtering rather than used to drop rows here.
    """
    disp = sp.compute_disparity(gray_l, gray_r, stereo=stereo)
    depth_m = sp.depth_from_disparity(disp, Q)
    roi_depth = sp.sample_roi_depth(depth_m, disp, *sp.centered_roi(SAMPLE_FRAC))
    valid_pct = (disp > 0).mean() * 100
    if len(roi_depth) == 0:
        return None, valid_pct, 0
    return float(np.median(roi_depth)), valid_pct, len(roi_depth)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--rate", type=float, default=10.0, help="target log rows/sec")
    ap.add_argument("--log", default=None,
                     help="log path; default is a timestamped file inside "
                          "the run's own folder under ~/sessions/")
    ap.add_argument("--video", default=None,
                     help="Pi Camera output path. Omit to record video into "
                          "the run folder; use --no-video to skip video.")
    ap.add_argument("--no-video", action="store_true",
                     help="skip Pi Camera recording entirely")
    ap.add_argument("--sessions-dir", default=SESSIONS_DIR,
                     help=f"root for run folders (default {SESSIONS_DIR})")
    ap.add_argument("--tag", default=None,
                     help="optional label appended to the run folder name, "
                          "e.g. --tag hallway15m")
    ap.add_argument("--video-width", type=int, default=1296)
    ap.add_argument("--video-height", type=int, default=972)
    ap.add_argument("--calib", default="stereo_calibration.npz")
    args = ap.parse_args()

    session = sync_clock.create_session()
    print(f"Attached to session {session['session_id']}")

    run_dir = make_run_dir(args.sessions_dir, args.tag)
    log_path = args.log or os.path.join(run_dir, "depth_imu_log.csv")
    if args.no_video:
        video_path = None
    else:
        video_path = args.video or os.path.join(run_dir, "clip.h264")
    print(f"Run folder: {run_dir}")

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

    # Fail fast if the cameras are swapped -- one second here versus an
    # entire session of plausible-looking garbage. See stereo_params.
    gl0, gr0 = grab_rectified_gray(left, right, calib)
    if gl0 is None:
        raise RuntimeError("could not capture a pair for the orientation check")
    _, n_cfg, n_swp = sp.verify_orientation(gl0, gr0, stereo=stereo)
    print(f"Orientation check OK (configured={n_cfg} vs swapped={n_swp} valid px)")

    imu = MPU6500()
    if imu.gyro_bias == (0.0, 0.0, 0.0):
        print("NOTE: no gyro bias calibration found. Run "
              "`python3 mpu6500.py --calibrate-gyro` if you intend to "
              "integrate orientation from the gyro.")

    picam2 = None
    if video_path:
        picam2 = start_picam_recording(video_path, args.video_width, args.video_height)
        print(f"Recording video -> {video_path} (no log data mixed in)")

    period = 1.0 / args.rate
    rows_written = 0
    t_start = sync_clock.now()

    try:
        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch_time", "elapsed_s", "depth_m", "depth_valid_pct",
                              "roi_samples", "imu_frame_dt_ms",
                              "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"])
            print(f"Logging depth+IMU to {log_path} at ~{args.rate}Hz for {args.seconds}s")

            while (sync_clock.now() - t_start) < args.seconds:
                loop_t0 = sync_clock.now()

                t_frame = sync_clock.now()   # stereo pair acquisition instant
                gray_l, gray_r = grab_rectified_gray(left, right, calib)
                if gray_l is None:
                    print("WARNING: dropped a stereo pair capture", file=sys.stderr)
                    continue

                # Read the IMU IMMEDIATELY after the frame grab, BEFORE the
                # depth computation. Doing it after cost ~200ms of skew: the
                # StereoBM pass (~140ms) sat between the two sensors, so
                # every IMU sample described the rig ~0.2s after its frame.
                # This is only visible because imu_frame_dt_ms is recorded --
                # it was invisible for the whole session before that.
                t_imu = sync_clock.now()
                ax, ay, az, gx, gy, gz = imu.read()

                depth_m, valid_pct, n_roi = estimate_depth_m(gray_l, gray_r, stereo, Q)
                ts = sync_clock.now()

                # Measured IMU-vs-frame offset for THIS row. The two sensors
                # are sampled sequentially in one thread, so they are not
                # simultaneous; recording the gap makes the misalignment
                # explicit instead of implied. This is the software-side
                # component only -- it does not include either sensor's
                # internal acquisition latency, which needs a physical
                # shared-event calibration to characterise.
                imu_frame_dt_ms = (t_imu - t_frame) * 1000.0

                # 3 decimal places on IMU fields: the MPU-6500 is not more
                # precise than that (see mpu6500.py's ACCEL_SCALE/GYRO_SCALE
                # -- 1/16384 g and 1/131 deg/s per LSB), so the raw Python
                # float's 8-9 trailing digits were noise, not signal.
                writer.writerow([f"{ts:.6f}", f"{sync_clock.elapsed(session):.6f}",
                                  "" if depth_m is None else f"{depth_m:.3f}",
                                  f"{valid_pct:.1f}", n_roi,
                                  f"{imu_frame_dt_ms:.1f}",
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

    print(f"Wrote {rows_written} depth+IMU rows to {log_path}")

    # Write the human/LLM-readable summary next to the raw log, so a run
    # folder is self-contained: raw data, video, and the interpretation that
    # states which rows are trustworthy. Without this the summary is an extra
    # step people forget, and the raw CSV gets read as if every row were real.
    try:
        import describe_session
        with open(log_path, newline="") as f:
            rows = list(csv.DictReader(f))
        if rows:
            summary_path = os.path.join(os.path.dirname(log_path) or ".",
                                        "summary.txt")
            with open(summary_path, "w") as f:
                f.write(describe_session.describe(rows, 7) + "\n")
            print(f"Wrote summary to {summary_path}")
    except Exception as e:   # never lose a recording over a reporting failure
        print(f"NOTE: could not write summary ({e}). Raw log is unaffected; "
              f"run: python3 describe_session.py {log_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
