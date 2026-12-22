#!/usr/bin/env python3
"""Combined recording session: stereo depth + IMU in ONE log, scene video
(left webcam by default, or the Pi Camera) kept as a separate file with no
log data mixed into it.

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
            clip.avi            left-webcam footage (--video-source left)
            clip_frames.csv     capture time of every clip.avi frame
            clip.h264           Pi Camera footage instead (--video-source picam)
            summary.txt         which rows are trustworthy -- see
                                describe_session.py

    Defaults previously wrote fixed filenames into the current directory,
    so a second run silently clobbered the first.

ACCURACY (2026-12-10)
    * Each log row now combines --avg stereo pairs (default 5): per-frame ROI
      medians are combined by a median with MAD outlier rejection
      (stereo_params.robust_combine), which removes single-frame gross
      failures from depth_m and cuts random noise by ~sqrt(N).
      depth_spread_m records the robust spread across those frames.
    * --matcher sgbm selects semi-global matching (slower, fewer gross errors).
    * Startup geometry check (stereo_params.check_pair_geometry) refuses to
      record if the feeds are swapped or the cameras have moved since
      calibration -- both produced plausible-looking but wrong depth before.
    * If depth_correction.json exists for THIS calibration and matcher, its
      known-distance correction is applied to depth_m; depth_raw_m keeps the
      uncorrected value. --no-correction disables it.
    * Camera exposure/white balance are locked from camera_settings.json
      (lock_cameras.py) so frames are consistent within and across runs.
    * Frame size comes from the calibration maps, so recording can never run
      at a different resolution than the calibration was built for -- except
      through a measured mode map (below), which resamples every frame into
      the calibration's geometry.

SCENE VIDEO FROM THE LEFT WEBCAM (2026-12-21)
    The Pi Camera's ribbon is too short to mount it on the car, so the left
    stereo webcam doubles as the scene camera (--video-source left, the
    default). Every left frame that depth is computed from is also written
    to clip.avi (MJPEG, quality 95), so video and depth come from the very
    same frames; clip_frames.csv gives each frame's capture time on the
    log's clock. Frames arrive in bursts of --avg pairs while the matcher
    runs in between, so the .avi's nominal --video-fps is only approximate;
    use clip_frames.csv for timing.

    Clarity: if mode_map.json exists (python3 mode_map.py measure), both
    cameras stream at its capture size (640x480: 3x the pixels of 352x288)
    and the video is kept at that size, while each frame is remapped into
    the 352x288 calibration geometry for depth in the same single remap.
    Without it, the video is 352x288. Raw frames are stored unenhanced, as
    evidence should be; sharpening or upscaling belongs in the analysis
    pipeline's preprocessing.

Run on the Pi (needs stereo_calibration.npz in the cwd -- see pipeline/):
    python3 sync_clock.py --start
    python3 record_session.py --seconds 60 --rate 10
    python3 record_session.py --seconds 60 --tag hallway15m
    python3 record_session.py --seconds 60 --no-video     # log only
    python3 record_session.py --seconds 60 --matcher sgbm --avg 9
    python3 record_session.py --seconds 60 --capture-size calib  # 352x288 video
    python3 record_session.py --seconds 60 --video-source picam  # Pi Camera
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

import mode_map
import sync_clock
from mpu6500 import MPU6500

from rig_devices import LEFT_DEV, RIGHT_DEV  # port mapping lives in rig_devices.py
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


def calib_size(calib):
    """(width, height) the calibration maps were built for."""
    h, w = calib["Left_Map1"].shape[:2]
    return w, h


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
        raise RuntimeError(f"{dev} delivered {got[0]}x{got[1]} but recording needs "
                           f"{width}x{height}")
    return cap


def startup_geometry_check(gray_l, gray_r, stereo, force=False):
    """Refuse to record if the pair no longer matches the calibration."""
    g = sp.check_pair_geometry(gray_l, gray_r)
    if not g["conclusive"]:
        print(f"Geometry check inconclusive ({g['n']} feature matches -- scene has "
              f"too little texture); falling back to the valid-pixel check.")
        # Always StereoBM here, whatever matcher records: verify_orientation's
        # 2x threshold was measured with BM. SGBM fills more pixels in BOTH
        # orders, which shrank a real swap to 1.6x and let it pass in testing.
        bm = sp.make_matcher(algo="bm", width=gray_l.shape[1])
        _, n_cfg, n_swp = sp.verify_orientation(gray_l, gray_r, stereo=bm)
        print(f"Orientation check OK (configured={n_cfg} vs swapped={n_swp} valid px)")
        return g
    print(f"Geometry check: {g['n']} matches, disparity {g['dx_median']:+.1f}px, "
          f"vertical offset {g['dy_median']:+.2f}px (mean |dy| {g['dy_abs_mean']:.2f}px)")
    problems = []
    if g["swapped"]:
        problems.append("LEFT/RIGHT feeds are SWAPPED (features shift the wrong way). "
                        "Swap the two webcam USB plugs between hub ports.")
    if g["misaligned"]:
        problems.append(f"cameras have MOVED since calibration (rectified vertical "
                        f"offset {g['dy_median']:+.1f}px; must be under ~2px). Fix the "
                        f"mount and re-run capture_calibration_pairs.py + "
                        f"run_stereo_calibration.py.")
    if problems:
        msg = "Depth from this pair would be wrong:\n  - " + "\n  - ".join(problems)
        if not force:
            raise sp.PairGeometryError(msg + "\n(--force records anyway.)")
        print("WARNING (--force): " + msg)
    return g


def estimate_depth_avg(left, right, maps, stereo, Q, n_frames, use_wls, first_pair=None,
                       video=None):
    """Robust depth from n_frames fresh pairs (each left frame also goes to `video`).

    Returns (depth_m or None, spread_m, frames_used, mean valid %, mean ROI samples).
    """
    meds, valid, nroi = [], [], []
    for i in range(n_frames):
        if i == 0 and first_pair is not None:
            gray_l, gray_r = first_pair
        else:
            gray_l, gray_r = grab_rectified_gray(left, right, maps, video)
            if gray_l is None:
                continue
        d, v, n = estimate_depth_m(gray_l, gray_r, stereo, Q, use_wls)
        valid.append(v)
        nroi.append(n)
        if d is not None:
            meds.append(d)
    depth, spread, used = sp.robust_combine(meds)
    return (depth, spread, used,
            float(np.mean(valid)) if valid else 0.0,
            int(np.mean(nroi)) if nroi else 0)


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


class LeftVideo:
    """Left-webcam frames -> MJPEG .avi, plus a CSV with each frame's capture time.

    Frames arrive irregularly (a burst of --avg pairs, then the matcher runs),
    so the .avi header's frame rate is nominal only; <name>_frames.csv holds
    the real capture time of every frame on the same clock as the depth log.
    """

    def __init__(self, path, size, fps, session):
        self.path = path
        self.session = session
        self.writer = cv2.VideoWriter(path, cv2.CAP_OPENCV_MJPEG,
                                      cv2.VideoWriter_fourcc(*"MJPG"), fps, tuple(size))
        if not self.writer.isOpened():
            raise RuntimeError(f"could not open a video writer for {path}")
        self.writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
        self.frames_path = os.path.splitext(path)[0] + "_frames.csv"
        self._f = open(self.frames_path, "w", newline="")
        self._csv = csv.writer(self._f)
        self._csv.writerow(["frame", "epoch_time", "elapsed_s"])
        self.n = 0
        self.t_first = self.t_last = None

    def write(self, frame, t):
        self.writer.write(frame)
        self._csv.writerow([self.n, f"{t:.6f}", f"{t - self.session['start_epoch']:.6f}"])
        self.n += 1
        self.t_first = t if self.t_first is None else self.t_first
        self.t_last = t

    def close(self):
        self.writer.release()
        self._f.close()
        span = (self.t_last - self.t_first) if self.n > 1 else 0.0
        fps = (self.n - 1) / span if span > 0 else 0.0
        print(f"Video: {self.n} frames over {span:.1f}s (~{fps:.1f} fps) -> {self.path}")


def grab_rectified_gray(left, right, maps, video=None):
    """One synchronized pair, rectified into the calibration's geometry and
    greyscaled. (None, None) on failure.

    maps = (left_map1, left_map2, right_map1, right_map2): the calibration's
    own maps, or the mode_map.compose_maps() versions that read from a larger
    capture size. If `video` is given, the raw left frame (full capture size)
    is written to it -- the same frame this pair's depth comes from.
    """
    t_grab = sync_clock.now()
    gl = left.grab()
    gr = right.grab()
    ok_l, frame_l = left.retrieve()
    ok_r, frame_r = right.retrieve()
    if not (gl and gr and ok_l and ok_r):
        return None, None
    if video is not None:
        video.write(frame_l, t_grab)
    lm1, lm2, rm1, rm2 = maps
    # Grey first, then remap: the same result (both steps are linear) for a
    # third of the remap work, which matters once frames are 640x480.
    return (cv2.remap(cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY), lm1, lm2, cv2.INTER_LINEAR),
            cv2.remap(cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY), rm1, rm2, cv2.INTER_LINEAR))


def estimate_depth_m(gray_l, gray_r, stereo, Q, use_wls=False):
    """(median depth in metres or None, coverage %, ROI sample count).

    roi_samples is returned because it is the one per-row quantity that
    correlates with trustworthiness: depth_valid_pct does NOT separate good
    rows from the ~10% gross failures (both sit near 0.5-1.0%), whereas
    failures skew toward low sample counts. It is a weak signal, not a gate
    -- a failure has been observed at 111 samples -- so it is recorded for
    downstream filtering rather than used to drop rows here.
    """
    disp = sp.compute_disparity(gray_l, gray_r, stereo=stereo, use_wls=use_wls)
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
                     help="video output path. Omit to record video into "
                          "the run folder; use --no-video to skip video.")
    ap.add_argument("--no-video", action="store_true",
                     help="skip video recording entirely")
    ap.add_argument("--video-source", choices=["left", "picam"], default="left",
                     help="scene video from the left stereo webcam (default) or "
                          "the Pi Camera")
    ap.add_argument("--video-fps", type=float, default=10.0,
                     help="nominal frame rate written into clip.avi's header "
                          "(real frame times are in clip_frames.csv)")
    ap.add_argument("--capture-size", default="auto",
                     help="webcam capture size: 'auto' (mode_map.json's size if "
                          "it exists, else the calibration's), 'calib', or WxH "
                          "such as 640x480 (needs a matching mode_map.json)")
    ap.add_argument("--mode-map", default=mode_map.MODE_MAP_FILE,
                     help="capture-size mapping made by mode_map.py measure")
    ap.add_argument("--sessions-dir", default=SESSIONS_DIR,
                     help=f"root for run folders (default {SESSIONS_DIR})")
    ap.add_argument("--tag", default=None,
                     help="optional label appended to the run folder name, "
                          "e.g. --tag hallway15m")
    ap.add_argument("--video-width", type=int, default=1296, help="Pi Camera only")
    ap.add_argument("--video-height", type=int, default=972, help="Pi Camera only")
    ap.add_argument("--calib", default="stereo_calibration.npz")
    ap.add_argument("--matcher", choices=["bm", "sgbm"], default=sp.MATCHER,
                     help=f"stereo matcher (default {sp.MATCHER})")
    ap.add_argument("--wls", action="store_true", help="add WLS disparity filtering")
    ap.add_argument("--avg", type=int, default=5,
                     help="stereo pairs combined per log row (default 5; 1 = old behaviour)")
    ap.add_argument("--no-correction", action="store_true",
                     help="do not apply depth_correction.json")
    ap.add_argument("--force", action="store_true",
                     help="record even if the geometry check fails")
    args = ap.parse_args()
    args.avg = max(1, args.avg)

    session = sync_clock.create_session()
    print(f"Attached to session {session['session_id']}")

    run_dir = make_run_dir(args.sessions_dir, args.tag)
    log_path = args.log or os.path.join(run_dir, "depth_imu_log.csv")
    if args.no_video:
        video_path = None
    else:
        default_name = "clip.avi" if args.video_source == "left" else "clip.h264"
        video_path = args.video or os.path.join(run_dir, default_name)
    print(f"Run folder: {run_dir}")

    calib = np.load(args.calib)
    Q = calib["Q"]
    width, height = calib_size(calib)
    stereo = sp.make_matcher(algo=args.matcher, width=width)
    matcher_name = args.matcher + ("+wls" if args.wls else "")
    fit = None if args.no_correction else sp.load_correction(args.calib, matcher_name)
    print(f"Matcher: {matcher_name} at {width}x{height}, {args.avg} pair(s) per row, "
          f"correction: {'applied' if fit else 'none'}")

    # Capture size. Depth always runs in the calibration's geometry; a larger
    # capture (sharper video) is allowed only through a measured mode map,
    # whose affine is folded into the rectification maps.
    maps = (calib["Left_Map1"], calib["Left_Map2"],
            calib["Right_Map1"], calib["Right_Map2"])
    cap_w, cap_h = width, height
    if args.capture_size != "calib":
        mm = mode_map.load_mode_map(args.mode_map, (width, height))
        if args.capture_size != "auto":
            try:
                want = mode_map.parse_size(args.capture_size)
            except argparse.ArgumentTypeError as e:
                sys.exit(f"--capture-size: {e}")
            if want != (width, height) and (mm is None or tuple(mm["capture_size"]) != want):
                sys.exit(f"No {args.mode_map} for {want[0]}x{want[1]}. Run "
                         f"`python3 mode_map.py measure --size {want[0]}x{want[1]}` first.")
            if want == (width, height):
                mm = None
        if mm:
            cap_w, cap_h = mm["capture_size"]
            maps = (*mode_map.compose_maps(calib["Left_Map1"], calib["Left_Map2"],
                                           mm["left"]["affine"]),
                    *mode_map.compose_maps(calib["Right_Map1"], calib["Right_Map2"],
                                           mm["right"]["affine"]))
    print(f"Webcams capture at {cap_w}x{cap_h}"
          + ("" if (cap_w, cap_h) == (width, height) else
             f", resampled to {width}x{height} for depth (mode map {args.mode_map})"))

    try:
        import lock_cameras
        lock_cameras.apply_settings(size=(cap_w, cap_h))
    except Exception as e:
        print(f"NOTE: could not apply locked camera settings ({e})")

    left = open_cam(LEFT_DEV, cap_w, cap_h)
    right = open_cam(RIGHT_DEV, cap_w, cap_h)
    print(f"Warming up ({WARMUP_FRAMES} frames)...")
    for _ in range(WARMUP_FRAMES):
        left.grab()
        right.grab()
        left.retrieve()
        right.retrieve()

    # Fail fast if the cameras are swapped or have moved since calibration --
    # one second here versus an entire session of plausible-looking garbage.
    gl0, gr0 = grab_rectified_gray(left, right, maps)
    if gl0 is None:
        raise RuntimeError("could not capture a pair for the geometry check")
    # Locked exposure does not follow the room: when the light changes after
    # lock_cameras.py, frames go dark (measured: 109 -> 22 mean grey) and
    # matching collapses. Say so instead of recording a mostly empty log.
    lum = (float(gl0.mean()) + float(gr0.mean())) / 2
    if lum < 50 or lum > 190:
        print(f"WARNING: frames are {'dark' if lum < 50 else 'bright'} (mean grey "
              f"{lum:.0f}, tuned for ~110). The lighting has changed since "
              f"lock_cameras.py -- re-run it, or depth will be unreliable.")
    try:
        startup_geometry_check(gl0, gr0, stereo, force=args.force)
    except Exception:
        left.release()
        right.release()
        raise

    imu = MPU6500()
    if imu.gyro_bias == (0.0, 0.0, 0.0):
        print("NOTE: no gyro bias calibration found. Run "
              "`python3 mpu6500.py --calibrate-gyro` if you intend to "
              "integrate orientation from the gyro.")

    picam2 = None
    video = None
    if video_path:
        try:
            if args.video_source == "picam":
                picam2 = start_picam_recording(video_path, args.video_width,
                                               args.video_height)
            else:
                video = LeftVideo(video_path, (cap_w, cap_h), args.video_fps, session)
        except Exception:
            left.release()
            right.release()
            raise
        print(f"Recording {args.video_source} video"
              + (f" at {cap_w}x{cap_h}" if video else "")
              + f" -> {video_path} (no log data mixed in)")

    period = 1.0 / args.rate
    rows_written = 0
    t_start = sync_clock.now()

    try:
        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            # New columns are appended at the END so tools that read the
            # original column positions keep working.
            writer.writerow(["epoch_time", "elapsed_s", "depth_m", "depth_valid_pct",
                              "roi_samples", "imu_frame_dt_ms",
                              "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps",
                              "depth_raw_m", "depth_spread_m", "frames_used",
                              "matcher", "corrected"])
            print(f"Logging depth+IMU to {log_path} at ~{args.rate}Hz for {args.seconds}s")

            while (sync_clock.now() - t_start) < args.seconds:
                loop_t0 = sync_clock.now()

                t_frame = sync_clock.now()   # stereo pair acquisition instant
                gray_l, gray_r = grab_rectified_gray(left, right, maps, video)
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

                raw_m, spread_m, used, valid_pct, n_roi = estimate_depth_avg(
                    left, right, maps, stereo, Q, args.avg, args.wls,
                    first_pair=(gray_l, gray_r), video=video)
                depth_m = sp.apply_correction(raw_m, fit) if fit else raw_m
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
                                  f"{gx:.3f}", f"{gy:.3f}", f"{gz:.3f}",
                                  "" if raw_m is None else f"{raw_m:.4f}",
                                  "" if spread_m is None else f"{spread_m:.4f}",
                                  used, matcher_name, int(bool(fit))])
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
        if video is not None:
            video.close()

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
