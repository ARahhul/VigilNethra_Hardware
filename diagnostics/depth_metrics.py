#!/usr/bin/env python3
"""Quantitative evaluation of the depth pipeline against a measured target.

WHY THIS EXISTS
    Judging the rig by re-running disparity_test.py and eyeballing the
    printed number is how the swapped-camera bug survived as long as it
    did: single readings look plausible in isolation, and the tell was
    only visible in their SPREAD across repeats. This runs N trials from
    one camera session and reports accuracy, precision and reliability
    separately, because they fail independently -- a rig can be unbiased
    on average while being unusable run-to-run, and vice versa.

    Cameras are opened ONCE and reused for all trials. Re-opening per
    trial (what a shell loop over disparity_test.py does) pays the
    ~300-400ms USB stream-negotiation stall every time and conflates
    capture startup variance with matcher variance.

METRICS
    Accuracy (bias)   -- MAE, RMSE, AbsRel, and mean signed error. Signed
                         error matters here: this rig's known failure modes
                         are directional (a too-small disparity always reads
                         too FAR), so a signed bias is diagnostic while
                         |error| alone hides the cause.
    Precision         -- std dev and coefficient of variation across trials.
    delta thresholds  -- the standard depth-estimation accuracy metric:
                         fraction of trials with max(pred/gt, gt/pred) <
                         1.25^n. Reported for n=1,2,3.
    Reliability       -- valid disparity coverage, ROI sample count, and the
                         rate of trials that produced no reading at all or
                         landed outside a plausible band.

    Trials are ALSO reported with outliers excluded, since a single failed
    match can dominate RMSE and hide otherwise-good behaviour. Both numbers
    are shown -- the filtered one is not the headline.

Run on the Pi:
    python3 depth_metrics.py 260              # 20 trials vs a 260cm target
    python3 depth_metrics.py 260 --trials 40
    python3 depth_metrics.py 260 --wls        # evaluate the WLS path instead
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, "pipeline"))
import stereo_params as sp  # noqa: E402

LEFT_DEV = "/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.2:1.0-video-index0"
RIGHT_DEV = "/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.3:1.0-video-index0"
WIDTH, HEIGHT = 352, 288
WARMUP_FRAMES = 10
SAMPLE_FRAC = 0.15

# A trial is counted as a gross failure (not just an inaccurate reading) if
# it lands outside this band around ground truth. Kept wide deliberately --
# this is meant to catch "the matcher locked onto nothing", not to quietly
# discard merely-poor readings.
GROSS_FAILURE_FACTOR = 2.0


def open_cam(dev):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open {dev}")
    return cap


def one_trial(left, right, calib, Q, stereo, use_wls):
    """One capture -> (depth_cm or None, coverage_pct, roi_sample_count)."""
    left.grab()
    right.grab()
    ok_l, frame_l = left.retrieve()
    ok_r, frame_r = right.retrieve()
    if not (ok_l and ok_r):
        return None, 0.0, 0

    rect_l = cv2.remap(frame_l, calib["Left_Map1"], calib["Left_Map2"],
                       cv2.INTER_LINEAR)
    rect_r = cv2.remap(frame_r, calib["Right_Map1"], calib["Right_Map2"],
                       cv2.INTER_LINEAR)
    gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)

    disp = sp.compute_disparity(gray_l, gray_r, stereo=stereo, use_wls=use_wls)
    depth = sp.depth_from_disparity(disp, Q)
    roi = sp.sample_roi_depth(depth, disp, *sp.centered_roi(SAMPLE_FRAC))
    coverage = (disp > 0).mean() * 100.0
    if len(roi) == 0:
        return None, coverage, 0
    return float(np.median(roi)) * 100.0, coverage, len(roi)


def summarize(preds, gt_cm, label):
    """Accuracy/precision block over a list of predictions in cm."""
    if not preds:
        print(f"  {label}: no readings")
        return
    p = np.array(preds, dtype=float)
    err = p - gt_cm                       # signed: + means reads too FAR
    abs_err = np.abs(err)
    ratio = np.maximum(p / gt_cm, gt_cm / p)

    print(f"  {label} (n={len(p)})")
    print(f"    mean estimate    : {p.mean():8.1f} cm   (ground truth {gt_cm:.1f} cm)")
    print(f"    mean signed error: {err.mean():+8.1f} cm  ({err.mean()/gt_cm*100:+.1f}%)")
    print(f"    MAE              : {abs_err.mean():8.1f} cm")
    print(f"    RMSE             : {np.sqrt((err**2).mean()):8.1f} cm")
    print(f"    AbsRel           : {(abs_err/gt_cm).mean():8.3f}")
    print(f"    std dev (spread) : {p.std():8.1f} cm   (CoV {p.std()/p.mean()*100:.1f}%)")
    print(f"    min / max        : {p.min():8.1f} / {p.max():.1f} cm")
    for n in (1, 2, 3):
        thr = 1.25 ** n
        print(f"    delta < {thr:5.3f}     : {(ratio < thr).mean()*100:8.1f} %")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ground_truth_cm", type=float)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--median-of", type=int, default=1, metavar="K",
                    help="take the median of K consecutive captures per trial. "
                         "Sporadic gross failures are isolated events, so a "
                         "small K rejects them for K-times the capture cost.")
    ap.add_argument("--wls", action="store_true")
    ap.add_argument("--raw", action="store_true", help="disable post-filters")
    ap.add_argument("--calib", default="stereo_calibration.npz")
    args = ap.parse_args()

    gt = args.ground_truth_cm
    calib = np.load(args.calib)
    Q = calib["Q"]
    stereo = sp.make_matcher(filtered=not args.raw)

    left = open_cam(LEFT_DEV)
    right = open_cam(RIGHT_DEV)
    for _ in range(WARMUP_FRAMES):
        left.grab()
        right.grab()
        left.retrieve()
        right.retrieve()

    print(f"Config: numDisparities={sp.NUM_DISPARITIES}, blockSize={sp.BLOCK_SIZE}, "
          f"post-filters={'OFF' if args.raw else 'on'}, WLS={'on' if args.wls else 'off'}")
    print(f"Ground truth: {gt:.1f} cm | trials: {args.trials}\n")

    preds, coverages, counts, latencies = [], [], [], []
    no_reading = 0

    for i in range(args.trials):
        t0 = time.time()
        sub, subcov, subn = [], [], []
        for _ in range(args.median_of):
            d, c, n_ = one_trial(left, right, calib, Q, stereo, args.wls)
            subcov.append(c)
            subn.append(n_)
            if d is not None:
                sub.append(d)
        depth_cm = float(np.median(sub)) if sub else None
        cov, n = float(np.mean(subcov)), int(np.mean(subn))
        latencies.append((time.time() - t0) * 1000.0)
        coverages.append(cov)
        counts.append(n)
        if depth_cm is None:
            no_reading += 1
            print(f"  trial {i+1:3d}: NO READING           cov={cov:4.1f}%  n={n}")
        else:
            preds.append(depth_cm)
            print(f"  trial {i+1:3d}: {depth_cm:8.1f} cm  "
                  f"({depth_cm-gt:+7.1f})  cov={cov:4.1f}%  n={n}")

    left.release()
    right.release()

    gross = [p for p in preds
             if p > gt * GROSS_FAILURE_FACTOR or p < gt / GROSS_FAILURE_FACTOR]
    inliers = [p for p in preds if p not in gross]

    print("\n" + "=" * 62)
    print("RELIABILITY")
    print(f"  trials                 : {args.trials}")
    print(f"  no reading at all      : {no_reading} "
          f"({no_reading/args.trials*100:.1f}%)")
    print(f"  gross failures (>{GROSS_FAILURE_FACTOR:g}x off): {len(gross)} "
          f"({len(gross)/args.trials*100:.1f}%)")
    print(f"  usable trials          : {len(inliers)} "
          f"({len(inliers)/args.trials*100:.1f}%)")
    print(f"  valid disparity cover  : mean {np.mean(coverages):.2f}%  "
          f"min {np.min(coverages):.2f}%  max {np.max(coverages):.2f}%")
    print(f"  ROI samples            : mean {np.mean(counts):.0f}  "
          f"min {np.min(counts)}  max {np.max(counts)}")
    print(f"  latency per trial      : mean {np.mean(latencies):.1f} ms  "
          f"({1000/np.mean(latencies):.1f} fps)")

    print("\nACCURACY / PRECISION")
    summarize(preds, gt, "all readings")
    if gross:
        print()
        summarize(inliers, gt, "excluding gross failures")

    print("\nNote: delta<1.25 is the standard depth-estimation accuracy "
          "threshold; higher is better. A large POSITIVE mean signed error "
          "means the rig reads too far, the signature of the matcher "
          "settling for a too-small disparity.")


if __name__ == "__main__":
    main()
