#!/usr/bin/env python3
"""Measure depth accuracy against known distances, compare matchers, and fit
a correction that record_session.py applies automatically.

WHY THIS EXISTS
    A good calibration removes most systematic error, but not all: a square
    size measured 0.5% off, a slightly mis-estimated baseline, or matcher
    sub-pixel bias all leave a small consistent error. The only way to know
    the rig's real accuracy is to measure it against a ruler -- and once it
    is measured, the systematic part can be removed.

MODEL
    Depth comes from disparity d via Z = f*B/d. Calibration errors show up as
    a scale error on f*B and a constant offset on d, i.e.
        1/Z_true = a * (1/Z_measured) + b
    This two-parameter model is physically motivated (unlike a percentage
    fudge) and is fitted by least squares over several distances.

    Fits are stored with the calibration's fingerprint; load_correction()
    refuses them for any other calibration, so a re-mounted or re-calibrated
    rig never silently inherits a stale correction.

HONEST ACCURACY
    With 3+ distances, `fit` also reports LEAVE-ONE-OUT error: each distance
    is predicted by a fit that never saw it. That is the number to quote as
    the rig's accuracy, not the in-sample residual.

PROCEDURE (rig mounted, calibrated, cameras locked with lock_cameras.py)
    1. Put a FLAT, TEXTURED target (newspaper/patterned cloth on a board)
       square-on to the rig, centred in frame. Measure lens-plane to target
       with a tape, to the millimetre.
    2. python3 depth_correction.py measure --true 2.000
       ...repeat at e.g. 1.5, 2, 3, 4, 5 m (spread across your working range;
       more distances = better fit and more honest accuracy figure).
    3. python3 depth_correction.py fit
    4. record_session.py applies the fit automatically from then on.

    python3 depth_correction.py show       # list points for this calibration
    python3 depth_correction.py clear      # forget points for this calibration
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

import stereo_params as sp

from rig_devices import LEFT_DEV, RIGHT_DEV  # port mapping lives in rig_devices.py
POINTS_FILE = "depth_correction_points.csv"
MATCHERS = ["bm", "sgbm", "bm+wls", "sgbm+wls"]
SAMPLE_FRAC = 0.15
FIELDS = ["calib_fingerprint", "matcher", "true_m", "measured_m", "spread_m",
          "frames_used", "frames_total", "time"]


def open_cam(dev, width, height):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open {dev}")
    return cap


def capture_pairs(calib, n, width, height):
    left, right = open_cam(LEFT_DEV, width, height), open_cam(RIGHT_DEV, width, height)
    try:
        for _ in range(10):
            left.grab(); right.grab(); left.retrieve(); right.retrieve()
        pairs = []
        while len(pairs) < n:
            gl, gr = left.grab(), right.grab()
            ok_l, fl = left.retrieve()
            ok_r, fr = right.retrieve()
            if not (gl and gr and ok_l and ok_r):
                continue
            rl = cv2.remap(fl, calib["Left_Map1"], calib["Left_Map2"], cv2.INTER_LINEAR)
            rr = cv2.remap(fr, calib["Right_Map1"], calib["Right_Map2"], cv2.INTER_LINEAR)
            pairs.append((cv2.cvtColor(rl, cv2.COLOR_BGR2GRAY),
                          cv2.cvtColor(rr, cv2.COLOR_BGR2GRAY)))
        return pairs
    finally:
        left.release(); right.release()


def measure_matcher(pairs, name, width, Q):
    algo, wls = name.split("+")[0], name.endswith("+wls")
    stereo = sp.make_matcher(algo=algo, width=width)
    meds, t0 = [], time.perf_counter()
    for gl, gr in pairs:
        disp = sp.compute_disparity(gl, gr, stereo=stereo, use_wls=wls)
        z = sp.depth_from_disparity(disp, Q)
        # same ROI and depth cap as record_session.py, so the fit matches use
        roi = sp.sample_roi_depth(z, disp, *sp.centered_roi(SAMPLE_FRAC))
        if len(roi):
            meds.append(float(np.median(roi)))
    ms = (time.perf_counter() - t0) / len(pairs) * 1000
    depth, spread, used = sp.robust_combine(meds)
    return depth, spread, used, ms


def read_points(fp):
    if not os.path.exists(POINTS_FILE):
        return []
    with open(POINTS_FILE, newline="") as f:
        return [r for r in csv.DictReader(f) if r["calib_fingerprint"] == fp]


def cmd_measure(args, calib, fp, width, height):
    try:
        import lock_cameras
        lock_cameras.apply_settings()
    except Exception as e:
        print(f"NOTE: could not apply locked camera settings ({e})")
    print(f"Capturing {args.frames} pairs at {width}x{height} (keep the rig and "
          f"target still)...")
    pairs = capture_pairs(calib, args.frames, width, height)

    g = sp.check_pair_geometry(*pairs[0])
    if g["conclusive"]:
        print(f"Geometry: disparity {g['dx_median']:+.1f}px, vertical "
              f"{g['dy_median']:+.2f}px over {g['n']} matches")
        if (g["swapped"] or g["misaligned"]) and not args.force:
            sys.exit("Pair does not match the calibration (swapped or moved) -- "
                     "a correction fitted now would be meaningless. Fix it, or "
                     "use --force.")

    new = not os.path.exists(POINTS_FILE)
    print(f"\nTrue distance {args.true:.3f} m:")
    print(f"  {'matcher':9s} {'measured':>9s} {'error':>8s} {'spread':>8s} "
          f"{'frames':>7s} {'ms/frame':>9s}")
    with open(POINTS_FILE, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for name in args.matchers:
            depth, spread, used, ms = measure_matcher(pairs, name, width, calib["Q"])
            if depth is None:
                print(f"  {name:9s} {'no data':>9s}   (no valid matches in the centre "
                      f"box -- more texture/light, or target closer than the "
                      f"near limit)")
                continue
            err = (depth - args.true) / args.true * 100
            print(f"  {name:9s} {depth:8.3f}m {err:+7.2f}% {spread*100:6.1f}cm "
                  f"{used:3d}/{len(pairs):<3d} {ms:8.0f}")
            w.writerow(dict(calib_fingerprint=fp, matcher=name, true_m=args.true,
                            measured_m=f"{depth:.4f}", spread_m=f"{spread:.4f}",
                            frames_used=used, frames_total=len(pairs),
                            time=time.strftime("%Y-%m-%dT%H:%M:%S")))
    print(f"\nSaved to {POINTS_FILE}. Measure more distances, then run: "
          f"python3 depth_correction.py fit")


def fit_model(zt, zm):
    """Least-squares a, b for 1/zt = a/zm + b."""
    A = np.column_stack([1.0 / zm, np.ones_like(zm)])
    (a, b), *_ = np.linalg.lstsq(A, 1.0 / zt, rcond=None)
    return float(a), float(b)


def predict(a, b, zm):
    inv = a / zm + b
    return np.where(inv > 0, 1.0 / np.maximum(inv, 1e-9), np.nan)


def cmd_fit(args, fp):
    pts = read_points(fp)
    if not pts:
        sys.exit("No measurements for the current calibration. Run `measure` first.")
    fits, report = {}, {}
    print(f"Calibration {fp}\n")
    for name in sorted({p["matcher"] for p in pts}):
        rows = [p for p in pts if p["matcher"] == name]
        zt = np.array([float(p["true_m"]) for p in rows])
        zm = np.array([float(p["measured_m"]) for p in rows])
        n_dist = len(set(np.round(zt, 3)))
        raw_err = (zm - zt) / zt * 100
        print(f"== {name}: {len(rows)} measurements at {n_dist} distance(s)")
        if n_dist < 2:
            print("   need at least 2 different distances to fit -- skipped\n")
            continue
        a, b = fit_model(zt, zm)
        corr_err = (predict(a, b, zm) - zt) / zt * 100
        loo = []
        if n_dist >= 3:
            for d in sorted(set(np.round(zt, 3))):
                tr = np.round(zt, 3) != d
                if len(set(np.round(zt[tr], 3))) < 2:
                    continue
                a_, b_ = fit_model(zt[tr], zm[tr])
                loo.extend(((predict(a_, b_, zm[~tr]) - zt[~tr]) / zt[~tr] * 100).tolist())
        print(f"   {'true':>7s} {'raw':>8s} {'raw err':>8s} {'corrected':>10s} {'err':>7s}")
        for t, m, e0, e1 in sorted(zip(zt, zm, raw_err, corr_err)):
            print(f"   {t:6.3f}m {m:7.3f}m {e0:+7.2f}% {predict(a, b, np.array([m]))[0]:9.3f}m {e1:+6.2f}%")
        rms_raw = float(np.sqrt(np.mean(raw_err ** 2)))
        rms_fit = float(np.sqrt(np.nanmean(corr_err ** 2)))
        rms_loo = float(np.sqrt(np.nanmean(np.square(loo)))) if loo else None
        print(f"   RMS error: raw {rms_raw:.2f}%  ->  corrected {rms_fit:.2f}% (in-sample)"
              + (f", {rms_loo:.2f}% leave-one-out" if rms_loo is not None else
                 "  [measure 3+ distances for an honest leave-one-out figure]"))
        print(f"   model: 1/Z = {a:.5f}/Z_meas + {b:+.5f}\n")
        fits[name] = dict(a=a, b=b, n=len(rows), distances=n_dist,
                          rms_raw_pct=rms_raw, rms_fit_pct=rms_fit,
                          rms_loo_pct=rms_loo,
                          range_m=[float(zt.min()), float(zt.max())])
    if not fits:
        sys.exit("Nothing fitted.")
    score = {k: (v["rms_loo_pct"] if v["rms_loo_pct"] is not None else v["rms_fit_pct"])
             for k, v in fits.items()}
    best = min(score, key=score.get)
    with open(sp.CORRECTION_FILE, "w") as f:
        json.dump({"calib_fingerprint": fp, "fitted": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "model": "1/Z_true = a/Z_measured + b", "fits": fits,
                   "recommended_matcher": best}, f, indent=2)
    lo, hi = fits[best]["range_m"]
    print(f"Saved {sp.CORRECTION_FILE}. Most accurate: {best} "
          f"({score[best]:.2f}% RMS). Record with:")
    print(f"   python3 record_session.py --matcher {best.split('+')[0]}"
          f"{' --wls' if best.endswith('+wls') else ''} --avg 5")
    print(f"Only trust the correction inside the measured range ({lo:.1f}-{hi:.1f}m).")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure", help="measure at one known distance")
    m.add_argument("--true", type=float, required=True, help="tape-measured distance, metres")
    m.add_argument("--frames", type=int, default=30)
    m.add_argument("--matchers", nargs="+", default=MATCHERS, choices=MATCHERS)
    m.add_argument("--force", action="store_true")
    sub.add_parser("fit", help="fit the correction from all measurements")
    sub.add_parser("show", help="list measurements for this calibration")
    sub.add_parser("clear", help="delete measurements for this calibration")
    ap.add_argument("--calib", default="stereo_calibration.npz")
    args = ap.parse_args()

    calib = np.load(args.calib)
    fp = sp.calib_fingerprint(args.calib)
    h, w = calib["Left_Map1"].shape[:2]

    if args.cmd == "measure":
        cmd_measure(args, calib, fp, w, h)
    elif args.cmd == "fit":
        cmd_fit(args, fp)
    elif args.cmd == "show":
        for p in read_points(fp):
            print(f"{p['time']}  {p['matcher']:9s} true {float(p['true_m']):.3f}m  "
                  f"measured {float(p['measured_m']):.3f}m")
    elif args.cmd == "clear":
        if os.path.exists(POINTS_FILE):
            with open(POINTS_FILE, newline="") as f:
                keep = [r for r in csv.DictReader(f) if r["calib_fingerprint"] != fp]
            with open(POINTS_FILE, "w", newline="") as f:
                w_ = csv.DictWriter(f, fieldnames=FIELDS)
                w_.writeheader()
                w_.writerows(keep)
        print("Cleared measurements for the current calibration.")


if __name__ == "__main__":
    main()
