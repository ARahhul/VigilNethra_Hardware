#!/usr/bin/env python3
"""Check the measured distances against a tape, and correct what is left.

HOW TO
  1. On the laptop open http://<pi address>:8080/dots, press "Full screen" and
     turn the brightness up. The pattern gives the webcams something to match.
     (Not the checkerboard: it repeats, and that confuses the matching.)
  2. Put the screen square-on to the rig, in the middle of the view. Measure
     with a tape from the front of the two webcams to the screen.
  3. python3 depth_correction.py measure --true 1.000
     Do this at 0.5, 0.75, 1, 1.5 and 2 m, or at the distances that matter.
  4. python3 depth_correction.py fit

    python3 depth_correction.py show     # the measurements so far
    python3 depth_correction.py clear    # forget them

The distances come from depth_engine.py, the same code that recordings use, so
the error seen here is the error a recording has.

THE CORRECTION
    What calibration leaves behind is mostly a wrong scale (the squares were
    measured slightly wrong) and a small shift in the matching. Together:
        1 / true = a * (1 / measured) + b
    `fit` tries scale only (b = 0) and scale plus shift. Each distance is then
    predicted by a fit that never saw it. A correction is saved only if that
    test shows a clear gain. Otherwise the distances stay as they are, which
    is the better choice when the error left is mostly the tape's.

    It belongs to one calibration. After a new one it is ignored, and the
    measurements have to be repeated.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

import stereo_params as sp
from depth_engine import METHOD, DepthEngine, calib_path_default

HERE = os.path.dirname(os.path.abspath(__file__))
POINTS_FILE = os.path.join(HERE, "depth_correction_points.csv")
FIELDS = ["calib_fingerprint", "matcher", "true_m", "measured_m", "spread_m",
          "frames_used", "frames_total", "time"]
MIN_DISTANCES = 3
MUST_GAIN = 0.8               # save only if the error drops below 80% of what it was
MODELS = {"scale and shift": True, "scale only": False}


def read_points(fp=None):
    """Measurements for one calibration, or all of them."""
    if not os.path.exists(POINTS_FILE):
        return []
    with open(POINTS_FILE, newline="") as f:
        return [r for r in csv.DictReader(f) if fp is None or
                (r["calib_fingerprint"] == fp and r["matcher"] == METHOD)]


def write_points(rows):
    tmp = POINTS_FILE + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, POINTS_FILE)


# ------------------------------------------------------------------ measure
def cmd_measure(args, fp):
    from camera_io import CameraError, StereoCameras
    engine = DepthEngine(args.calib, correction=False)
    readings, reasons = [], {}
    try:
        with StereoCameras(engine.size) as cams:
            cams.settle()
            a = engine.check_alignment(*cams.pair())
            if a["status"] in ("moved", "swapped") and not args.force:
                sys.exit("The webcams do not sit the way they were calibrated "
                         f"({a['status']}). Fix that and calibrate again, or use --force.")
            print(f"Measuring {args.frames} times. Keep the rig and the screen still.")
            for _ in range(args.frames):
                z, why, _ = engine.measure(*cams.pair())
                if z is None:
                    reasons[why] = reasons.get(why, 0) + 1
                else:
                    readings.append(z)
    except CameraError as e:
        sys.exit(f"ERROR: {e}")
    if len(readings) < args.frames / 2:
        sys.exit(f"Only {len(readings)} of {args.frames} worked "
                 f"({', '.join(f'{k}: {n}' for k, n in reasons.items())}). Nothing saved. "
                 f"The pattern must fill the middle of the view, not nearer than "
                 f"{engine.near_limit_m:.2f} m.")
    z, spread, used = sp.robust_combine(readings)
    err = (z / args.true - 1) * 100
    print(f"\n  tape {args.true:.3f} m   measured {z:.3f} m   error {err:+.1f}% "
          f"({(z - args.true) * 100:+.1f} cm)   spread {spread * 100:.1f} cm")
    if abs(err) > 15:
        print("  That is a lot. Is the tape value right, and in metres?")
    rows = read_points()
    rows.append(dict(calib_fingerprint=fp, matcher=METHOD, true_m=args.true,
                     measured_m=f"{z:.4f}", spread_m=f"{spread:.4f}", frames_used=used,
                     frames_total=args.frames, time=time.strftime("%Y-%m-%dT%H:%M:%S")))
    write_points(rows)
    n = len({round(float(p["true_m"]), 2) for p in read_points(fp)})
    print(f"\n{n} distance{'s' * (n != 1)} so far. "
          + ("Next: python3 depth_correction.py fit" if n >= 5 else
             f"Measure {'at least ' + str(MIN_DISTANCES - n) + ' more' if n < MIN_DISTANCES else 'a few more if you can'}"
             ", then run: python3 depth_correction.py fit"))


# ---------------------------------------------------------------------- fit
def fit_model(zt, zm, shift):
    """a, b of 1/true = a/measured + b, with every distance counting equally
    in per cent."""
    A = np.column_stack([zt / zm, zt]) if shift else (zt / zm)[:, None]
    x = np.linalg.lstsq(A, np.ones_like(zt), rcond=None)[0]
    return float(x[0]), float(x[1]) if shift else 0.0


def errors(a, b, zt, zm):
    """Per cent error of the corrected distances."""
    inv = a / zm + b
    return np.where(inv > 0, 1 / np.maximum(inv, 1e-9) / zt - 1, 1.0) * 100


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def unseen_error(zt, zm, shift):
    """Error at each distance when the fit never saw that distance."""
    groups, out = np.round(zt, 2), []
    for g in np.unique(groups):
        out_of = groups == g
        a, b = fit_model(zt[~out_of], zm[~out_of], shift)
        out.extend(errors(a, b, zt[out_of], zm[out_of]))
    return rms(out)


def cmd_fit(args, fp):
    pts = read_points(fp)
    zt = np.array([float(p["true_m"]) for p in pts])
    zm = np.array([float(p["measured_m"]) for p in pts])
    n = len(np.unique(np.round(zt, 2)))
    if n < MIN_DISTANCES:
        sys.exit(f"{n} distance{'s' * (n != 1)} measured with this calibration. "
                 f"At least {MIN_DISTANCES} are needed.")
    raw = (zm / zt - 1) * 100
    # A shift needs one more distance than the two numbers it fits, in every leave-out round.
    tried = {name: unseen_error(zt, zm, shift) for name, shift in MODELS.items()
             if n >= (4 if shift else 3)}
    name = min(tried, key=tried.get)
    a, b = fit_model(zt, zm, MODELS[name])
    better = tried[name] < MUST_GAIN * rms(raw)
    after = errors(a, b, zt, zm)
    print(f"{'tape':>8s} {'measured':>10s} {'error':>8s}" + (f" {'corrected':>11s}" if better else ""))
    for i in np.argsort(zt):
        print(f"{zt[i]:7.3f}m {zm[i]:9.3f}m {raw[i]:+7.1f}%"
              + (f" {after[i]:+10.1f}%" if better else ""))
    print(f"\nTypical error as measured: {rms(raw):.1f}%")
    print(f"With a correction ({name}), at distances it has not seen: {tried[name]:.1f}%")
    out = os.path.join(os.path.dirname(os.path.abspath(args.calib)), sp.CORRECTION_FILE)
    if not better:
        print("\nNo clear gain, so the distances stay as measured.")
        if os.path.exists(out):
            os.remove(out)
            print(f"The older {sp.CORRECTION_FILE} is removed.")
        return
    with open(out, "w") as f:
        json.dump({"calib_fingerprint": fp, "fitted": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "model": "1/Z_true = a/Z_measured + b",
                   "fits": {METHOD: dict(a=a, b=b, model=name, n=len(pts), distances=n,
                                         rms_raw_pct=rms(raw), rms_fit_pct=rms(after),
                                         rms_loo_pct=tried[name],
                                         range_m=[float(zt.min()), float(zt.max())])}}, f, indent=2)
    print(f"\nSaved to {sp.CORRECTION_FILE}. New exports use it by themselves.")
    print(f"It is only checked between {zt.min():.2f} and {zt.max():.2f} m.")


def cmd_show(args, fp):
    pts = read_points(fp)
    if not pts:
        print("No measurements with this calibration yet.")
    for p in sorted(pts, key=lambda p: float(p["true_m"])):
        zt, zm = float(p["true_m"]), float(p["measured_m"])
        print(f"tape {zt:.3f} m   measured {zm:.3f} m   {(zm / zt - 1) * 100:+.1f}%   {p['time']}")


def cmd_clear(args, fp):
    write_points([r for r in read_points()
                  if not (r["calib_fingerprint"] == fp and r["matcher"] == METHOD)])
    print("Measurements for this calibration are forgotten.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", default=calib_path_default())
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure", help="measure at one distance known from a tape")
    m.add_argument("--true", type=float, required=True, help="the tape's distance, in metres")
    m.add_argument("--frames", type=int, default=15)
    m.add_argument("--force", action="store_true", help="even if a webcam seems to have moved")
    m.set_defaults(run=cmd_measure)
    for name, run, text in (("fit", cmd_fit, "work out a correction, and save it if it helps"),
                            ("show", cmd_show, "list the measurements"),
                            ("clear", cmd_clear, "forget the measurements")):
        sub.add_parser(name, help=text).set_defaults(run=run)
    args = ap.parse_args()
    if args.cmd == "measure" and not 0.2 <= args.true <= 10:
        ap.error("--true is in metres, for example 1.000")
    args.run(args, sp.calib_fingerprint(args.calib))


if __name__ == "__main__":
    main()
