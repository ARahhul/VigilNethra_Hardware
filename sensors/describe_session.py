#!/usr/bin/env python3
"""Turn a raw depth+IMU log into an LLM-readable account of what happened.

WHY THIS EXISTS
    record_session.py writes raw measurements, which is correct -- it must
    not throw away data. But raw rows are actively misleading to a reader
    (human or LLM) that does not know this rig's failure modes:

      * ~10% of depth readings are gross failures reading roughly 2x too
        far (measured over 20 trials by diagnostics/depth_metrics.py).
      * depth_valid_pct does NOT flag them. A failed row and a good row
        both sit around 0.5-1.0% coverage, so the column that looks like a
        confidence signal is not one.

    Handed the raw CSV, a reader will narrate those spikes as real events
    ("the object jumped to 6.9m") that never happened. This module exists
    to mark them before anyone reasons over the data, and to state the
    rig's known limits in the output itself rather than assuming they are
    remembered.

HOW SUSPECT ROWS ARE FOUND
    Temporal consistency, not coverage. Good readings cluster tightly
    (std 6.6cm, CoV 2.7% at 2.6m) while failures land 2x+ away, so a row
    that deviates sharply from the local rolling median is the failure
    signature. This is a heuristic and is reported as "suspect", never
    silently deleted -- a genuinely fast-approaching object would also
    deviate, which is why motion state from the IMU is printed alongside.

WHAT IT DOES NOT DO
    It does not correct the known ~7.5% low bias (see
    stereo_params.depth_from_disparity) and does not claim more precision
    than the rig has. Distances are reported to 0.1m, not 0.001m.

Usage:
    python3 describe_session.py depth_imu_log.csv
    python3 describe_session.py depth_imu_log.csv --window 9
"""
import argparse
import csv
import statistics
import sys

# Rig characteristics, measured -- see diagnostics/depth_metrics.py.
KNOWN_LOW_BIAS_PCT = 7.5      # readings run this much LOW vs ground truth
TYPICAL_PRECISION_PCT = 2.7   # run-to-run spread of good readings
GROSS_FAILURE_RATE_PCT = 10   # share of readings that are ~2x off

# A row is suspect if it deviates from the local rolling median by more
# than this. Set well above the 2.7% precision so normal noise is not
# flagged, but far below the ~100% deviation a gross failure shows.
SUSPECT_DEVIATION = 0.35

# Secondary signal: ROI sample count. Unlike depth_valid_pct (which does NOT
# separate good rows from failures -- both sit near 0.5-1.0% coverage), the
# number of pixels the median was computed over does separate them. Measured
# on one 75-row session: good rows averaged 138 samples, gross failures 32,
# and a threshold of 60 caught 10/10 failures while dropping 4/51 good rows.
#
# Fitted on a SINGLE session in one scene, so it is used only to corroborate
# the temporal-consistency test above, never on its own -- a genuinely
# low-texture but correct reading would also have few samples.
LOW_SAMPLE_THRESHOLD = 60

STILL_GYRO_DPS = 5.0     # below this on all axes = not rotating
STILL_ACCEL_DELTA = 0.08  # deviation from 1g rest magnitude


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fnum(row, key):
    v = row.get(key, "")
    if v is None or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def rolling_median(vals, i, window):
    """Median of nearby non-None values, excluding index i itself.

    Excluding i matters: including it lets a gross failure pull the very
    median it is being compared against, masking itself in short windows.
    """
    half = window // 2
    lo, hi = max(0, i - half), min(len(vals), i + half + 1)
    near = [v for j, v in enumerate(vals[lo:hi], start=lo) if v is not None and j != i]
    return statistics.median(near) if near else None


def motion_state(row):
    gx, gy, gz = (fnum(row, k) for k in ("gx_dps", "gy_dps", "gz_dps"))
    ax, ay, az = (fnum(row, k) for k in ("ax_g", "ay_g", "az_g"))
    if None in (gx, gy, gz, ax, ay, az):
        return "unknown"
    rotating = max(abs(gx), abs(gy), abs(gz)) > STILL_GYRO_DPS
    mag = (ax * ax + ay * ay + az * az) ** 0.5
    accelerating = abs(mag - 1.0) > STILL_ACCEL_DELTA
    if rotating and accelerating:
        return "moving+rotating"
    if rotating:
        return "rotating"
    if accelerating:
        return "moving"
    return "stationary"


def describe(rows, window):
    depths = [fnum(r, "depth_m") for r in rows]
    n = len(rows)

    samples = [fnum(r, "roi_samples") for r in rows]  # absent in older logs

    suspect = [False] * n
    low_sample = [False] * n
    for i, d in enumerate(depths):
        if d is None:
            continue
        med = rolling_median(depths, i, window)
        if med and med > 0 and abs(d - med) / med > SUSPECT_DEVIATION:
            suspect[i] = True
        if samples[i] is not None and samples[i] < LOW_SAMPLE_THRESHOLD:
            low_sample[i] = True

    good = [d for d, s in zip(depths, suspect) if d is not None and not s]
    missing = sum(1 for d in depths if d is None)
    n_suspect = sum(suspect)

    elapsed = [fnum(r, "elapsed_s") for r in rows]
    duration = (elapsed[-1] - elapsed[0]) if n > 1 and None not in (elapsed[0], elapsed[-1]) else 0.0
    states = [motion_state(r) for r in rows]

    out = []
    A = out.append
    A("=" * 66)
    A("SESSION SUMMARY  (auto-generated -- read the caveats at the end)")
    A("=" * 66)
    A(f"Rows              : {n} over {duration:.1f}s "
      f"({n/duration:.1f} Hz)" if duration > 0 else f"Rows: {n}")
    A(f"Depth readings    : {len(good)} usable, {n_suspect} suspect, {missing} missing")

    A("")
    A("WHAT THE RIG SAW")
    if not good:
        A("  No trustworthy depth readings in this session. Every row was")
        A("  either missing or flagged suspect -- do not infer distances.")
    else:
        lo, hi = min(good), max(good)
        med = statistics.median(good)
        A(f"  Distance to whatever was centred in frame stayed around "
          f"{med:.2f}m")
        A(f"  Range across usable readings: {lo:.2f}m to {hi:.2f}m")
        if len(good) > 1:
            spread = statistics.stdev(good)
            A(f"  Spread (std dev): {spread:.3f}m")
            drift = good[-1] - good[0]
            if abs(drift) < max(0.15, 3 * spread):
                A("  No clear approach or recession -- consistent with a "
                  "static scene.")
            else:
                A(f"  Net change {drift:+.1f}m over the session "
                  f"({'receding' if drift > 0 else 'approaching'}).")

    A("")
    A("RIG MOTION (from IMU)")
    uniq = {}
    for s in states:
        uniq[s] = uniq.get(s, 0) + 1
    for s, c in sorted(uniq.items(), key=lambda kv: -kv[1]):
        A(f"  {s:16s} {c:5d} rows ({c/n*100:.0f}%)")
    if uniq.get("stationary", 0) == n:
        A("  The rig did not move during this session, so depth changes")
        A("  cannot be explained by the camera moving.")

    if n_suspect:
        A("")
        A("SUSPECT READINGS (do NOT narrate these as real events)")
        shown = 0
        for i, s in enumerate(suspect):
            if not s:
                continue
            if shown >= 8:
                A(f"  ... and {n_suspect - shown} more")
                break
            med = rolling_median(depths, i, window)
            extra = ""
            if samples[i] is not None:
                extra = (f", only {int(samples[i])} ROI samples"
                         if low_sample[i] else f", {int(samples[i])} samples")
            A(f"  t={elapsed[i]:6.1f}s  read {depths[i]:.1f}m  "
              f"while neighbours were ~{med:.1f}m  [motion: {states[i]}{extra}]")
            shown += 1
        A("  These match this rig's known ~2x-too-far failure mode. Treat")
        A("  them as measurement errors, not as the object jumping.")

    # Newer logs (2026-12-10+) say whether a known-distance correction was
    # applied and how many frames each row combined; older logs lack these
    # columns and keep the original measured caveats.
    corrected = any(r.get("corrected") == "1" for r in rows)
    frames = [fnum(r, "frames_used") for r in rows if fnum(r, "frames_used")]
    spreads = [fnum(r, "depth_spread_m") for r in rows
               if fnum(r, "depth_spread_m") is not None and fnum(r, "frames_used")
               and fnum(r, "frames_used") >= 3]
    matcher = next((r.get("matcher") for r in rows if r.get("matcher")), None)

    A("")
    A("HOW TO READ THIS -- rig limitations, measured not assumed")
    if corrected:
        A("  * Distances are corrected against known-distance measurements for")
        A("    THIS calibration (depth_correction.json lists the residual error")
        A("    per test distance). depth_raw_m holds the uncorrected values.")
    else:
        A(f"  * No known-distance correction applied. Before the 2026-12-10 "
          f"rework readings ran about {KNOWN_LOW_BIAS_PCT:.0f}% LOW; run "
          f"depth_correction.py to measure and remove the bias.")
    if frames:
        A(f"  * Each row combines ~{statistics.median(frames):.0f} stereo frames"
          f"{' (' + matcher + ')' if matcher else ''}; single-frame outliers are")
        A("    rejected before averaging.")
    if spreads:
        A(f"  * Typical frame-to-frame spread within a row: "
          f"{statistics.median(spreads)*100:.1f}cm. Changes smaller than about")
        A("    twice that are noise.")
    else:
        A(f"  * Good readings repeat to about {TYPICAL_PRECISION_PCT:.0f}%. Do not "
          f"read meaning into changes smaller than that.")
    A(f"  * About {GROSS_FAILURE_RATE_PCT}% of raw single-frame readings fail "
      f"outright and read ~2x too far; multi-frame rows reject most of them,")
    A("    and the suspect list above catches what remains.")
    A("  * Depth is sampled from a small box at the CENTRE of frame only.")
    A("    It describes whatever was centred, which may not be the subject.")
    A("  * The scene video is a separate file and is not analysed here.")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--window", type=int, default=7,
                    help="rolling-median window for outlier detection")
    args = ap.parse_args()

    rows = load(args.log)
    if not rows:
        print(f"{args.log}: no rows", file=sys.stderr)
        sys.exit(1)
    print(describe(rows, args.window))


if __name__ == "__main__":
    main()
