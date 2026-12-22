#!/usr/bin/env python3
"""Reanalyze the already-captured disparity_input_L/R.png with a few
candidate ROIs, to find one that's clean (pure object surface, no
edges/background/foreign objects) rather than assuming dead-center is safe.

Needs no camera -- it re-reads the last pair disparity_test.py saved.

Matcher settings and the depth conversion come from stereo_params.py, the
same module the pipeline uses. This file previously hardcoded its own
StereoBM configuration, which drifted out of sync with disparity_test.py --
so the ROI you picked here was tuned against a matcher the pipeline no
longer ran. Import, don't duplicate.

    python3 reanalyze_depth.py [known_cm]          # tuned post-filters
    python3 reanalyze_depth.py [known_cm] --raw     # unfiltered, for comparison
    python3 reanalyze_depth.py [known_cm] --wls     # WLS edge-aware filter
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, "pipeline"))
import stereo_params as sp  # noqa: E402

known_distance_cm = None
for arg in sys.argv[1:]:
    if not arg.startswith("--"):
        known_distance_cm = float(arg)
        break

filtered = "--raw" not in sys.argv
use_wls = "--wls" in sys.argv

Q = np.load("stereo_calibration.npz")["Q"]
gray_l = cv2.cvtColor(cv2.imread("disparity_input_L.png"), cv2.COLOR_BGR2GRAY)
gray_r = cv2.cvtColor(cv2.imread("disparity_input_R.png"), cv2.COLOR_BGR2GRAY)

stereo = sp.make_matcher(filtered=filtered, width=gray_l.shape[1])
disp = sp.compute_disparity(gray_l, gray_r, stereo=stereo, use_wls=use_wls)
depth_m = sp.depth_from_disparity(disp, Q)

print(f"matcher: blockSize={sp.BLOCK_SIZE}, post-filters="
      f"{'on' if filtered else 'OFF (--raw)'}{', WLS' if use_wls else ''}")
print(f"overall valid disparity coverage: {(disp > 0).mean()*100:.1f}%\n")

# candidate ROIs: (name, y0_frac, y1_frac, x0_frac, x1_frac)
candidates = [
    ("full-center-15pct", 0.425, 0.575, 0.425, 0.575),
    ("upper-band",        0.10,  0.40,  0.25,  0.75),
    ("upper-left-quad",   0.10,  0.40,  0.10,  0.45),
    ("upper-right-quad",  0.10,  0.40,  0.55,  0.90),
    ("mid-band",          0.30,  0.55,  0.20,  0.80),
]

for name, y0f, y1f, x0f, x1f in candidates:
    roi_depth = sp.sample_roi_depth(depth_m, disp, y0f, y1f, x0f, x1f)
    if len(roi_depth) == 0:
        print(f"{name:20s} n=0 (no valid samples)")
        continue
    med = np.median(roi_depth) * 100
    std = roi_depth.std() * 100
    line = (f"{name:20s} n={len(roi_depth):4d}  median={med:6.1f}cm  "
            f"std={std:6.1f}cm  min={roi_depth.min()*100:.1f}  "
            f"max={roi_depth.max()*100:.1f}")
    if known_distance_cm:
        err = med - known_distance_cm
        line += f"  err={err:+.1f}cm ({abs(err)/known_distance_cm*100:.1f}%)"
    print(line)

print("\nA trustworthy ROI has many samples AND a low std -- a tight median "
      "over a handful of pixels is not evidence, and a large std means the "
      "ROI straddles an edge or background rather than one flat surface.")
