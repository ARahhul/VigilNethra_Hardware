#!/usr/bin/env python3
"""Sweep StereoBM parameters against the already-captured rectified pair
to find a working configuration, without re-capturing repeatedly.

Needs no camera -- re-reads the last pair disparity_test.py saved.

Two changes from the original sweep:
  1. It sweeps the CURRENT parameter space. The original predated the
     speckle / disp12MaxDiff post-filters, so it could never surface the
     configuration the pipeline actually runs -- it was tuning a matcher
     that no longer existed. Baselines and filter settings now come from
     stereo_params.py.
  2. Coverage alone is a misleading score. Disabling every filter maximises
     "valid" coverage by accepting garbage matches, so a coverage-only sweep
     rewards exactly the wrong configuration. Each row also reports depth
     spread in a centred ROI: with a real object roughly filling the centre,
     LOW std at reasonable coverage is the signal worth chasing.

    python3 stereobm_sweep.py [known_cm]
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, "pipeline"))
import stereo_params as sp  # noqa: E402

known_cm = None
for arg in sys.argv[1:]:
    if not arg.startswith("--"):
        known_cm = float(arg)
        break

Q = np.load("stereo_calibration.npz")["Q"]
gray_l = cv2.cvtColor(cv2.imread("disparity_input_L.png"), cv2.COLOR_BGR2GRAY)
gray_r = cv2.cvtColor(cv2.imread("disparity_input_R.png"), cv2.COLOR_BGR2GRAY)

ROI = sp.centered_roi(0.15)

configs = [
    ("unfiltered (old default)", dict(filtered=False, block=15)),
    ("unfiltered blk9",          dict(filtered=False, block=9)),
    ("pipeline default",         dict(block=9)),
    ("pipeline blk15",           dict(block=15)),
    ("relaxed uniqueness",       dict(block=9, uniquenessRatio=5)),
    ("strict uniqueness",        dict(block=9, uniquenessRatio=15)),
    ("no speckle filter",        dict(block=9, speckleWindowSize=0)),
    ("no LR consistency",        dict(block=9, disp12MaxDiff=-1)),
    ("texture 0 (accept flat)",  dict(block=9, textureThreshold=0)),
    ("pipeline + WLS",           dict(block=9, wls=True)),
]

hdr = f"{'config':26s} {'cover%':>7} {'ROI n':>6} {'median':>9} {'std':>8}"
if known_cm:
    hdr += f" {'err':>9}"
print(hdr)
print("-" * len(hdr))

for name, cfg in configs:
    cfg = dict(cfg)
    block = cfg.pop("block", sp.BLOCK_SIZE)
    filtered = cfg.pop("filtered", True)
    use_wls = cfg.pop("wls", False)

    stereo = sp.make_matcher(block, filtered=filtered, width=gray_l.shape[1], **cfg)
    disp = sp.compute_disparity(gray_l, gray_r, stereo=stereo, use_wls=use_wls)
    depth = sp.depth_from_disparity(disp, Q)
    roi = sp.sample_roi_depth(depth, disp, *ROI)

    cover = (disp > 0).mean() * 100
    if len(roi) == 0:
        print(f"{name:26s} {cover:6.1f}% {0:6d} {'--':>9} {'--':>8}")
        continue
    med, std = np.median(roi) * 100, roi.std() * 100
    line = f"{name:26s} {cover:6.1f}% {len(roi):6d} {med:8.1f}cm {std:7.1f}cm"
    if known_cm:
        line += f" {med - known_cm:+8.1f}cm"
    print(line)

print("\nRead this by std, not coverage: unfiltered rows will show high "
      "coverage AND high std, which means they are accepting mismatches. "
      "Pass the true distance as an argument to get a real error column -- "
      "without ground truth this only shows consistency, not correctness.")
