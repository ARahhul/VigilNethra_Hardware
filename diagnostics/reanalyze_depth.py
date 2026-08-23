#!/usr/bin/env python3
"""Reanalyze the already-captured disparity_input_L/R.png with a few
candidate ROIs, to find one that's clean (pure object surface, no
edges/background/foreign objects) rather than assuming dead-center is safe."""
import sys
import cv2
import numpy as np

known_distance_cm = float(sys.argv[1]) if len(sys.argv) > 1 else None

calib = np.load("stereo_calibration.npz")
Q = calib["Q"]

gray_l = cv2.cvtColor(cv2.imread("disparity_input_L.png"), cv2.COLOR_BGR2GRAY)
gray_r = cv2.cvtColor(cv2.imread("disparity_input_R.png"), cv2.COLOR_BGR2GRAY)

stereo = cv2.StereoBM_create(numDisparities=96, blockSize=9)
stereo.setTextureThreshold(0)
stereo.setUniquenessRatio(5)
stereo.setPreFilterCap(63)
disp = stereo.compute(gray_l, gray_r).astype(np.float32) / 16.0
valid_mask = disp > 0

points_3d = cv2.reprojectImageTo3D(disp, Q)
depth_m = np.abs(points_3d[:, :, 2])

h, w = disp.shape
# candidate ROIs: (name, y0_frac, y1_frac, x0_frac, x1_frac)
candidates = [
    ("full-center-15pct", 0.425, 0.575, 0.425, 0.575),
    ("upper-band",        0.10,  0.40,  0.25,  0.75),
    ("upper-left-quad",   0.10,  0.40,  0.10,  0.45),
    ("upper-right-quad",  0.10,  0.40,  0.55,  0.90),
    ("mid-band",          0.30,  0.55,  0.20,  0.80),
]

for name, y0f, y1f, x0f, x1f in candidates:
    y0, y1 = int(h * y0f), int(h * y1f)
    x0, x1 = int(w * x0f), int(w * x1f)
    roi_mask = valid_mask[y0:y1, x0:x1]
    roi_depth = depth_m[y0:y1, x0:x1][roi_mask]
    roi_depth = roi_depth[(roi_depth > 0) & (roi_depth < 10)]
    if len(roi_depth) == 0:
        print(f"{name:20s} n=0 (no valid samples)")
        continue
    med = np.median(roi_depth) * 100
    std = roi_depth.std() * 100
    line = f"{name:20s} n={len(roi_depth):4d}  median={med:6.1f}cm  std={std:6.1f}cm  min={roi_depth.min()*100:.1f}  max={roi_depth.max()*100:.1f}"
    if known_distance_cm:
        err = med - known_distance_cm
        line += f"  err={err:+.1f}cm ({abs(err)/known_distance_cm*100:.1f}%)"
    print(line)
