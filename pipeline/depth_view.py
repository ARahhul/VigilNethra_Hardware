#!/usr/bin/env python3
"""Live depth snapshot: the left camera's view with distances written on it.

    python3 depth_view.py          # writes ~/depth_view.png

Uses the same depth method and the same "no reading" rules as recordings
(depth_engine.py), so what it shows is what a recording would measure.
"--" means no trustworthy distance there: a plain surface, too few matches,
several distances mixed together, or nearer than the rig can measure.
The yellow box is the area that goes into the sensor log.
"""
import os
import sys

import cv2
import numpy as np

import depth_engine as de
import stereo_params as sp
from camera_io import CameraError, StereoCameras

SIZE = (640, 480)
FRAMES = 5
ZMIN, ZMAX = 0.3, 3.0


def label(img, x, y, txt, color=(255, 255, 255)):
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def main():
    out = os.path.expanduser("~/depth_view.png")
    try:
        engine = de.DepthEngine(de.calib_path_default(), SIZE)
        with StereoCameras(SIZE) as cams:
            cams.settle()
            pairs = [cams.pair() for _ in range(FRAMES)]
    except (CameraError, ValueError) as e:
        sys.exit(str(e))

    g = engine.check_alignment(*pairs[0])
    if g["status"] == "swapped":
        print("WARNING: left and right webcams are swapped. No distances shown.")
    elif g["status"] == "moved":
        print("WARNING: a webcam has moved since calibration, or something is right in "
              "front of a lens. No distances shown. See realign_far.py.")
    elif g["status"] == "unknown":
        print("Alignment: can't tell from this view (too little detail).")
    else:
        print(f"Alignment OK (rows within {abs(g['row_offset_px']):.1f} px).")
    trusted = g["status"] in ("ok", "unknown")

    readings = [engine.measure(*p) for p in pairs]
    good = [z for z, _, _ in readings if z is not None]
    if not trusted:
        print("Straight ahead: no reading (webcam alignment)")
    elif len(good) >= 3:
        print(f"Straight ahead: {np.median(good):.2f} m ({len(good)} of {FRAMES} frames agree)")
    else:
        print(f"Straight ahead: no reading ({readings[-1][1]})")

    rect = [engine.rectify_full(*p) for p in pairs]
    disp = np.stack([sp.compute_disparity(l, r, engine.matcher) for l, r in rect])
    disp[disp <= 0] = np.nan
    seen = np.isfinite(disp).sum(axis=0) >= 3
    d = np.where(seen, np.nanmedian(np.where(seen, disp, 0), axis=0), 0)
    left = rect[0][0]
    tex = engine.texture(left)
    h, w = left.shape

    z = engine._depth(d)
    z[(d <= 0) | (tex < de.TEXTURE_MIN) | (not trusted)] = np.nan
    if engine.fit:                                # sp.apply_correction, for a whole map
        inv = engine.fit["a"] / z + engine.fit["b"]
        z = np.where(inv > 0, 1.0 / np.where(inv > 0, inv, 1), np.nan)
    norm = np.clip((np.nan_to_num(z, nan=ZMAX) - ZMIN) / (ZMAX - ZMIN), 0, 1)
    cmap = cv2.applyColorMap(np.uint8(255 - norm * 255), cv2.COLORMAP_TURBO)
    cmap[~np.isfinite(z)] = (45, 45, 45)
    view = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)

    for gy in (0.15, 0.32, 0.5, 0.68, 0.85):
        for gx in (0.45, 0.6, 0.75, 0.9):         # the left strip has no overlap
            x, y = int(w * gx), int(h * gy)
            box = np.s_[max(0, y - 16):y + 16, max(0, x - 16):x + 16]
            val = engine.judge(d[box], tex[box])[0] if trusted else None
            for img in (view, cmap):
                cv2.circle(img, (x, y), 3, (255, 255, 255), -1)
                label(img, x + 6, y + 5, f"{val:.2f} m" if val else "--")
    y0f, y1f, x0f, x1f = sp.centered_roi(de.ROI_FRAC)
    for img in (view, cmap):
        cv2.rectangle(img, (int(w * x0f), int(h * y0f)), (int(w * x1f), int(h * y1f)),
                      (0, 220, 255), 1)
    label(view, 8, 20, "LEFT CAMERA")
    label(cmap, 8, 20, f"DISTANCE: red = {ZMIN} m, blue = {ZMAX} m, grey = no reading")
    cv2.imwrite(out, np.hstack([view, cmap]))
    print(f"Wrote {out} (nearest measurable distance {engine.near_limit_m:.2f} m)")


if __name__ == "__main__":
    main()
