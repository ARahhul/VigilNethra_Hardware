#!/usr/bin/env python3
"""StereoBM disparity + depth test against a real, measured object.

Expectations calibrated for this hardware before reading results:
~9.6cm baseline, 352x288 resolution -> usable/trustworthy depth range is
realistically ~0.3-2m. Depth error grows roughly as Z^2/(f*B), so this
is NOT tuned to look good at 3-4m -- that range is not resolvable with
this baseline and would just be overfitting to noise. Object should be
placed at a MEASURED distance in the 0.5-1.5m sweet spot, with real
texture (not the chessboard -- textureless/repetitive surfaces produce
garbage disparity for reasons unrelated to calibration quality).

Uses StereoBM (not SGBM -- already established SGBM is too slow for
this CPU).
"""
import sys
import time
import cv2
import numpy as np

LEFT_DEV = "/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.3:1.0-video-index0"
RIGHT_DEV = "/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.2:1.0-video-index0"
WIDTH, HEIGHT = 352, 288
WARMUP_FRAMES = 10

NUM_DISPARITIES = 96  # must be divisible by 16
BLOCK_SIZE = 15        # must be odd

# ROI (fraction of frame) to sample depth from -- centered, since we're
# asking for the object to be placed roughly centered in frame
SAMPLE_FRAC = 0.15


def open_cam(dev):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open {dev}")
    return cap


def main():
    known_distance_cm = float(sys.argv[1]) if len(sys.argv) > 1 else None

    calib = np.load("stereo_calibration.npz")
    left_map1, left_map2 = calib["Left_Map1"], calib["Left_Map2"]
    right_map1, right_map2 = calib["Right_Map1"], calib["Right_Map2"]
    Q = calib["Q"]

    left = open_cam(LEFT_DEV)
    right = open_cam(RIGHT_DEV)

    print(f"Warming up ({WARMUP_FRAMES} frames)...")
    for _ in range(WARMUP_FRAMES):
        left.grab()
        right.grab()
        left.retrieve()
        right.retrieve()
    time.sleep(0.5)

    gl = left.grab()
    gr = right.grab()
    ok_l, frame_l = left.retrieve()
    ok_r, frame_r = right.retrieve()
    left.release()
    right.release()
    if not (gl and gr and ok_l and ok_r):
        raise RuntimeError("failed to capture pair")

    rect_l = cv2.remap(frame_l, left_map1, left_map2, cv2.INTER_LINEAR)
    rect_r = cv2.remap(frame_r, right_map1, right_map2, cv2.INTER_LINEAR)
    cv2.imwrite("disparity_input_L.png", rect_l)
    cv2.imwrite("disparity_input_R.png", rect_r)

    gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)

    print(f"Pre-equalization brightness: L mean={gray_l.mean():.1f}, R mean={gray_r.mean():.1f}")
    if "--equalize" in sys.argv:
        gray_l = cv2.equalizeHist(gray_l)
        gray_r = cv2.equalizeHist(gray_r)
        print(f"Applied histogram equalization to both (diagnostic: testing "
              f"whether the L/R brightness mismatch is suppressing matches)")

    block_size = 9 if "--tuned" in sys.argv else BLOCK_SIZE
    stereo = cv2.StereoBM_create(numDisparities=NUM_DISPARITIES, blockSize=block_size)
    if "--tuned" in sys.argv:
        stereo.setTextureThreshold(0)
        stereo.setUniquenessRatio(5)
        stereo.setPreFilterCap(63)
        print(f"Using tuned params: blockSize=9, textureThreshold=0, "
              f"uniquenessRatio=5, preFilterCap=63")
    raw_disp = stereo.compute(gray_l, gray_r)  # int16, units of 1/16 px
    disp = raw_disp.astype(np.float32) / 16.0

    valid_mask = disp > 0
    valid_frac = valid_mask.mean() * 100
    print(f"\nValid (non-zero) disparity coverage: {valid_frac:.1f}% of frame")

    # colorized disparity map for visual reference
    disp_vis = np.zeros_like(disp, dtype=np.uint8)
    if valid_mask.any():
        d_min, d_max = disp[valid_mask].min(), disp[valid_mask].max()
        disp_norm = np.clip((disp - d_min) / max(d_max - d_min, 1e-6) * 255, 0, 255)
        disp_vis = disp_norm.astype(np.uint8)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)
    disp_color[~valid_mask] = 0
    cv2.imwrite("disparity_map.png", disp_color)

    # depth via Q matrix (same units as calibration -- meters, since
    # SQUARE_SIZE was specified in meters)
    points_3d = cv2.reprojectImageTo3D(disp, Q)
    depth_m = np.abs(points_3d[:, :, 2])  # sign of Z depends on T's sign
    # convention from stereoCalibrate, unrelated to baseline magnitude --
    # magnitude is the physically meaningful quantity here

    h, w = disp.shape
    cy, cx = h // 2, w // 2
    ry, rx = int(h * SAMPLE_FRAC / 2), int(w * SAMPLE_FRAC / 2)
    roi_mask = valid_mask[cy - ry:cy + ry, cx - rx:cx + rx]
    roi_depth = depth_m[cy - ry:cy + ry, cx - rx:cx + rx][roi_mask]
    # reject nonphysical/huge outliers (invalid disparity can produce Z
    # blowups even where disp>0 due to near-zero disparity edge cases)
    roi_depth = roi_depth[(roi_depth > 0) & (roi_depth < 10)]

    print(f"\nCenter ROI ({SAMPLE_FRAC*100:.0f}% of frame): "
          f"{roi_mask.sum()}/{roi_mask.size} pixels have valid disparity")

    if len(roi_depth) == 0:
        print("No valid depth samples in center ROI -- object likely out of "
              "usable range, untextured, or not centered in frame.")
    else:
        est_cm = np.median(roi_depth) * 100
        print(f"Estimated distance at center (median of {len(roi_depth)} "
              f"valid samples): {est_cm:.1f} cm")
        print(f"  (min={roi_depth.min()*100:.1f}cm, max={roi_depth.max()*100:.1f}cm, "
              f"std={roi_depth.std()*100:.1f}cm)")
        if known_distance_cm:
            err = est_cm - known_distance_cm
            err_pct = abs(err) / known_distance_cm * 100
            print(f"\nMeasured (actual) distance: {known_distance_cm:.1f} cm")
            print(f"Error: {err:+.1f} cm ({err_pct:.1f}%)")

    print("\nWrote disparity_input_L.png, disparity_input_R.png, disparity_map.png")


if __name__ == "__main__":
    main()
