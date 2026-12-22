#!/usr/bin/env python3
"""Run the stereo webcams at a sharper frame size than the calibration.

WHY THIS EXISTS
    The stereo calibration (stereo_calibration.npz) was built at 352x288, so
    depth has to be computed in that image geometry. But 352x288 is a poor
    video, and the left webcam now doubles as the scene camera: the Pi
    Camera's ribbon is too short to mount it on the car. The webcams'
    640x480 mode has 3x the pixels.

    Both frame sizes come from the same sensor, so a point's position in one
    mode is an affine function of its position in the other (the webcam
    scales and/or crops). Measure that function once per camera, and every
    640x480 frame can be resampled into the exact 352x288 geometry the
    calibration expects. The resampling is folded into the rectification
    remap (compose_maps), so it costs nothing extra per frame, and the left
    camera's full 640x480 frame is kept as the video.

MEASURE (once per rig, cameras in their usual USB ports)
    Point the rig at a still, well-lit, TEXTURED scene (posters, a bookshelf,
    newspaper) and keep it still for about 10 s, then:
        python3 mode_map.py measure                 # 640x480, the default
        python3 mode_map.py measure --size 800x600  # if the cameras offer it
    Each camera is filmed in both modes, SIFT features are matched between
    the two images, and an affine map is fitted with RANSAC. It writes
    mode_map.json, and refuses to save if the fit is poor (too few matches,
    a median residual over 0.6 px, or rotation/shear that scaling and
    cropping cannot produce).

    Afterwards, check depth once (depth_view.py, or a tape check with
    depth_correction.py): the resampled images are close to, but not
    bit-identical with, what the camera's own 352x288 mode produced.

USE
    record_session.py picks up mode_map.json automatically and captures at
    its size; `--capture-size calib` there forces the old 352x288 capture.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

MODE_MAP_FILE = "mode_map.json"
MIN_INLIERS = 40
MAX_MEDIAN_RESIDUAL_PX = 0.6     # in capture-size pixels
MAX_SHEAR = 0.02                 # off-diagonal affine terms: scaling/cropping gives ~0


def parse_size(text):
    """'640x480' -> (640, 480)."""
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"size must look like 640x480, got {text!r}")
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError(f"size must be positive, got {text!r}")
    return w, h


def fit_mode_affine(small_gray, big_gray, strict=True):
    """Affine A (2x3) with big_xy = A @ [small_x, small_y, 1], from SIFT matches.

    Returns a dict: affine, matches, inliers, median_residual_px (in big-image
    pixels), scale [sx, sy]. Raises ValueError if the fit cannot be trusted.
    """
    sift = cv2.SIFT_create(nfeatures=4000)
    k1, d1 = sift.detectAndCompute(small_gray, None)
    k2, d2 = sift.detectAndCompute(big_gray, None)
    if d1 is None or d2 is None or len(k1) < MIN_INLIERS or len(k2) < MIN_INLIERS:
        raise ValueError("too few features: point the rig at a textured, well-lit scene")
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < MIN_INLIERS:
        raise ValueError(f"only {len(good)} feature matches: use a more textured scene")
    src = np.float32([k1[m.queryIdx].pt for m in good])
    dst = np.float32([k2[m.trainIdx].pt for m in good])
    A, mask = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC,
                                   ransacReprojThreshold=1.5, maxIters=5000,
                                   confidence=0.999, refineIters=20)
    if A is None:
        raise ValueError("no affine fit found")
    inl = mask.ravel().astype(bool)
    pred = src[inl] @ A[:, :2].T + A[:, 2]
    resid = np.linalg.norm(pred - dst[inl], axis=1)

    # Refine on the pixels themselves (ECC). SIFT keypoint positions carry a
    # small scale-dependent bias between the two modes -- measured ~0.2 px in
    # simulation -- and any horizontal error here shifts every disparity.
    # ECC aligns intensities directly, in the same pixel convention as
    # cv2.remap, and is insensitive to the modes' brightness difference.
    s = max(A[0, 0], A[1, 1])
    inp = cv2.GaussianBlur(big_gray, (0, 0), 0.45 * s).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7)
    try:
        rho, W = cv2.findTransformECC(small_gray.astype(np.float32), inp,
                                      A.astype(np.float32), cv2.MOTION_AFFINE, crit, None, 3)
    except cv2.error as e:
        raise ValueError(f"pixel alignment (ECC) did not converge: {e}")
    W = W.astype(np.float64)
    h, w = small_gray.shape[:2]
    corners = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1]], float).T
    moved = float(np.abs(W @ corners - A @ corners).max())
    result = {
        "affine": W.tolist(),
        "matches": int(len(good)),
        "inliers": int(inl.sum()),
        "median_residual_px": round(float(np.median(resid)), 4),
        "ecc_correlation": round(float(rho), 4),
        "ecc_change_px": round(moved, 3),
        "scale": [round(float(W[0, 0]), 5), round(float(W[1, 1]), 5)],
    }
    A = W
    problems = []
    if result["inliers"] < MIN_INLIERS:
        problems.append(f"only {result['inliers']} inliers")
    if result["median_residual_px"] > MAX_MEDIAN_RESIDUAL_PX:
        problems.append(f"median residual {result['median_residual_px']} px "
                        f"> {MAX_MEDIAN_RESIDUAL_PX}")
    if moved > 1.0:
        problems.append(f"pixel alignment moved the fit by {moved:.2f} px (expected "
                        f"well under 1) -- the two captures do not line up")
    if rho < 0.8:
        problems.append(f"pixel alignment correlation only {rho:.2f}")
    if abs(A[0, 1]) > MAX_SHEAR or abs(A[1, 0]) > MAX_SHEAR:
        problems.append(f"rotation/shear terms {A[0, 1]:+.4f}, {A[1, 0]:+.4f} -- the "
                        f"camera or scene moved between the two captures")
    result["problems"] = problems
    if problems and strict:
        raise ValueError("; ".join(problems))
    return result


def full_frame_affine(small, big):
    """The exact map if the small mode is the WHOLE picture scaled down
    (pixel centres aligned): x_big = (x_small + 0.5) * sx - 0.5."""
    sx, sy = big[0] / small[0], big[1] / small[1]
    return [[sx, 0.0, 0.5 * sx - 0.5], [0.0, sy, 0.5 * sy - 0.5]]


def snap_to_full_frame(result, small, big, max_px=3.0):
    """Use the exact scaling when the measured fit agrees with it.

    Measured 2026-12-22 on both SPCA2281 webcams: 352x288 is the whole 640x480
    picture squeezed to 1.818 x 1.667 (fits: 1.8195/1.6695, 1.8175/1.6606).
    The exact scaling is better than a noisy fit of the same thing."""
    A, N = np.asarray(result["affine"]), np.asarray(full_frame_affine(small, big))
    w, h = small
    c = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1]], float).T
    off = float(np.abs(A @ c - N @ c).max())
    if off <= max_px:
        return {**result, "affine": N.tolist(), "measured_affine": A.tolist(),
                "snapped": "full frame", "snap_distance_px": round(off, 3)}
    return result


def _float_maps(map1, map2):
    """Any OpenCV remap pair -> (mapx, mapy) float32."""
    if map1.ndim == 3 and map1.dtype == np.int16:            # CV_16SC2 + CV_16UC1
        return cv2.convertMaps(map1, map2, cv2.CV_32FC1)
    if map1.ndim == 3:                                       # CV_32FC2
        return (np.ascontiguousarray(map1[..., 0], np.float32),
                np.ascontiguousarray(map1[..., 1], np.float32))
    return map1.astype(np.float32), map2.astype(np.float32)  # CV_32FC1 x2


def compose_maps(map1, map2, affine):
    """Rectification maps that read from the CAPTURE-size frame.

    map1/map2 say, for each rectified output pixel, where to sample the
    calibration-size frame. Pushing those positions through the measured
    affine gives where to sample the capture-size frame instead, so one
    cv2.remap goes straight from a 640x480 frame to the 352x288 rectified
    image the calibration (Q, disparities) expects.
    """
    A = np.asarray(affine, np.float64)
    x, y = _float_maps(map1, map2)
    bx = (A[0, 0] * x + A[0, 1] * y + A[0, 2]).astype(np.float32)
    by = (A[1, 0] * x + A[1, 1] * y + A[1, 2]).astype(np.float32)
    return cv2.convertMaps(bx, by, cv2.CV_16SC2)


def load_mode_map(path, calib_size):
    """The saved mode map, or None if there is none for this calibration size."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        mm = json.load(f)
    if tuple(mm.get("calib_size", ())) != tuple(calib_size):
        print(f"NOTE: {path} was measured for {mm.get('calib_size')}, but the "
              f"calibration is {list(calib_size)} -- ignoring it. Re-run "
              f"`python3 mode_map.py measure`.")
        return None
    return mm


def capture_gray(dev, size, warm=40, n_avg=5):
    """Mean of n_avg grey frames from `dev` at `size`, after `warm` frames."""
    w, h = size
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"failed to open {dev}")
        got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if got != (w, h):
            raise RuntimeError(f"{os.path.basename(dev)} gave {got[0]}x{got[1]}, "
                               f"not {w}x{h}: that size is not supported")
        for _ in range(warm):              # let automatic exposure converge
            cap.read()
        frames = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
                  for ok, f in (cap.read() for _ in range(n_avg)) if ok]
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"no frames from {dev}")
    return np.clip(np.mean(frames, axis=0), 0, 255).astype(np.uint8)


def cmd_measure(args):
    from rig_devices import LEFT_DEV, RIGHT_DEV
    import lock_cameras

    calib = np.load(args.calib)
    h, w = calib["Left_Map1"].shape[:2]
    small, big = (w, h), args.size
    if big == small:
        sys.exit(f"--size {big[0]}x{big[1]} is the calibration size already; nothing to map.")
    print(f"Mapping {big[0]}x{big[1]} onto the calibration's {w}x{h}. Keep the rig "
          f"and scene still...")
    out = {"calib_size": list(small), "capture_size": list(big),
           "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    for side, dev in (("left", LEFT_DEV), ("right", RIGHT_DEV)):
        # Automatic exposure while measuring: a camera left frozen from a
        # 352x288 lock can come out ~3x darker/brighter in the other mode.
        lock_cameras.v4l2_set(dev, auto_exposure=lock_cameras.AUTO_EXPOSURE_MODE,
                              white_balance_automatic=1)
        g_small = capture_gray(dev, small)
        g_big = capture_gray(dev, big)
        try:
            r = snap_to_full_frame(fit_mode_affine(g_small, g_big, strict=False), small, big)
            if r["problems"] and "snapped" not in r:
                raise ValueError("; ".join(r["problems"]))
        except ValueError as e:
            sys.exit(f"{side}: {e}. Nothing saved.")
        out[side] = r
        print(f"  {side:5s}: scale x{r['scale'][0]:.4f} / y{r['scale'][1]:.4f}, "
              f"offset ({r['affine'][0][2]:+.2f}, {r['affine'][1][2]:+.2f}) px, "
              f"{r['inliers']}/{r['matches']} inliers, median residual "
              f"{r['median_residual_px']:.3f} px"
              + (" -> whole frame, exact scaling used" if "snapped" in r else ""))
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {args.out}. record_session.py will now capture at "
          f"{big[0]}x{big[1]}. Check depth once (depth_view.py) before relying on it.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure", help="measure the mode map for both cameras")
    m.add_argument("--size", type=parse_size, default=(640, 480),
                   help="capture size to map (default 640x480)")
    m.add_argument("--calib", default="stereo_calibration.npz")
    m.add_argument("--out", default=MODE_MAP_FILE)
    args = ap.parse_args()
    if args.cmd == "measure":
        cmd_measure(args)


if __name__ == "__main__":
    main()
