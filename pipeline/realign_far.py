#!/usr/bin/env python3
"""Re-align the stereo cameras from a far-away view, without a board.

WHEN TO USE
    A camera got nudged: record_incident.py or depth_view.py says the cameras
    have moved since calibration. The lenses have not changed, only the angle
    between the cameras, so three small rotations are all that must be found.

WHY A FAR VIEW
    Matching features fixes pitch and roll (they must land on the same row).
    Yaw, how much the cameras turn toward each other, only shifts every
    disparity by the same amount and is invisible in an ordinary room. An
    object of known, LARGE distance reveals it: something 30 m away must have
    almost no left/right shift. An error in that distance hardly matters:
    30 m mistaken for 60 m is about 1 px at 640 wide, or 3% at 2 m.

    python3 realign_far.py --distance 30 --dry-run    # report only
    python3 realign_far.py --distance 30              # back up and save

Point the rig at a view where the FARTHEST clearly visible things (trees,
buildings) are about --distance metres away. Nearer things may be in view too.
A bigger change than --max-deg is refused: that needs a new calibration.
"""
import argparse
import os
import shutil
import sys
import time

import cv2
import numpy as np

import mode_map
from camera_io import CameraError, StereoCameras
from depth_engine import calib_path_default


def match(gl, gr):
    """Mutual SIFT matches as (N,2) left and right pixel arrays."""
    sift = cv2.SIFT_create(2500, contrastThreshold=0.01)
    kl, dl = sift.detectAndCompute(gl, None)
    kr, dr = sift.detectAndCompute(gr, None)
    if dl is None or dr is None or len(kl) < 8 or len(kr) < 8:
        return np.empty((0, 2)), np.empty((0, 2))
    bf = cv2.BFMatcher()
    fwd = [p for p in bf.knnMatch(dl, dr, k=2) if len(p) == 2]
    bwd = {p[0].queryIdx: p[0].trainIdx for p in bf.knnMatch(dr, dl, k=2)
           if len(p) == 2 and p[0].distance < 0.75 * p[1].distance}
    good = [m for m, n in fwd if m.distance < 0.75 * n.distance
            and bwd.get(m.trainIdx) == m.queryIdx]
    return (np.float64([kl[m.queryIdx].pt for m in good]).reshape(-1, 2),
            np.float64([kr[m.trainIdx].pt for m in good]).reshape(-1, 2))


def rect_rays(px, K, D, R):
    """Pixels -> (x/z, y/z) in the rectified camera's frame."""
    return cv2.undistortPoints(px.reshape(-1, 1, 2), K, D, R=R).reshape(-1, 2)


def rotate(xy, rvec):
    v = np.column_stack([xy, np.ones(len(xy))]) @ cv2.Rodrigues(np.float64(rvec))[0].T
    return v[:, :2] / v[:, 2:]


def far_shift(dx_px, window=2.0):
    """The lowest well-supported disparity: the farthest thing in view."""
    d = np.sort(dx_px)
    need = max(8, int(0.06 * len(d)))
    for i in range(len(d) - need + 1):
        if d[i + need - 1] - d[i] <= window:
            sel = d[(d >= d[i]) & (d <= d[i] + window)]
            return float(np.median(sel)), len(sel)
    return None, 0


def solve(xl, xr, f, far_px, iters=30):
    """Small rotation of the right rectified view: (rvec, inliers, dy px, far px)."""
    r = np.zeros(3)
    keep = np.ones(len(xl), bool)
    for it in range(iters):
        cur = rotate(xr, r)
        dy = (xl[:, 1] - cur[:, 1]) * f
        if it in (4, 8, 12):
            keep = np.abs(dy - np.median(dy)) < (12, 5, 2.5)[(4, 8, 12).index(it)]
        J = np.column_stack([(rotate(xr, r + e)[:, 1] - cur[:, 1]) * f / 1e-5
                             for e in (np.array([1e-5, 0, 0]), np.array([0, 0, 1e-5]))])
        w = 1 / (1 + (dy / 1.5) ** 2) * keep
        step = np.linalg.lstsq(J * w[:, None], dy * w, rcond=None)[0]
        r[[0, 2]] += step
        dx = (xl[keep, 0] - rotate(xr, r)[keep, 0]) * f
        far, n_far = far_shift(dx)
        if far is None:
            raise ValueError("no group of far features found")
        # rotating the right view by +ry moves its points by about +ry in x
        r[1] += (far - far_px) / f
    cur = rotate(xr, r)
    dy = (xl[keep, 1] - cur[keep, 1]) * f
    far, n_far = far_shift((xl[keep, 0] - cur[keep, 0]) * f)
    return r, keep, float(np.mean(np.abs(dy))), far, n_far


def capture(size, n):
    with StereoCameras(size) as cams:
        cams.settle()
        out = []
        for _ in range(n):
            out.append(cams.pair())
            time.sleep(0.2)
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--distance", type=float, required=True,
                    help="rough distance to the farthest clear objects, metres (10 or more)")
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--max-deg", type=float, default=3.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--calib", default=calib_path_default())
    a = ap.parse_args()
    if a.distance < 10:
        ap.error("--distance must be 10 m or more; nearer views cannot fix the yaw")

    c = dict(np.load(a.calib))
    h, w = c["Left_Map1"].shape[:2]
    folder = os.path.dirname(os.path.abspath(a.calib))
    mm = mode_map.load_mode_map(os.path.join(folder, mode_map.MODE_MAP_FILE), (w, h))
    size = tuple(mm["capture_size"]) if mm else (w, h)
    try:
        pairs = capture(size, a.pairs)
    except CameraError as e:
        sys.exit(str(e))
    pl, pr = [], []
    for gl, gr in pairs:
        l, r = match(gl, gr)
        pl.append(l); pr.append(r)
    pl, pr = np.concatenate(pl), np.concatenate(pr)
    if len(pl) < 60:
        sys.exit(f"Only {len(pl)} matches: point the rig at a clearer, more detailed view.")
    if mm:                        # capture-size pixels -> calibration-size pixels
        back = lambda p, A: (p - np.asarray(A)[:, 2]) @ np.linalg.inv(np.asarray(A)[:, :2]).T
        pl, pr = back(pl, mm["left"]["affine"]), back(pr, mm["right"]["affine"])

    f, B = float(c["PL"][0, 0]), float(np.linalg.norm(c["T"]))
    xl = rect_rays(pl, c["MLS"], c["dLS"], c["RL"])
    xr = rect_rays(pr, c["MRS"], c["dRS"], c["RR"])
    far_px = f * B / a.distance
    before = (xl[:, 1] - xr[:, 1]) * f
    try:
        rvec, keep, dy, far, n_far = solve(xl, xr, f, far_px)
    except ValueError as e:
        sys.exit(f"{e}: is anything about {a.distance:g} m away clearly visible?")
    deg = np.degrees(rvec)
    print(f"Matches: {len(pl)}, used {int(keep.sum())}, far group {n_far}")
    print(f"Row error: {np.median(np.abs(before)):.2f} px before -> {dy:.2f} px mean after "
          f"(at {w} wide)")
    print(f"Correction: pitch {deg[0]:+.2f}, yaw {deg[1]:+.2f}, roll {deg[2]:+.2f} degrees")
    print(f"Far objects now read {f * B / far if far > 0 else float('inf'):.1f} m "
          f"(told {a.distance:g} m)")
    problems = []
    if np.abs(deg).max() > a.max_deg:
        problems.append(f"a camera moved more than {a.max_deg:g} degrees: calibrate again instead")
    if dy > 0.7:
        problems.append(f"rows still disagree by {dy:.2f} px")
    if keep.sum() < 60 or keep.mean() < 0.4:
        problems.append("too few matches agree with each other")
    if n_far < 20:
        problems.append("too few features on the far objects")
    if problems:
        sys.exit("NOT saved: " + "; ".join(problems))
    if a.dry_run:
        print("Dry run: nothing saved.")
        return

    RR = cv2.Rodrigues(rvec)[0] @ c["RR"]
    m1, m2 = cv2.initUndistortRectifyMap(c["MRS"], c["dRS"], RR, c["PR"], (w, h), cv2.CV_16SC2)
    T_rect = c["RR"] @ c["T"]
    c.update(RR=RR, Right_Map1=m1, Right_Map2=m2, R=RR.T @ c["RL"], T=RR.T @ T_rect,
             realigned_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
             realign_deg=deg, realign_far_m=a.distance)
    os.makedirs(os.path.join(folder, "archive"), exist_ok=True)
    backup = os.path.join(folder, "archive", time.strftime("stereo_calibration_%Y%m%dT%H%M%S.npz"))
    shutil.copy2(a.calib, backup)
    np.savez(a.calib, **c)
    print(f"Saved {a.calib} (previous one in {backup}). Any tape-measure correction "
          f"belonged to the old alignment and is no longer applied.")


if __name__ == "__main__":
    main()
