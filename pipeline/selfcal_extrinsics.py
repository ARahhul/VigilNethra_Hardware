#!/usr/bin/env python3
"""Board-free stereo re-calibration: re-measure how the two cameras sit
relative to each other from ordinary scene features.

WHEN TO USE
    The cameras moved relative to each other (re-mounted, knocked, swapped
    back) and no calibration board is available. Each camera's own lens model
    (focal length, distortion) does not change when it is moved, so the
    intrinsics from the last board calibration are kept, and only the
    rotation R and translation T between the cameras are re-estimated from
    SIFT matches between the two raw images.

SOLVERS
    constrained (default)
        For a SIDE-BY-SIDE rig with a short baseline (11 cm) and a scene
        1-3 m away, the free essential-matrix solve is ill-conditioned: the
        direction of the baseline is barely visible in the images, and it
        wanders (observed 2026-12-11: "10 cm forward" for a side-by-side
        rig). The constrained solver instead fits
            R            3 small rotations (free),
            T direction  2 angles, with a soft prior (--side-sigma-deg) that
                         the cameras sit side by side,
            right focal  relative scale of the right camera's focal length
                         vs. the left (soft prior 3%, --no-fit-focal to fix),
        by robust (Cauchy) Gauss-Newton on the Sampson epipolar error.
        Yaw (rotation about the vertical axis) is only weakly visible: it
        shifts all disparities by a constant, which is exactly the offset
        term that depth_correction.py measures and removes.
    free
        The previous method: essential matrix (RANSAC + LMEDS) and
        recoverPose. Only use for diagnosis / widely separated cameras.

    Features alone cannot give scale, so |T| is set from --baseline-cm: the
    distance between the two lens centres measured with a tape. Any residual
    scale/offset error is then measured and removed by depth_correction.py.

FRAMES
    Every captured pair is saved to selfcal_pairs/<time>/ so the solve can be
    repeated without recapturing:  --from-dir selfcal_pairs/<time>

Run on the Pi (cameras fixed in their final mounting, after lock_cameras.py):
    python3 selfcal_extrinsics.py --baseline-cm 11 --pairs 20 --dry-run
    python3 selfcal_extrinsics.py --baseline-cm 11 --pairs 20
    python3 selfcal_extrinsics.py --baseline-cm 11 --from-dir selfcal_pairs/<time>

The existing stereo_calibration.npz is backed up to archive/ before writing,
and nothing is written unless the stability and alignment checks pass.
"""
import argparse
import glob
import os
import shutil
import time

import cv2
import numpy as np

from rig_devices import LEFT_DEV, RIGHT_DEV  # port mapping lives in rig_devices.py
CALIB = "stereo_calibration.npz"


def open_cam(dev, w, h):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open {dev}")
    return cap


def match_pair(sift, gl, gr):
    kl, dl = sift.detectAndCompute(gl, None)
    kr, dr = sift.detectAndCompute(gr, None)
    if dl is None or dr is None or len(kl) < 8 or len(kr) < 8:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    fwd = bf.knnMatch(dl, dr, k=2)
    bwd = {m.queryIdx: m.trainIdx for m, n in
           (p for p in bf.knnMatch(dr, dl, k=2) if len(p) == 2)
           if m.distance < 0.75 * n.distance}
    pl, pr = [], []
    for p in fwd:
        if len(p) != 2:
            continue
        m, n = p
        # Lowe ratio test + mutual consistency
        if m.distance < 0.75 * n.distance and bwd.get(m.trainIdx) == m.queryIdx:
            pl.append(kl[m.queryIdx].pt)
            pr.append(kr[m.trainIdx].pt)
    return np.float32(pl).reshape(-1, 2), np.float32(pr).reshape(-1, 2)


# ---------------------------------------------------------------- frames ---

def capture_pairs(args, w, h, ldev, rdev, save_dir):
    try:
        import lock_cameras
        lock_cameras.apply_settings()
    except Exception as e:
        print(f"NOTE: could not apply locked camera settings ({e})")
    left, right = open_cam(ldev, w, h), open_cam(rdev, w, h)
    for _ in range(10):
        left.grab(); right.grab(); left.retrieve(); right.retrieve()
    os.makedirs(save_dir, exist_ok=True)
    pairs = []
    print(f"Capturing {args.pairs} pairs at {w}x{h}, one every {args.interval:.0f}s. "
          f"Slowly pan the rig between cluttered views; keep the cameras' mounting fixed.")
    for k in (5, 4, 3, 2, 1):
        print(f"  starting in {k}...", flush=True)
        time.sleep(1)
    try:
        for i in range(args.pairs):
            t_next = time.time() + args.interval
            left.grab(); right.grab()
            ok_l, fl = left.retrieve()
            ok_r, fr = right.retrieve()
            if not (ok_l and ok_r):
                print(f"  [{i+1}] capture failed")
                continue
            cv2.imwrite(os.path.join(save_dir, f"L_{i:02d}.png"), fl)
            cv2.imwrite(os.path.join(save_dir, f"R_{i:02d}.png"), fr)
            pairs.append((fl, fr))
            print(f"  [{i+1}/{args.pairs}] captured")
            while time.time() < t_next:
                left.grab(); right.grab()
    finally:
        left.release(); right.release()
    print(f"Frames saved to {save_dir}/")
    return pairs


def count_views(pairs, min_shift_px=20.0):
    """Number of distinct views among the left frames. A rig that was not
    panned gives 20 copies of one view: the half-sample stability check then
    only re-tests the same features, and one view at one distance cannot
    separate camera pitch from a vertical baseline offset (observed
    2026-12-11: two static captures disagreed by 1.3 px)."""
    reps = []
    for fl, _ in pairs:
        g = cv2.cvtColor(fl, cv2.COLOR_BGR2GRAY).astype(np.float32)
        new = True
        for r in reps:
            (dx, dy), resp = cv2.phaseCorrelate(r, g)
            if resp > 0.1 and np.hypot(dx, dy) < min_shift_px:
                new = False
                break
        if new:
            reps.append(g)
    return len(reps)


def load_pairs(d):
    pairs = []
    for lp in sorted(glob.glob(os.path.join(d, "L_*.png"))):
        rp = os.path.join(d, "R_" + os.path.basename(lp)[2:])
        if os.path.exists(rp):
            pairs.append((cv2.imread(lp), cv2.imread(rp)))
    if not pairs:
        raise SystemExit(f"no L_*.png / R_*.png pairs in {d}")
    print(f"Loaded {len(pairs)} pairs from {d}/")
    return pairs


# ------------------------------------------------------ constrained solve ---

def rot(rv):
    return cv2.Rodrigues(np.asarray(rv, np.float64).reshape(3, 1))[0]


def unpack(p):
    """p = [rx, ry, rz, ty, tz, log_s] -> R, unit t (pointing -x), s."""
    R = rot(p[0:3])
    t = np.array([-1.0, p[3], p[4]])
    return R, t / np.linalg.norm(t), float(np.exp(p[5]))


def sampson_px(p, nl, nr, f):
    """Signed Sampson epipolar error in pixels for every match."""
    R, t, s = unpack(p)
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    E = tx @ R
    xl = np.c_[nl, np.ones(len(nl))]
    xr = np.c_[nr / s, np.ones(len(nr))]   # right focal x s => normalised coords / s
    Exl = xl @ E.T
    Etxr = xr @ E
    e = np.sum(xr * Exl, axis=1)
    den = Exl[:, 0] ** 2 + Exl[:, 1] ** 2 + Etxr[:, 0] ** 2 + Etxr[:, 1] ** 2
    return e / np.sqrt(np.maximum(den, 1e-18)) * f


def solve_constrained(p0, nl, nr, f, sig_t, sig_s, fit_focal, c=1.0, iters=60):
    """Robust (Cauchy, scale c px) Levenberg-Marquardt with soft priors on the
    baseline direction (sig_t, radians) and right focal scale (sig_s)."""
    free = [0, 1, 2, 3, 4] + ([5] if fit_focal else [])
    p = np.array(p0, np.float64)
    if not fit_focal:
        p[5] = 0.0
    prior_sig = {3: np.tan(sig_t), 4: np.tan(sig_t), 5: sig_s}

    def cost(q):
        r = sampson_px(q, nl, nr, f)
        pr = sum((q[k] / prior_sig[k]) ** 2 for k in free if k in prior_sig)
        return float(np.sum(0.5 * c * c * np.log1p((r / c) ** 2)) + 0.5 * pr)

    lam, cur = 1e-3, cost(p)
    for _ in range(iters):
        r = sampson_px(p, nl, nr, f)
        w = 1.0 / (1.0 + (r / c) ** 2)               # IRLS weights for Cauchy
        J = np.empty((len(r), len(free)))
        for j, k in enumerate(free):
            d = np.zeros(6); d[k] = 1e-6
            J[:, j] = (sampson_px(p + d, nl, nr, f) - sampson_px(p - d, nl, nr, f)) / 2e-6
        A = (J * w[:, None]).T @ J
        g = (J * w[:, None]).T @ r
        for j, k in enumerate(free):
            if k in prior_sig:
                A[j, j] += 1.0 / prior_sig[k] ** 2
                g[j] += p[k] / prior_sig[k] ** 2
        improved = False
        for _ in range(8):
            dp = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -g)
            q = p.copy(); q[free] += dp
            new = cost(q)
            if new < cur:
                p, cur, lam = q, new, max(lam / 3, 1e-7)
                improved = True
                break
            lam *= 10
        if not improved or np.max(np.abs(dp)) < 1e-9:
            break
    return p, cur


def initial_rotations(nl, nr, R_free):
    cands = [np.zeros(3)]
    H, _ = cv2.findHomography(nl, nr, cv2.RANSAC, 0.01)
    if H is not None:
        # far scene: H ~ R (up to scale); take the closest rotation
        U, _, Vt = np.linalg.svd(H / np.cbrt(np.linalg.det(H)))
        Rh = U @ Vt
        if np.linalg.det(Rh) > 0:
            cands.append(cv2.Rodrigues(Rh)[0].ravel())
    if R_free is not None:
        cands.append(cv2.Rodrigues(R_free)[0].ravel())
    return cands


def far_field_rows(p, nl_grid, KR, baseline_m, z_m):
    """Predicted right-image (x, y) pixels of left-grid rays at depth z_m
    (np.inf for far points) under solution p."""
    R, t, s = unpack(p)
    X = np.c_[nl_grid, np.ones(len(nl_grid))]
    if np.isfinite(z_m):
        Xr = (X * z_m) @ R.T + t * baseline_m
    else:
        Xr = X @ R.T
    u = KR[0, 0] * s * Xr[:, 0] / Xr[:, 2] + KR[0, 2]
    v = KR[1, 1] * s * Xr[:, 1] / Xr[:, 2] + KR[1, 2]
    return u, v


def free_solve(nl, nr, thr):
    E, mask = cv2.findEssentialMat(nl, nr, np.eye(3), method=cv2.RANSAC,
                                   prob=0.9999, threshold=thr)
    if E is None or E.shape != (3, 3):
        return None, None, None
    inl = mask.ravel() == 1
    E2, mask2 = cv2.findEssentialMat(nl[inl], nr[inl], np.eye(3), method=cv2.LMEDS)
    if E2 is not None and E2.shape == (3, 3):
        E = E2
        idx = np.flatnonzero(inl)
        inl = np.zeros_like(inl)
        inl[idx[mask2.ravel() == 1]] = True
    _, R, t, _ = cv2.recoverPose(E, nl[inl], nr[inl], np.eye(3))
    return R, t.ravel() / np.linalg.norm(t), inl


# ------------------------------------------------------------------ main ---

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline-cm", type=float, required=True,
                    help="tape-measured distance between the two lens centres")
    ap.add_argument("--pairs", type=int, default=20, help="stereo pairs to capture")
    ap.add_argument("--interval", type=float, default=2.0,
                    help="seconds between captures (pan the rig meanwhile)")
    ap.add_argument("--from-dir", help="re-solve from saved frames instead of capturing")
    ap.add_argument("--solver", choices=["constrained", "free"], default="constrained")
    ap.add_argument("--side-sigma-deg", type=float, default=3.0,
                    help="constrained: how far (1 sigma) the baseline may tilt from "
                         "pure side-by-side")
    ap.add_argument("--no-fit-focal", action="store_true",
                    help="constrained: keep the right camera's focal length as calibrated")
    ap.add_argument("--min-views", type=int, default=4,
                    help="distinct views (rig panned between them) required to write")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    ap.add_argument("--accept-unstable", action="store_true",
                    help="write even though the stability check fails (all other "
                         "checks still apply). For when the old calibration is known "
                         "to be wrong, e.g. after a remount; check the live result.")
    ap.add_argument("--swap", action="store_true",
                    help="test only: treat the hub ports as swapped (needs --dry-run)")
    args = ap.parse_args()
    if args.swap and not args.dry_run:
        ap.error("--swap is for diagnosis only; fix rig_devices.py instead")

    calib = np.load(CALIB)
    h, w = calib["Left_Map1"].shape[:2]
    KL, DL = calib["MLS"], calib["dLS"]
    KR, DR = calib["MRS"], calib["dRS"]
    size = (w, h)
    B = args.baseline_cm / 100.0

    if args.from_dir:
        pairs = load_pairs(args.from_dir)
        if args.swap:
            pairs = [(r, l) for l, r in pairs]
    else:
        ldev, rdev = (RIGHT_DEV, LEFT_DEV) if args.swap else (LEFT_DEV, RIGHT_DEV)
        save_dir = os.path.join("selfcal_pairs", time.strftime("%Y%m%dT%H%M%S"))
        pairs = capture_pairs(args, w, h, ldev, rdev, save_dir)

    # Lower contrast threshold than SIFT's default 0.04: indoor scenes at this
    # resolution are low-contrast, and every extra correct match helps.
    sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.015)
    all_l, all_r = [], []
    for i, (fl, fr) in enumerate(pairs):
        if fl.shape[:2] != (h, w) or fr.shape[:2] != (h, w):
            raise SystemExit(f"pair {i}: frame size {fl.shape[1]}x{fl.shape[0]} != "
                             f"calibration {w}x{h}")
        pl, pr = match_pair(sift, cv2.cvtColor(fl, cv2.COLOR_BGR2GRAY),
                            cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
        all_l.append(pl); all_r.append(pr)
        print(f"  pair {i+1:2d}: {len(pl)} matches")

    pl = np.concatenate(all_l) if all_l else np.empty((0, 2), np.float32)
    pr = np.concatenate(all_r) if all_r else np.empty((0, 2), np.float32)
    if len(pl) < 50:
        raise SystemExit(f"Only {len(pl)} matches in total -- need a brighter, more "
                         f"textured scene (and the lens caps off).")

    # Normalised, undistorted coordinates: each camera with its OWN intrinsics.
    nl = cv2.undistortPoints(pl.reshape(-1, 1, 2), KL, DL).reshape(-1, 2).astype(np.float64)
    nr = cv2.undistortPoints(pr.reshape(-1, 1, 2), KR, DR).reshape(-1, 2).astype(np.float64)
    f_mean = float(np.mean([KL[0, 0], KL[1, 1], KR[0, 0], KR[1, 1]]))
    thr = 1.0 / f_mean                      # ~1px in normalised units

    R_free, t_free, _ = free_solve(nl, nr, thr)
    rng = np.random.default_rng(0)

    # grid of left-image rays for the stability metric
    gx, gy = np.meshgrid(np.linspace(0.1 * w, 0.9 * w, 9), np.linspace(0.1 * h, 0.9 * h, 7))
    grid = np.c_[gx.ravel(), gy.ravel()].astype(np.float32)
    nl_grid = cv2.undistortPoints(grid.reshape(-1, 1, 2), KL, DL).reshape(-1, 2)

    s = 1.0
    if args.solver == "free":
        if R_free is None:
            raise SystemExit("free solver failed (no essential matrix)")
        R, tdir = R_free, t_free
        res = None
        _, _, inl = free_solve(nl, nr, thr)
        t_dirs, r_angles = [], []
        idx = np.flatnonzero(inl)
        for _ in range(8):
            sub = rng.choice(idx, size=max(8, len(idx) // 2), replace=False)
            Rs, ts, _ = free_solve(nl[sub], nr[sub], thr)
            if Rs is None:
                continue
            t_dirs.append(np.degrees(np.arccos(np.clip(abs(ts @ tdir), 0, 1))))
            r_angles.append(np.degrees(np.linalg.norm(cv2.Rodrigues(Rs @ R.T)[0])))
        t_spread = float(np.median(t_dirs)) if t_dirs else 180.0
        r_spread = float(np.median(r_angles)) if r_angles else 180.0
        stable = t_spread <= 3.0 and r_spread <= 0.3
        stab_msg = (f"baseline direction varies {t_spread:.1f} deg, rotation "
                    f"{r_spread:.2f} deg (want < 3 and < 0.3)")
    else:
        sig_t = np.radians(args.side_sigma_deg)
        fit_focal = not args.no_fit_focal
        best = None
        for rv in initial_rotations(nl, nr, R_free):
            p0 = np.r_[rv, 0.0, 0.0, 0.0]
            p, cst = solve_constrained(p0, nl, nr, f_mean, sig_t, 0.03, fit_focal, c=2.0)
            if best is None or cst < best[1]:
                best = (p, cst)
        p = best[0]
        # inliers, then refine on them with a tighter robust scale
        r = sampson_px(p, nl, nr, f_mean)
        inl = np.abs(r) < 3.0
        p, _ = solve_constrained(p, nl[inl], nr[inl], f_mean, sig_t, 0.03, fit_focal, c=1.0)
        r = sampson_px(p, nl, nr, f_mean)
        inl = np.abs(r) < 2.0
        p, _ = solve_constrained(p, nl[inl], nr[inl], f_mean, sig_t, 0.03, fit_focal, c=1.0)
        res = sampson_px(p, nl[inl], nr[inl], f_mean)
        R, tdir, s = unpack(p)

        # STABILITY: re-solve on random halves of the inliers and compare what
        # matters for matching -- where a left pixel's epipolar row lands in
        # the right image (vertical, must agree to well under 1 px) -- and,
        # separately, the constant disparity offset from yaw, which
        # depth_correction.py removes.
        u0i, v0i = far_field_rows(p, nl_grid, KR, B, np.inf)
        u01, v01 = far_field_rows(p, nl_grid, KR, B, 1.0)
        idx = np.flatnonzero(inl)
        v_spread, u_spread = [], []
        for _ in range(8):
            sub = rng.choice(idx, size=max(12, len(idx) // 2), replace=False)
            ps, _ = solve_constrained(p, nl[sub], nr[sub], f_mean, sig_t, 0.03,
                                      fit_focal, c=1.0)
            ui, vi = far_field_rows(ps, nl_grid, KR, B, np.inf)
            u1, v1 = far_field_rows(ps, nl_grid, KR, B, 1.0)
            v_spread.append(max(np.max(np.abs(vi - v0i)), np.max(np.abs(v1 - v01))))
            u_spread.append(np.median(np.abs(ui - u0i)))
        v_sp = float(np.median(v_spread))
        u_sp = float(np.median(u_spread))
        stable = v_sp <= 0.5
        stab_msg = (f"epipolar rows move {v_sp:.2f} px (want < 0.5); "
                    f"disparity offset moves {u_sp:.2f} px (removed later by "
                    f"depth_correction.py)")

    T = tdir.reshape(3, 1) * B
    KR_new = KR.copy()
    KR_new[0, 0] *= s
    KR_new[1, 1] *= s

    RL, RR, PL, PR, Q, _, _ = cv2.stereoRectify(KL, DL, KR_new, DR, size, R, T, alpha=0)
    lmap = cv2.initUndistortRectifyMap(KL, DL, RL, PL, size, cv2.CV_16SC2)
    rmap = cv2.initUndistortRectifyMap(KR_new, DR, RR, PR, size, cv2.CV_16SC2)

    # Quality: vertical mismatch of the inlier matches after rectification.
    ul = cv2.undistortPoints(pl[inl].reshape(-1, 1, 2), KL, DL, R=RL, P=PL).reshape(-1, 2)
    ur = cv2.undistortPoints(pr[inl].reshape(-1, 1, 2), KR_new, DR, R=RR, P=PR).reshape(-1, 2)
    dy = np.abs(ul[:, 1] - ur[:, 1])
    dx = ul[:, 0] - ur[:, 0]
    rv_deg = np.degrees(cv2.Rodrigues(R)[0].ravel())
    angle = float(np.linalg.norm(rv_deg))
    old_angle = np.degrees(np.linalg.norm(cv2.Rodrigues(calib["R"])[0]))
    f_rect = float(PL[0, 0])

    print(f"\n--- Board-free extrinsic calibration ({args.solver} solver) ---")
    print(f"Matches: {len(pl)} total, {int(inl.sum())} inliers")
    if res is not None:
        print(f"Epipolar residual of inliers: median {np.median(np.abs(res)):.3f}px")
    print(f"Rotation between cameras: {angle:.2f} deg  (pitch {rv_deg[0]:+.2f}, "
          f"yaw {rv_deg[1]:+.2f}, roll {rv_deg[2]:+.2f}; previous calibration: "
          f"{old_angle:.2f} deg)")
    print(f"Baseline direction: x={T[0,0]*100:+.1f} y={T[1,0]*100:+.1f} "
          f"z={T[2,0]*100:+.1f} cm (|T| set to {args.baseline_cm:.1f}cm)")
    if args.solver == "constrained":
        print(f"Right focal scale vs. calibration: {s:.4f}"
              + ("" if not args.no_fit_focal else " (fixed)"))
    print(f"Rectified vertical error: mean {dy.mean():.3f}px, 95th pct "
          f"{np.percentile(dy, 95):.3f}px (aim < 0.5 mean)")
    print(f"Disparity of inliers: median {np.median(dx):+.1f}px, "
          f"{(dx > 0).mean()*100:.0f}% positive  (rectified focal {f_rect:.0f}px "
          f"-> ~{f_rect * B / max(np.median(dx), 1e-6):.2f} m median scene depth)")
    print(f"Stability (half-sample re-solves): {stab_msg}")
    n_views = count_views(pairs)
    print(f"Distinct views: {n_views} of {len(pairs)} pairs (want >= {args.min_views})")

    ok = True
    if n_views < args.min_views:
        ok = False
        print("PROBLEM: the rig hardly moved during capture, so these pairs are "
              "copies of the same view. Slowly turn the rig between captures: "
              "near things (0.5 m) and far things (3 m+), left, right, up, down.")
    if not stable:
        if not args.accept_unstable:
            ok = False
        print(("WARNING (accepted: --accept-unstable)" if args.accept_unstable
               else "PROBLEM") + ": result is UNSTABLE -- the scene does not pin down the camera "
              "geometry. Point the rig at a cluttered, textured area (bookshelf, "
              "posters, plants, objects at several distances) and pan it to new "
              "views between captures; avoid plain walls and doors.")
    if T[0, 0] > 0 or (dx > 0).mean() < 0.7:
        ok = False
        print("PROBLEM: LEFT/RIGHT look swapped -- fix rig_devices.py (or the plugs) "
              "and run again.")
    if dy.mean() > 1.0:
        ok = False
        print("PROBLEM: vertical error still high -- scene too flat/dark, or "
              "the cameras moved during capture.")
    if abs(T[2, 0]) > 0.15 * np.linalg.norm(T):
        print("NOTE: one camera sits well in front of the other -- mount both "
              "lenses in one plane for best results.")

    if args.dry_run or not ok:
        print("\nNot writing" + (" (--dry-run)." if args.dry_run else
                                 " because of the problem(s) above."))
        return

    os.makedirs("archive", exist_ok=True)
    backup = os.path.join("archive", time.strftime("stereo_calibration_%Y%m%dT%H%M%S.npz"))
    shutil.copy2(CALIB, backup)
    E_ = np.cross(np.eye(3), T.ravel()) @ R   # E = [T]x R, metric scale
    F_ = np.linalg.inv(KR_new).T @ E_ @ np.linalg.inv(KL)
    np.savez(CALIB,
             mtxL=calib["mtxL"], distL=calib["distL"], mtxR=calib["mtxR"], distR=calib["distR"],
             MLS=KL, dLS=DL, MRS=KR_new, dRS=DR, R=R, T=T, E=E_, F=F_,
             RL=RL, RR=RR, PL=PL, PR=PR, Q=Q,
             Left_Map1=lmap[0], Left_Map2=lmap[1],
             Right_Map1=rmap[0], Right_Map2=rmap[1],
             image_size=np.array(size), method=np.array(f"selfcal_{args.solver}"),
             right_focal_scale=np.float64(s),
             rect_vertical_err_px=np.float64(dy.mean()),
             baseline_tape_cm=np.float64(args.baseline_cm))
    print(f"\nPrevious calibration backed up to {backup}")
    print(f"Saved {CALIB}. Next: python3 depth_correction.py measure --true <m> at "
          f"3+ distances, then fit.")


if __name__ == "__main__":
    main()
