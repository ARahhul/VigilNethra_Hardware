#!/usr/bin/env python3
"""Single source of truth for stereo matching + depth conversion.

WHY THIS MODULE EXISTS
    The StereoBM configuration was previously duplicated across
    disparity_test.py, reanalyze_depth.py and stereobm_sweep.py. They drifted:
    the tuning tools kept the old pre-filter settings while the pipeline moved
    on, so you could tune with one configuration and then run with a different
    one -- the tools were quietly lying about what the pipeline does. Anything
    that computes disparity or converts it to depth imports from here instead.

DEPLOYMENT NOTE
    README deploys the scripts flat into the Pi's home directory
    (scp pipeline/*.py diagnostics/*.py vie@pi:~/), so a plain
    `import stereo_params` resolves there. When running from the repo layout
    instead, diagnostics/ needs pipeline/ on sys.path -- use add_to_path()
    below, which handles both cases.
"""
import os
import sys

import cv2
import numpy as np

# --- matcher configuration (tuned via stereobm_sweep.py) ---
# Raised 96 -> 128 after widening the baseline to ~73.6cm (was ~9.7cm) for
# longer-range depth. numDisparities sets the NEAR limit, not the far one:
#     closest resolvable distance = focal_px * baseline / numDisparities
# At the old 96 with the new baseline that floor was 3.06m, so anything
# nearer had a true disparity StereoBM could not search far enough to find
# and it returned near-empty/spurious matches. 128 -> floor ~2.29m. The far
# end is unaffected by this setting (15m is ~19.6px, always searchable).
#
# HARD UPPER BOUND: keep numDisparities < 176 at 352px width.
# StereoBM cannot compute disparity in the leftmost numDisparities columns
# (there is nothing to search into), so the valid region is x >= that value.
# 256 was tried and REVERTED: it put the frame CENTRE (x=176) inside the
# dead zone, so every centred-ROI sample came back empty no matter what was
# in front of the rig -- a structural zero, not a scene problem. 176 is the
# frame centre; going past it breaks the default centred ROI entirely.
NUM_DISPARITIES = 128   # must be divisible by 16, and < 176 (see above)
BLOCK_SIZE = 9         # must be odd

# Post-filter defaults. Plain StereoBM accepts ambiguous matches and emits
# isolated speckle, which leaks straight into the depth median; these reject
# it at no measurable RAM cost.
PRE_FILTER_CAP = 63
TEXTURE_THRESHOLD = 10    # reject flat regions that cannot be matched
UNIQUENESS_RATIO = 10     # reject matches not clearly better than runner-up
SPECKLE_WINDOW_SIZE = 100  # remove small isolated disparity islands
SPECKLE_RANGE = 32
DISP12_MAX_DIFF = 1       # left-right consistency check

# WLS (ximgproc) defaults -- opt-in, costs ~7MB peak RAM
WLS_LAMBDA = 8000.0
WLS_SIGMA = 1.5

# --- SGBM (semi-global matching) ---
# StereoBM matches each block independently, which is what produces the
# rig's ~10% gross "2x too far" failures on repetitive/weak texture. SGBM
# adds smoothness costs along 3 (MODE_SGBM_3WAY) scan directions, which
# rejects most of those ambiguous matches and gives better sub-pixel
# disparity. 3WAY is chosen over full 8-path SGBM because it needs a
# fraction of the memory (the Pi Zero 2 W has ~420MB) at near-equal quality.
MATCHER = "bm"            # "bm" (fast) or "sgbm" (more accurate, slower)
SGBM_BLOCK_SIZE = 5       # SGBM works best with smaller blocks than BM
SGBM_UNIQUENESS_RATIO = 10
SGBM_P1_PER_PX = 8        # P1 = 8*cn*block^2  (OpenCV-recommended scaling)
SGBM_P2_PER_PX = 32       # P2 = 32*cn*block^2 (must be > P1)

# numDisparities was tuned at 352px wide. When the calibration resolution
# changes, the same physical near-limit needs proportionally more disparity
# levels, still capped below half the width (see HARD UPPER BOUND above).
REFERENCE_WIDTH = 352


def calib_size(calib):
    """(width, height) of the pictures a calibration belongs to. Webcam frames
    of any other size do not fit its rectification maps."""
    h, w = calib["Left_Map1"].shape[:2]
    return w, h


def num_disparities_for_width(width):
    """NUM_DISPARITIES scaled to `width`, multiple of 16, < width/2."""
    if not width or width == REFERENCE_WIDTH:
        return NUM_DISPARITIES
    n = int(round(NUM_DISPARITIES * width / REFERENCE_WIDTH / 16.0)) * 16
    cap = ((width // 2) - 1) // 16 * 16
    return max(16, min(n, cap))


def add_to_path():
    """Make this module importable from diagnostics/ in the repo layout.

    Call before `import stereo_params` from a script that may live in a
    sibling directory. No-op when everything is already flat (the Pi).
    """
    here = os.path.dirname(os.path.abspath(__file__))
    for candidate in (here, os.path.join(here, os.pardir, "pipeline")):
        if os.path.exists(os.path.join(candidate, "stereo_params.py")):
            if candidate not in sys.path:
                sys.path.insert(0, candidate)
            return


def make_matcher(block_size=None, filtered=True, algo=None, width=None, **overrides):
    """Build a stereo matcher with the project's tuned post-filters.

    algo: "bm" (StereoBM, default MATCHER) or "sgbm" (StereoSGBM 3-way).
    width: frame width, so numDisparities scales with the calibration
        resolution (see num_disparities_for_width). None = tuned 352px value.
    filtered=False gives plain block matching (the pre-post-filter behaviour),
    for A/B comparison. Individual settings can be overridden by name, which is
    what stereobm_sweep.py uses to explore the parameter space.
    """
    algo = (algo or MATCHER).lower()
    num_disp = overrides.get("numDisparities", num_disparities_for_width(width))

    if algo == "sgbm":
        bs = block_size or SGBM_BLOCK_SIZE
        return cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=num_disp,
            blockSize=bs,
            P1=overrides.get("P1", SGBM_P1_PER_PX * bs * bs),
            P2=overrides.get("P2", SGBM_P2_PER_PX * bs * bs),
            disp12MaxDiff=overrides.get("disp12MaxDiff", DISP12_MAX_DIFF),
            preFilterCap=overrides.get("preFilterCap", PRE_FILTER_CAP),
            uniquenessRatio=overrides.get("uniquenessRatio", SGBM_UNIQUENESS_RATIO),
            speckleWindowSize=overrides.get("speckleWindowSize", SPECKLE_WINDOW_SIZE),
            speckleRange=overrides.get("speckleRange", SPECKLE_RANGE),
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    if algo != "bm":
        raise ValueError(f"unknown matcher {algo!r} (use 'bm' or 'sgbm')")

    stereo = cv2.StereoBM_create(
        numDisparities=num_disp,
        blockSize=block_size or BLOCK_SIZE)
    if not filtered:
        return stereo
    stereo.setPreFilterCap(overrides.get("preFilterCap", PRE_FILTER_CAP))
    stereo.setTextureThreshold(overrides.get("textureThreshold", TEXTURE_THRESHOLD))
    stereo.setUniquenessRatio(overrides.get("uniquenessRatio", UNIQUENESS_RATIO))
    stereo.setSpeckleWindowSize(overrides.get("speckleWindowSize", SPECKLE_WINDOW_SIZE))
    stereo.setSpeckleRange(overrides.get("speckleRange", SPECKLE_RANGE))
    stereo.setDisp12MaxDiff(overrides.get("disp12MaxDiff", DISP12_MAX_DIFF))
    return stereo


def compute_disparity(gray_l, gray_r, stereo=None, use_wls=False):
    """Disparity in float32 pixels (StereoBM's int16 1/16-px units, rescaled).

    use_wls adds ximgproc's edge-aware filter via a left+right matcher pair:
    it fills holes and preserves object edges, the biggest quality lever
    available without changing hardware. Costs ~7MB and roughly doubles
    compute, hence opt-in. Falls back to plain output if ximgproc is missing.
    """
    if stereo is None:
        stereo = make_matcher()

    if use_wls and hasattr(cv2, "ximgproc"):
        right_matcher = cv2.ximgproc.createRightMatcher(stereo)
        disp_l = stereo.compute(gray_l, gray_r)
        disp_r = right_matcher.compute(gray_r, gray_l)
        wls = cv2.ximgproc.createDisparityWLSFilter(stereo)
        wls.setLambda(WLS_LAMBDA)
        wls.setSigmaColor(WLS_SIGMA)
        raw = wls.filter(disp_l, gray_l, disparity_map_right=disp_r)
    else:
        if use_wls:
            print("WARNING: cv2.ximgproc unavailable -- install opencv-contrib "
                  "to use WLS. Falling back to plain StereoBM.")
        raw = stereo.compute(gray_l, gray_r)

    return raw.astype(np.float32) / 16.0


class CameraOrientationError(RuntimeError):
    """Raised when the L/R feeds look physically swapped."""


def verify_orientation(gray_l, gray_r, stereo=None, min_ratio=2.0, raise_on_fail=True):
    """Fail fast if the LEFT/RIGHT camera feeds are swapped.

    WHY THIS EXISTS
        LEFT_DEV/RIGHT_DEV are keyed to physical USB hub ports. Re-plugging
        the cameras into each other's port, or remounting them on opposite
        sides of the rig, swaps them without changing a single path -- and
        nothing errors. StereoBM searches for positive disparity only, so
        with the feeds swapped every true correspondence sits at negative
        disparity: the matcher finds almost nothing real and reports medians
        built from spurious matches. That failure cost an entire debugging
        session once (four runs of one static scene gave 379/435/441/694cm)
        because the output looks like bad depth, not like a wiring fault.

        The tell is cheap to compute: feed the pair in both orders and
        compare valid-pixel counts. Correct order wins decisively; swapped
        order loses by a large factor. Measured on the real fault: 0.26%
        valid as configured vs 3.19% swapped, a 12x difference.

    Returns (ok, n_configured, n_swapped). Costs ~2 matcher passes, run once
    per session at startup rather than per frame.
    """
    if stereo is None:
        stereo = make_matcher()
    n_cfg = int((stereo.compute(gray_l, gray_r) > 0).sum())
    n_swp = int((stereo.compute(gray_r, gray_l) > 0).sum())

    # Only meaningful if the swapped order is decisively better AND there is
    # enough signal to judge. A near-empty scene (lens capped, dark room)
    # produces two small numbers whose ratio is noise, not evidence.
    ok = not (n_swp > n_cfg * min_ratio and n_swp > 200)
    if not ok and raise_on_fail:
        raise CameraOrientationError(
            f"LEFT/RIGHT cameras appear SWAPPED: the configured order gives "
            f"{n_cfg} valid disparity pixels, the swapped order gives {n_swp} "
            f"({n_swp/max(n_cfg,1):.1f}x more).\n"
            f"Depth output would be unusable. Check that LEFT_DEV is the "
            f"physically LEFT camera -- see diagnostics/lr_identify.py -- or "
            f"swap LEFT_DEV/RIGHT_DEV if the cameras were remounted.")
    return ok, n_cfg, n_swp


class PairGeometryError(RuntimeError):
    """Raised when the live camera pair no longer matches the calibration."""


def check_pair_geometry(gray_l, gray_r, max_vertical_px=2.0, min_matches=15):
    """Feature-based check that the RECTIFIED pair matches the calibration.

    WHY THIS EXISTS (on top of verify_orientation)
        verify_orientation compares matcher valid-pixel counts, which is
        weak on low-texture scenes: on 2026-12-10 the cameras were re-plugged
        into each other's hub ports and it passed (4289 vs 3136 px) while
        every real correspondence sat at NEGATIVE disparity. Matching ORB
        features directly measures the two things that matter:
          * sign of the horizontal shift: xL - xR must be > 0 for a correctly
            ordered pair (negative => LEFT/RIGHT swapped);
          * vertical offset after rectification: should be < ~1-2px. Large
            values mean a camera moved since calibration, and block matching
            then silently finds wrong or no correspondences.

    Returns a dict: n (inlier matches), dx_median, dy_median, dy_abs_mean,
    swapped (bool), misaligned (bool), conclusive (bool -- enough matches).
    """
    orb = cv2.ORB_create(3000)
    kl, dl = orb.detectAndCompute(gray_l, None)
    kr, dr = orb.detectAndCompute(gray_r, None)
    out = dict(n=0, dx_median=float("nan"), dy_median=float("nan"),
               dy_abs_mean=float("nan"), swapped=False, misaligned=False,
               conclusive=False)
    if dl is None or dr is None or len(kl) < min_matches or len(kr) < min_matches:
        return out
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(dl, dr)
    if len(matches) < min_matches:
        return out
    pl = np.float32([kl[m.queryIdx].pt for m in matches])
    pr = np.float32([kr[m.trainIdx].pt for m in matches])
    # Geometric outlier rejection that does NOT assume rectification is good
    # (a fundamental-matrix RANSAC), so a badly misaligned pair is measured
    # rather than filtered away.
    _, mask = cv2.findFundamentalMat(pl, pr, cv2.FM_RANSAC, 1.5, 0.99)
    if mask is None:
        return out
    keep = mask.ravel() == 1
    if keep.sum() < min_matches:
        return out
    d = pl[keep] - pr[keep]
    out.update(n=int(keep.sum()),
               dx_median=float(np.median(d[:, 0])),
               dy_median=float(np.median(d[:, 1])),
               dy_abs_mean=float(np.mean(np.abs(d[:, 1]))),
               conclusive=True)
    out["swapped"] = (d[:, 0] < 0).mean() > 0.7
    out["misaligned"] = abs(out["dy_median"]) > max_vertical_px
    return out


def robust_combine(values, k=3.0):
    """Combine per-frame depth medians: (value, spread_m, n_used) or (None,..).

    Median of the frame medians after rejecting frames more than k robust
    standard deviations (1.4826*MAD) away. This is what removes the rig's
    occasional ~2x-too-far single-frame failures from the logged value
    instead of merely flagging them afterwards, and averaging N frames cuts
    random matcher noise by roughly sqrt(N).
    """
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if v.size == 0:
        return None, None, 0
    med = float(np.median(v))
    sigma = 1.4826 * float(np.median(np.abs(v - med)))
    if sigma > 0 and v.size >= 3:
        v = v[np.abs(v - med) <= k * sigma]
    med = float(np.median(v))
    spread = 1.4826 * float(np.median(np.abs(v - med))) if v.size >= 2 else 0.0
    return med, spread, int(v.size)


def calib_fingerprint(path):
    """Short SHA-256 of the calibration file -- ties corrections to it."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


CORRECTION_FILE = "depth_correction.json"


def load_correction(calib_path, matcher, path=CORRECTION_FILE):
    """The fitted known-distance correction for THIS calibration + matcher.

    Returns dict(a, b, ...) or None. A correction is only valid for the
    exact calibration it was measured against (see depth_correction.py), so
    a fingerprint mismatch returns None with a warning instead of silently
    applying a stale fit to a re-calibrated or re-mounted rig -- which was
    the original objection to any fixed fudge factor here.
    """
    import json
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    fp = calib_fingerprint(calib_path)
    if data.get("calib_fingerprint") != fp:
        print(f"NOTE: {path} was fitted for a different calibration "
              f"({data.get('calib_fingerprint')} vs {fp}) -- NOT applied. "
              f"Re-run depth_correction.py.")
        return None
    fit = data.get("fits", {}).get(matcher)
    if fit is None:
        print(f"NOTE: {path} has no fit for matcher {matcher!r} -- not applied.")
    return fit


def apply_correction(depth_m, fit):
    """Apply 1/Z_true = a/Z_meas + b (a disparity scale + offset model)."""
    if depth_m is None or fit is None:
        return depth_m
    inv = fit["a"] / depth_m + fit["b"]
    return float(1.0 / inv) if inv > 0 else None


def depth_from_disparity(disp, Q):
    """Metric depth from disparity, without building a point cloud.

    reprojectImageTo3D would allocate a full H*W*3 float32 array just to read
    its Z channel. For a rectified pair the same value is one expression:
        Z = Q[2,3] / (Q[3,2]*disp + Q[3,3])
    The sign of Z depends on T's sign convention from stereoCalibrate and is
    unrelated to baseline magnitude, so the magnitude is taken. Invalid pixels
    (disp <= 0) are zeroed rather than left as inf/nan.

    KNOWN SYSTEMATIC OFFSET: readings run ~10% LOW on this rig. Measured
    against a 260cm target, three reproducible runs gave 241.5 / 232.6 /
    232.5cm (-7 to -11%, always the same direction -- a bias, not noise).
    The cause is mechanical, not arithmetic: Stage 3 measured 2.10px mean
    vertical offset after rectification (measure_vertical_offset.py), and
    residual epipolar misalignment degrades block matching toward slightly
    wrong disparities. Fixing it means a more precisely parallel/coplanar
    camera mount and a re-calibration; deliberately NOT corrected here with
    a fudge factor, since a scale constant would hide the real cause and
    would not transfer to a re-mounted rig.

    Any residual bias AFTER a good re-calibration is handled separately and
    explicitly by depth_correction.py: it is measured against known
    distances, stored with the calibration's fingerprint, and refused
    (load_correction) if the calibration changes. This function stays raw.
    """
    denom = Q[3, 2] * disp + Q[3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = Q[2, 3] / denom
    depth = np.abs(depth)
    depth[disp <= 0] = 0.0
    return depth.astype(np.float32)


def sample_roi_depth(depth, disp, y0f, y1f, x0f, x1f, max_depth_m=10.0):
    """Valid depth samples inside a fractional ROI, outliers rejected.

    Near-zero disparity can produce huge Z values even where disp > 0, so
    anything beyond max_depth_m is discarded as nonphysical for this rig.
    """
    h, w = depth.shape
    y0, y1 = int(h * y0f), int(h * y1f)
    x0, x1 = int(w * x0f), int(w * x1f)
    mask = (disp > 0)[y0:y1, x0:x1]
    vals = depth[y0:y1, x0:x1][mask]
    return vals[(vals > 0) & (vals < max_depth_m)]


def centered_roi(frac):
    """Fractional bounds of a centred ROI covering `frac` of each dimension."""
    half = frac / 2.0
    return (0.5 - half, 0.5 + half, 0.5 - half, 0.5 + half)
