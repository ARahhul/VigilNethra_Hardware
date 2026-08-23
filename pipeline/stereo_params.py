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
NUM_DISPARITIES = 96   # must be divisible by 16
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


def make_matcher(block_size=BLOCK_SIZE, filtered=True, **overrides):
    """Build a StereoBM matcher with the project's tuned post-filters.

    filtered=False gives plain block matching (the pre-post-filter behaviour),
    for A/B comparison. Individual settings can be overridden by name, which is
    what stereobm_sweep.py uses to explore the parameter space.
    """
    stereo = cv2.StereoBM_create(
        numDisparities=overrides.get("numDisparities", NUM_DISPARITIES),
        blockSize=block_size)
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


def depth_from_disparity(disp, Q):
    """Metric depth from disparity, without building a point cloud.

    reprojectImageTo3D would allocate a full H*W*3 float32 array just to read
    its Z channel. For a rectified pair the same value is one expression:
        Z = Q[2,3] / (Q[3,2]*disp + Q[3,3])
    The sign of Z depends on T's sign convention from stereoCalibrate and is
    unrelated to baseline magnitude, so the magnitude is taken. Invalid pixels
    (disp <= 0) are zeroed rather than left as inf/nan.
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
