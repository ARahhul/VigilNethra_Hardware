#!/usr/bin/env python3
"""Depth of what is straight ahead, computed the same way everywhere.

One class, DepthEngine, used by export_incident.py (recordings),
depth_view.py (live snapshot) and depth_correction.py (tape checks), so the
accuracy measured with a tape is the accuracy a recording gets.

HOW IT IMPROVES ON THE FIRST VERSION
  * Works at the capture size (640x480). The calibration may be 352x288: its
    rectification maps are evaluated on a finer grid, so one pixel of matching
    error costs about 45% less depth error than at 352 wide.
  * Uses SGBM, but only on the strip around the centre box that is actually
    read out, which keeps it affordable on a Pi Zero 2 W.
  * Says "no reading" instead of guessing. A reading is refused when the
    surface has no texture, too few pixels matched, the box holds several
    distances at once, or the object is nearer than the rig can measure.
"""
import os

import cv2
import numpy as np

import mode_map
import stereo_params as sp

METHOD = "sgbm_band"          # name under which depth_correction.py stores fits
ROI_FRAC = 0.15               # centre box, fraction of each dimension
MARGIN_PX = 40                # context around the box, so the matcher settles
TEXTURE_MIN = 4.0             # mean |horizontal gradient| needed to trust a match
MIN_VALID_FRAC = 0.25         # of the box
CLUSTER_TOL = 0.12            # readings within +-12% of the median agree
MIN_AGREE_FRAC = 0.55
MAX_ROW_OFFSET = 2.0          # px at the calibration size; more = a camera moved
NEAR_LIMIT_GUARD_PX = 6       # this close to the search limit = probably nearer


class DepthEngine:
    def __init__(self, calib_path="stereo_calibration.npz", size=(640, 480),
                 mode_map_path=None, correction=True):
        """size: (width, height) of the frames that will be passed in.
        mode_map.json and depth_correction.json are looked up next to the
        calibration file, whatever folder the program was started from."""
        c = np.load(calib_path)
        folder = os.path.dirname(os.path.abspath(calib_path))
        mode_map_path = mode_map_path or os.path.join(folder, mode_map.MODE_MAP_FILE)
        self.Q = c["Q"]
        ch, cw = c["Left_Map1"].shape[:2]
        self.calib_size, self.size = (cw, ch), tuple(size)
        maps = [mode_map._float_maps(c[f"{s}_Map1"], c[f"{s}_Map2"]) for s in ("Left", "Right")]
        self.scale = 1.0
        if self.size != self.calib_size:
            mm = mode_map.load_mode_map(mode_map_path, self.calib_size)
            if mm is None or tuple(mm["capture_size"]) != self.size:
                raise ValueError(
                    f"the calibration is {cw}x{ch} and the frames are {size[0]}x{size[1]}, "
                    f"but there is no usable {mode_map_path} linking them. Run "
                    f"`python3 mode_map.py measure`, or calibrate at {size[0]}x{size[1]}.")
            self.scale = self.size[0] / cw
            maps = [self._finer(*m, np.asarray(mm[side]["affine"]))
                    for m, side in zip(maps, ("left", "right"))]
        self.h, self.w = maps[0][0].shape
        self.num_disp = sp.num_disparities_for_width(self.w)
        self._band(maps)
        self.matcher = sp.make_matcher(algo="sgbm", width=self.w)
        self._full = maps
        self.fit = sp.load_correction(calib_path, METHOD, os.path.join(
            folder, sp.CORRECTION_FILE)) if correction else None
        self.near_limit_m = self._depth(np.float32([self.num_disp - NEAR_LIMIT_GUARD_PX]))[0]

    def _finer(self, mx, my, affine):
        """The same rectified view on a grid `scale` times finer, reading from
        capture-size frames. Pixel CENTRES are what line up, hence the 0.5s."""
        s, (cw, ch) = self.scale, self.calib_size
        w, h = int(round(cw * s)), int(round(ch * s))
        u, v = np.meshgrid((np.arange(w) + 0.5) / s - 0.5, (np.arange(h) + 0.5) / s - 0.5)
        u, v = u.astype(np.float32), v.astype(np.float32)
        x = cv2.remap(mx, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        y = cv2.remap(my, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        A = affine
        return ((A[0, 0] * x + A[0, 1] * y + A[0, 2]).astype(np.float32),
                (A[1, 0] * x + A[1, 1] * y + A[1, 2]).astype(np.float32))

    def _band(self, maps):
        """Crop the maps to the centre box plus what the matcher needs."""
        y0f, y1f, x0f, x1f = sp.centered_roi(ROI_FRAC)
        x0, x1 = int(self.w * x0f), int(self.w * x1f)
        y0, y1 = int(self.h * y0f), int(self.h * y1f)
        X0 = max(0, x0 - self.num_disp - 8)      # leftmost num_disp columns have no result
        X1, Y0, Y1 = min(self.w, x1 + MARGIN_PX), max(0, y0 - MARGIN_PX), min(self.h, y1 + MARGIN_PX)
        self.maps = [cv2.convertMaps(mx[Y0:Y1, X0:X1].copy(), my[Y0:Y1, X0:X1].copy(), cv2.CV_16SC2)
                     for mx, my in maps]
        self.box = (y0 - Y0, y1 - Y0, x0 - X0, x1 - X0)

    def _depth(self, disp_px):
        """Metres from disparity measured on the finer grid."""
        return sp.depth_from_disparity(np.asarray(disp_px, np.float32) / self.scale, self.Q)

    def rectify_full(self, gray_l, gray_r):
        """Whole rectified pair (for alignment checks and pictures)."""
        return tuple(cv2.remap(g, m[0], m[1], cv2.INTER_LINEAR)
                     for g, m in zip((gray_l, gray_r), self._full))

    @staticmethod
    def texture(gray):
        """Mean horizontal gradient around each pixel. Flat surfaces have
        nothing to match, and SGBM fills them with invented depth."""
        g = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) / 4.0
        return cv2.blur(g, (15, 15))

    def judge(self, disp, tex):
        """(depth or None, reason, valid fraction) for one box of disparities."""
        usable = (disp > 0) & (tex >= TEXTURE_MIN)
        if (tex >= TEXTURE_MIN).mean() < MIN_VALID_FRAC:
            return None, "no texture", float(usable.mean())
        frac = float(usable.mean())
        if frac < MIN_VALID_FRAC:
            return None, "too few matches", frac
        d = disp[usable]
        med = float(np.median(d))
        if med >= self.num_disp - NEAR_LIMIT_GUARD_PX:
            return None, "too near", frac
        agree = np.abs(d - med) <= CLUSTER_TOL * med
        if agree.mean() < MIN_AGREE_FRAC:
            return None, "mixed distances", frac
        z = float(self._depth(np.float32([np.median(d[agree])]))[0])
        if self.fit:
            z = sp.apply_correction(z, self.fit)
        if z is None or not np.isfinite(z) or not 0 < z < 10:
            return None, "out of range", frac
        return float(z), "ok", frac

    def measure(self, gray_l, gray_r):
        """Distance to what fills the centre box, from one grey pair."""
        l, r = (cv2.remap(g, m[0], m[1], cv2.INTER_LINEAR)
                for g, m in zip((gray_l, gray_r), self.maps))
        disp = sp.compute_disparity(l, r, stereo=self.matcher)
        y0, y1, x0, x1 = self.box
        return self.judge(disp[y0:y1, x0:x1], self.texture(l)[y0:y1, x0:x1])

    # -------------------------------------------------------- alignment
    @staticmethod
    def _row_support(l, r, div, offsets):
        """Share of the picture that matches when the right one is shifted
        down by each of `offsets` (pixels of the 1/div-size picture)."""
        if div > 1:
            l, r = (cv2.resize(g, None, fx=1 / div, fy=1 / div, interpolation=cv2.INTER_AREA)
                    for g in (l, r))
        nd = max(16, int(np.ceil(l.shape[1] * 0.375 / 16)) * 16)
        bm = cv2.StereoBM_create(nd, 11)
        bm.setTextureThreshold(10)
        bm.setUniquenessRatio(12)
        bm.setDisp12MaxDiff(1)
        bm.setSpeckleWindowSize(40)
        bm.setSpeckleRange(1)
        size = (r.shape[1], r.shape[0])
        out = []
        for o in offsets:
            m = np.float32([[1, 0, 0], [0, 1, o]])
            moved = cv2.warpAffine(r, m, size, borderMode=cv2.BORDER_REPLICATE)
            out.append(float((bm.compute(l, moved)[:, nd:] > 0).mean()))
        return np.array(out)

    def _best_rows(self, gray_l, gray_r):
        """(row offset in px or None when no offset fits, support, textured?)"""
        l, r = self.rectify_full(gray_l, gray_r)
        coarse = np.arange(-32, 33)
        c = self._row_support(l, r, 4, coarse)
        k = int(c.argmax())
        rest = c[np.abs(coarse - coarse[k]) > 4]
        textured = min(float((self.texture(g) >= TEXTURE_MIN).mean()) for g in (l, r)) > 0.2
        if c[k] < 0.08 or c[k] < 1.8 * rest.max() or c[k] < 4 * np.median(rest):
            return None, float(c[k]), textured
        fine = 2 * coarse[k] + np.arange(-3, 3.01, 0.5)
        f = self._row_support(l, r, 2, fine)
        w = np.clip(f - 0.7 * f.max(), 0, None)
        return -2.0 * float((w * fine).sum() / w.sum()), float(c[k]), textured

    def check_alignment(self, gray_l, gray_r):
        """Do the webcams still sit the way they were calibrated?

        dict(status, row_offset_px, support), status being
          "ok"       both pictures match on the same rows
          "moved"    they match on other rows, or not at all although both
                     show plenty of detail
          "swapped"  they match only with left and right exchanged
          "unknown"  too little detail to tell

        A webcam turned purely SIDEWAYS is not noticed: the rows still match. On
        this rig (10.3 cm) one degree turns 0.51 m into 0.46 or 0.56 m, and it
        gets worse with distance. So fix both webcams firmly, and check with a
        tape after any knock (depth_correction.py measure).

        Whole pictures are compared at many row offsets. Matching single
        features was not reliable here: with a plant at 0.5 m it gave offsets
        of 0.2 to 3.6 px on an aligned rig, and could not tell when a webcam
        had been knocked 13 degrees (2026-12-22)."""
        off, sup, textured = self._best_rows(gray_l, gray_r)
        out = dict(status="unknown", row_offset_px=None if off is None else round(off, 1),
                   support=round(sup, 3))
        if off is not None:
            out["status"] = "ok" if abs(off) <= MAX_ROW_OFFSET * self.scale else "moved"
        if out["status"] != "ok" and textured:
            off2, sup2, _ = self._best_rows(gray_r, gray_l)
            if off2 is not None and abs(off2) <= MAX_ROW_OFFSET * self.scale and sup2 > 1.5 * sup:
                out["status"] = "swapped"
            else:
                out["status"] = "moved"
        return out


def calib_path_default():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "stereo_calibration.npz")
