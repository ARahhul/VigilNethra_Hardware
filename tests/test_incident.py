#!/usr/bin/env python3
"""Tests for the recording -> upload files step, with made-up recordings whose
right answers are known. Runs on the Pi and on a PC:

    python3 test_incident.py

Set VIGILNETHRA_SITE to the website's folder to also read the made-up log
with the website's own code.
"""
import csv
import json
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

import export_incident as ex
from depth_engine import DepthEngine

T0 = 5000.0                    # the monotonic clock starts nowhere near zero
F640, B = 640.0, 0.103         # made-up lens (pixels at 640 wide) and spacing (m)
SITE = os.environ.get("VIGILNETHRA_SITE", "")


def texture(seed=1, w=1400, h=480):
    rng = np.random.default_rng(seed)
    big = sum(cv2.resize(rng.integers(0, 256, (h // k, w // k), np.uint8), (w, h),
                         interpolation=cv2.INTER_CUBIC).astype(np.float32) for k in (3, 7, 17))
    return np.uint8(np.clip(big / 3, 0, 255))


TEX = texture()


def view(z, plain=False):
    """What both webcams see of a flat, detailed board z metres away."""
    d = F640 * B / z
    tex = np.full_like(TEX, 128) if plain else TEX
    def cut(shift):
        m = np.float32([[1, 0, -380 - shift], [0, 1, 0]])
        return cv2.warpAffine(tex, m, (640, 480), flags=cv2.INTER_CUBIC)
    return cut(-d / 2), cut(d / 2)       # the right camera sees it further left


def write_calibration(folder, small=True):
    """Perfect, undistorted cameras, calibrated at 352x288 or at 640x480."""
    w, h = (352, 288) if small else (640, 480)
    sx, sy = 640 / w, 480 / h
    K = np.array([[F640 / sx, 0, 320 / sx - .5], [0, F640 / sy, 240 / sy - .5], [0, 0, 1]])
    f, c = F640 / sy, ((w - 1) / 2, (h - 1) / 2)
    P = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1]])
    m1, m2 = cv2.initUndistortRectifyMap(K, None, None, P, (w, h), cv2.CV_16SC2)
    Q = np.float64([[1, 0, 0, -c[0]], [0, 1, 0, -c[1]], [0, 0, 0, f], [0, 0, 1 / B, 0]])
    path = os.path.join(folder, "stereo_calibration.npz")
    np.savez(path, Left_Map1=m1, Left_Map2=m2, Right_Map1=m1, Right_Map2=m2, Q=Q)
    if small:
        A = [[sx, 0, .5 * sx - .5], [0, sy, .5 * sy - .5]]
        with open(os.path.join(folder, "mode_map.json"), "w") as fh:
            json.dump({"calib_size": [352, 288], "capture_size": [640, 480],
                       "left": {"affine": A}, "right": {"affine": A}}, fh)
    return path


def frame_times(seconds, seed=0, gap_at=None):
    """About 30 a second, unevenly, optionally with 0.7 s missing."""
    rng = np.random.default_rng(seed)
    t, out = T0, []
    while t < T0 + seconds:
        out.append(t)
        t += float(rng.choice([1 / 30, 1 / 30, 1 / 30, 2 / 30])) + float(rng.normal(0, .001))
        if gap_at is not None and t > T0 + gap_at:
            t, gap_at = t + 0.7, None
    return out


def write_camera(raw, name, times, picture):
    pos = 0
    with open(os.path.join(raw, f"{name}.mjpeg"), "wb") as f, \
            open(os.path.join(raw, f"{name}.csv"), "w", newline="") as g:
        w = csv.writer(g)
        w.writerow(["t", "offset", "size"])
        for t in times:
            data = cv2.imencode(".jpg", picture(t - T0), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
            f.write(data)
            w.writerow([f"{t:.6f}", pos, len(data)])
            pos += len(data)


def write_rows(raw, name, header, rows):
    with open(os.path.join(raw, name), "w", newline="") as g:
        w = csv.writer(g)
        w.writerow(header)
        w.writerows(rows)


def cv2_encoder(frames, picks, path, codec):
    """Stand-in where PyAV isn't installed (the PC)."""
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), ex.FPS, (640, 480))
    for i in picks:
        out.write(frames.image(i))
    out.release()


try:
    import av  # noqa: F401
except ImportError:
    ex._encode = cv2_encoder


class Timeline(unittest.TestCase):
    def test_real_time_whatever_the_camera_did(self):
        for seed, gap in ((1, None), (2, 3.0), (3, 0.1)):
            t = frame_times(9.3, seed, gap)
            picks = ex.timeline(t)
            self.assertLessEqual(abs(len(picks) / ex.FPS - (t[-1] - t[0])), 1 / ex.FPS + 1e-6)
            for k, i in enumerate(picks):
                now = t[0] + k / ex.FPS
                self.assertLessEqual(t[i], now + 1e-5)              # never from the future
                self.assertTrue(i + 1 == len(t) or t[i + 1] > now)  # and the latest there is

    def test_empty_and_single(self):
        self.assertEqual(ex.timeline([]), [])
        self.assertEqual(ex.timeline([T0]), [0])


class RawFiles(unittest.TestCase):
    def test_cut_short_by_power_loss(self):
        with tempfile.TemporaryDirectory() as raw:
            write_camera(raw, "left", frame_times(1), lambda t: TEX[:480, :640])
            whole = len(ex.Frames(raw, "left"))
            p = os.path.join(raw, "left.mjpeg")
            with open(p, "r+b") as f:
                f.truncate(os.path.getsize(p) - 10)
            with open(os.path.join(raw, "left.csv"), "a") as f:
                f.write("5001.2,123")
            self.assertEqual(len(ex.Frames(raw, "left")), whole - 1)

    def test_pairs_are_close_in_time(self):
        left = [0, .033, .066, .5]
        self.assertEqual(ex.match_pairs(left, [.014, .047, .08]), [(0, 0), (1, 1), (2, 2)])
        self.assertEqual(ex.match_pairs(left, []), [])


class Alignment(unittest.TestCase):
    def judge(self, text):
        names = {"o": ("ok", 0.5), "m": ("moved", None), "s": ("swapped", None), "u": ("unknown", None)}
        return ex.judge_alignment([(k, dict(status=names[c][0], row_offset_px=names[c][1]))
                                   for k, c in enumerate(text)])

    def test_verdicts(self):
        self.assertEqual(self.judge("ooooo"), ("ok", 0.5, None))
        self.assertEqual(self.judge("uuuuu"), ("unknown", None, None))
        self.assertEqual(self.judge("ummum")[0], "moved")
        self.assertEqual(self.judge("sssms")[0], "swapped")
        self.assertEqual(self.judge("oommm"), ("ok", 0.5, 2))      # knocked in the crash
        self.assertEqual(self.judge("oomoo"), ("ok", 0.5, None))   # a hand passing by
        self.assertEqual(self.judge("oouuu"), ("ok", 0.5, None))


class Depth(unittest.TestCase):
    def test_known_distances(self):
        for small in (True, False):
            with tempfile.TemporaryDirectory() as d:
                e = DepthEngine(write_calibration(d, small), (640, 480))
                for z in (0.4, 0.61, 1.0, 1.5, 2.0):
                    got, why, _ = e.measure(*view(z))
                    self.assertEqual(why, "ok", (small, z))
                    self.assertLess(abs(got - z) / z, 0.015, (small, z, got))

    def test_no_reading_rather_than_a_wrong_one(self):
        with tempfile.TemporaryDirectory() as d:
            e = DepthEngine(write_calibration(d), (640, 480))
            self.assertIsNone(e.measure(*view(1.0, plain=True))[0])
            self.assertIsNone(e.measure(*view(0.22))[0])           # nearer than it can see
            near, far = view(0.6), view(1.6)                       # two things side by side
            both = [np.hstack([a[:, :320], b[:, 320:]]) for a, b in zip(near, far)]
            self.assertIsNone(e.measure(*both)[0])

    def test_alignment(self):
        with tempfile.TemporaryDirectory() as d:
            e = DepthEngine(write_calibration(d), (640, 480))
            l, r = view(1.0)
            self.assertEqual(e.check_alignment(l, r)["status"], "ok")
            self.assertEqual(e.check_alignment(r, l)["status"], "swapped")
            low = np.roll(r, 12, axis=0)
            g = e.check_alignment(l, low)
            self.assertEqual(g["status"], "moved")
            self.assertAlmostEqual(abs(g["row_offset_px"]), 12 * e.h / 480, delta=1.5)
            self.assertEqual(e.check_alignment(*view(1.0, plain=True))["status"], "unknown")


class WholeExport(unittest.TestCase):
    """A 6 s drive toward a board: 1.5 m, then 0.8 m; the front switch and a
    3 g jolt at 4.0 s, when a white flash is also visible to the camera."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        root = cls.dir.name
        cls.calib = write_calibration(root)
        cls.folder = os.path.join(root, "20261222_100000_test")
        raw = os.path.join(cls.folder, "raw")
        os.makedirs(raw)
        far, near, white = view(1.5), view(0.8), np.full((480, 640), 255, np.uint8)

        def see(side):
            return lambda t: white if 4.0 <= t < 4.15 else (far if t < 2 else near)[side]
        cls.left_t = frame_times(6, seed=5, gap_at=1.0)
        write_camera(raw, "left", cls.left_t, see(0))
        write_camera(raw, "right", [t + .009 for t in cls.left_t], see(1))
        rng = np.random.default_rng(0)
        imu = []
        for k in range(-20, 620):
            t = k / 100
            jolt = 3.0 if 4.0 <= t < 4.03 else 0.0
            a = rng.normal(0, .01, 3) + [jolt, 0, 1]
            imu.append([f"{T0 + t:.6f}", *(f"{v:.5f}" for v in a), 0, 0, 0])
        write_rows(raw, "imu.csv", ["t", "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"], imu)
        with open(os.path.join(raw, "imu.csv"), "a") as f:
            f.write("5006.1,0.0")                                   # half a line
        write_rows(raw, "gps.csv", ["t", "lat", "lon", "speed_mps", "satellites"],
                   [[T0 + 1.5, 12.5, 77.5, 0.42, 6], [T0 + 2.5, 12.5, 77.5, "", 6]])
        write_rows(raw, "hits.csv", ["t", "switch"], [[T0 + 4.0, "front"], [T0 + 99, "back"]])
        with open(os.path.join(raw, "meta.json"), "w") as f:
            json.dump({"start_monotonic": T0 - .1, "start_epoch": 1.8e9, "sensors": {}}, f)
        cls.summary = ex.export(cls.folder, calib=cls.calib)
        cls.video = os.path.join(cls.folder, "20261222_100000_test_video.mp4")
        cls.log_path = os.path.join(cls.folder, "20261222_100000_test_sensor_log.json")
        with open(cls.log_path) as f:
            cls.log = json.load(f)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_video_is_real_time(self):
        n, fps = ex.frames_in(self.video)
        self.assertAlmostEqual(fps, 15, places=2)
        self.assertLessEqual(abs(n / fps - (self.left_t[-1] - self.left_t[0])), 1 / 15 + 1e-6)

    def test_flash_and_hit_agree(self):
        cap, k, flash = cv2.VideoCapture(self.video), 0, None
        while flash is None:
            ok, img = cap.read()
            self.assertTrue(ok, "no flash in the video")
            flash = k / 15 if img.mean() > 240 else None
            k += 1
        cap.release()
        hit = [s["t"] for s in self.log if "impact_switch" in s]
        self.assertEqual(len(hit), 1)                               # the one at 99 s is outside
        self.assertAlmostEqual(hit[0], 4.0, places=3)
        self.assertLess(abs(flash - hit[0]), 0.1)

    def test_log_units_and_order(self):
        t = [s["t"] for s in self.log]
        self.assertEqual(t, sorted(t))
        self.assertGreaterEqual(t[0], 0)
        self.assertLessEqual(t[-1], self.summary["duration_s"] + .01)
        still = [s for s in self.log if "imu_az" in s and s["t"] < 3.9]
        self.assertAlmostEqual(np.mean([s["imu_az"] for s in still]), 9.80665, delta=.01)
        gps = [s for s in self.log if "gps_lat" in s]
        self.assertEqual(gps[0]["gps_speed_mps"], 0.42)
        self.assertNotIn("gps_speed_mps", gps[1])                   # unknown, so not there
        self.assertFalse([s for s in self.log if None in s.values()])

    def test_depth_follows_the_scene(self):
        d = [(s["t"], s["depth_m"]) for s in self.log if "depth_m" in s]
        self.assertGreaterEqual(len(d), 7)
        for t, z in d:
            if 1.9 < t < 2.1 or 3.9 < t < 4.3:
                continue
            self.assertLess(abs(z - (1.5 if t < 2 else 0.8)) / z, .02, (t, z))
        self.assertFalse([t for t, _ in d if 4.0 <= t < 4.08])      # nothing to see in a flash

    def test_nothing_half_written_is_left(self):
        self.assertEqual(sorted(os.listdir(self.folder)),
                         sorted(["raw", os.path.basename(self.video), os.path.basename(self.log_path)]))
        self.assertFalse([f for f in os.listdir(os.path.join(self.folder, "raw")) if f.startswith("tmp")])

    @unittest.skipUnless(SITE, "VIGILNETHRA_SITE not set")
    def test_the_website_reads_it(self):
        sys.path.insert(0, SITE)
        from app.kinematics.sensor_log import detect_impact, load_sensor_log
        samples = load_sensor_log(self.log_path)
        self.assertEqual(len(samples), len(self.log))
        hit = detect_impact(samples)
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit.t, 4.0, delta=.05)
        self.assertAlmostEqual(hit.peak_g, 3.0, delta=.1)           # the whole bump, not |(3,0,1)| - 1


if __name__ == "__main__":
    unittest.main(verbosity=2)
