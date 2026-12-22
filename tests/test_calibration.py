#!/usr/bin/env python3
"""Checks of the calibration tools that need no hardware.

    python3 test_calibration.py        # about a minute on the Pi

A made-up pair of webcams, crooked like the real ones, looks at a made-up
checkerboard, so the right answer is known.
"""
import contextlib
import io
import json
import os
import tempfile
import time
import unittest
from argparse import Namespace

import cv2
import numpy as np

import calib_board as cb
import camera_io
import capture_calibration_pairs as cc
import depth_correction as dc
import pi_web
import run_stereo_calibration as rc

SIZE, SQUARE = (640, 480), 0.0242
ZERO = np.zeros(3)


def turned(side, up, roll=0.0):
    """side > 0 brings the right edge nearer, up > 0 the bottom edge farther."""
    y, p, r = np.radians([side, up, roll])
    return (np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
            @ np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
            @ np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]))


class Rig:
    KL = np.array([[632., 0, 327], [0, 632, 236], [0, 0, 1]])
    KR = np.array([[626., 0, 314], [0, 626, 244], [0, 0, 1]])
    DL, DR = np.array([.01, .03, 0, 0, 0]), np.array([.012, .025, 0, 0, 0])
    R = turned(5, 2.4, 7)
    T = (-R @ [.103, .003, .004]).reshape(3, 1)

    @classmethod
    def see(cls, board, R, t):
        """Where the board's points land in the left and the right picture."""
        X = board @ R.T + t
        return (cv2.projectPoints(X, ZERO, ZERO, cls.KL, cls.DL)[0][:, 0],
                cv2.projectPoints(X @ cls.R.T + cls.T.ravel(), ZERO, ZERO, cls.KR, cls.DR)[0][:, 0])


def look(dist, side=0., up=0., at=(320, 240), roll=0.):
    """The board's (R, t) with its middle dist m away, appearing at `at`."""
    R, grid = turned(side, up, roll), cb.grid(SQUARE)
    ray = np.array([(at[0] - 320) / 630, (at[1] - 240) / 630, 1.0])
    return R, ray * dist / np.linalg.norm(ray) - R @ grid.mean(0)


def visible(views):
    return all(v.min() > 8 and v[:, 0].max() < SIZE[0] - 8 and v[:, 1].max() < SIZE[1] - 8
               for v in views)


class Board(unittest.TestCase):
    def test_pose_signs(self):
        """From the left the right edge is farther; tipped back, the top is."""
        grid = cb.grid(SQUARE)
        for (side, up), (turn, tip) in {(-20, 0): (20, 0), (0, -20): (0, 20)}.items():
            p = cb.pose(Rig.see(grid, *look(.6, side, up))[0].astype(np.float32), SQUARE)
            self.assertAlmostEqual(p.turn, turn, delta=3)
            self.assertAlmostEqual(p.tip, tip, delta=3)
            self.assertAlmostEqual(p.dist, .6, delta=.02)

    def test_how_the_webcams_point(self):
        for d in (.45, 1.0):
            views = Rig.see(cb.grid(SQUARE), *look(d, 10, 5))
            side, up = cb.aim(*(cb.pose(v.astype(np.float32), SQUARE) for v in views))
            self.assertAlmostEqual(side, -5.0, delta=2)
            self.assertAlmostEqual(up, -2.4, delta=2)


class Guidance(unittest.TestCase):
    def follow(self, person, target=32, tries=2000):
        """person(what the page says) -> dist, side, up. Returns the guide."""
        g, rng = cc.Guide(SQUARE, target), np.random.default_rng(1)
        for _ in range(tries):
            if g.done():
                break
            d, side, up = person(g.say())
            views = Rig.see(cb.grid(SQUARE), *look(
                d * rng.uniform(.93, 1.07), side + rng.uniform(-6, 6), up + rng.uniform(-6, 6),
                (rng.uniform(220, 420), rng.uniform(160, 320))))
            if not visible(views):
                continue
            p = cb.pose(views[0].astype(np.float32), SQUARE)
            g.look()
            if cc.is_new(p, g.saved) and g.wants(p):
                g.add(p, views)
        return g

    @staticmethod
    def obeys(say):
        cm = [int(w) for w in say.split() if w.isdigit()]
        d = cm[0] / 100 if cm else .65
        return (d, -22 if "from the left" in say else 22 if "from the right" in say else 0,
                -20 if "back, or" in say else 20 if "forward, or" in say else 0)

    def test_following_it_gives_a_complete_set(self):
        g = self.follow(self.obeys)
        self.assertEqual(g.missing(), [])
        self.assertLessEqual(len(g.saved), 40)

    def test_more_of_the_same_is_refused(self):
        """Someone who stays on the right, whatever the page says."""
        g = self.follow(lambda say: (.65, 22, 0), tries=400)
        self.assertIn("views from the left", g.missing())
        self.assertLess(len(g.saved), 16)
        p = cb.pose(Rig.see(cb.grid(SQUARE), *look(.6, 25))[0].astype(np.float32), SQUARE)
        left = next(n for n in g.needs if n.name == "views from the left")
        self.assertTrue(left.wrong(p))
        self.assertIn("other side", left.hint(p))


class Solve(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """18 pairs, a screen bent by 1 mm, and one pair where the board moved."""
        rng, grid = np.random.default_rng(3), cb.grid(SQUARE)
        cls.grid, bent = grid, grid.astype(float)
        bent[:, 2] = .001 * (grid[:, 0] / grid[:, 0].max() * 2 - 1) ** 2
        cls.left, cls.right = [], []
        while len(cls.left) < 18:
            views = Rig.see(bent, *look(rng.uniform(.42, 1.1), rng.uniform(-30, 30),
                                        rng.uniform(-28, 28),
                                        (rng.uniform(140, 500), rng.uniform(110, 370)),
                                        rng.uniform(-6, 6)))
            if visible(views):
                for out, v in zip((cls.left, cls.right), views):
                    out.append((v + rng.normal(0, .1, v.shape)).astype(np.float32)
                               .reshape(-1, 1, 2))
        cls.right[7] = cls.right[7] + np.float32([4, 3])
        KL, DL, cls.bend = rc.lens_and_bend(grid, cls.left, SIZE, cb.COLS)
        KR, DR, _ = rc.lens_and_bend(grid, cls.right, SIZE, cb.COLS)
        board = grid.copy()
        board[:, 2] = cls.bend
        cls.ids = list(range(18))
        cls.s, cls.dropped = rc.drop_misfits(board, cls.ids, cls.left, cls.right, SIZE,
                                             (KL, DL, KR, DR))
        cls.unsure = rc.uncertainty(board, cls.s, cls.left, cls.right, SIZE)

    def test_the_pair_that_moved_is_left_out(self):
        self.assertIn(7, self.dropped)
        self.assertLessEqual(len(self.dropped), 3)

    def test_the_bent_screen_is_noticed(self):
        self.assertAlmostEqual(np.ptp(self.bend) * 1000, 1.0, delta=.4)

    def test_distances(self):
        truth = rc.Solution(0, Rig.KL, Rig.DL, Rig.KR, Rig.DR, Rig.R, Rig.T, None, None, None)
        for error, unsure in zip(rc.distance_change(truth, self.s, SIZE), self.unsure):
            self.assertLess(abs(error), .008)
            self.assertLess(unsure, .01)

    def test_rows_line_up(self):
        rows = rc.row_errors(self.s, rc.rectify(self.s, SIZE), self.left, self.right)
        self.assertLess(rows.mean(), .2)


class TapeCheck(unittest.TestCase):
    def fit(self, scale):
        """Tape distances measured `scale` times too long, plus small errors."""
        with tempfile.TemporaryDirectory() as d:
            old, dc.POINTS_FILE = dc.POINTS_FILE, os.path.join(d, "points.csv")
            try:
                dc.write_points([dict(calib_fingerprint="x", matcher=dc.METHOD, true_m=z,
                                      measured_m=z * scale * e) for z, e in
                                 zip((.5, .75, 1, 1.5, 2), (1.001, .998, 1.001, 1.003, .996))])
                with contextlib.redirect_stdout(io.StringIO()):
                    dc.cmd_fit(Namespace(calib=os.path.join(d, "c.npz")), "x")
                out = os.path.join(d, "depth_correction.json")
                if not os.path.exists(out):
                    return None
                with open(out) as f:
                    return json.load(f)["fits"][dc.METHOD]
            finally:
                dc.POINTS_FILE = old

    def test_a_wrong_square_size_is_corrected(self):
        self.assertAlmostEqual(self.fit(1.03)["a"], 1.03, delta=.006)

    def test_good_distances_are_left_alone(self):
        self.assertIsNone(self.fit(1.0))


class FakeCam:
    """Keeps at most two pictures waiting and drops the ones after them, like
    the real webcams."""

    def __init__(self, name, offset, every):
        self.name, self.offset, self.every = name, offset, every
        self.now, self.seen, self.waiting = 0.0, -1, []

    def done_at(self, k):                       # a picture arrives one interval after it is taken
        return self.offset + (k + 1) * self.every

    def read(self):
        while self.done_at(self.seen + 1) <= self.now:
            self.seen += 1
            if len(self.waiting) < 2:
                self.waiting.append(self.seen)
        if not self.waiting:
            self.seen += 1
            self.now = self.done_at(self.seen)
            self.waiting.append(self.seen)
        self.taken = self.done_at(self.waiting.pop(0)) - self.every
        return self.name, self.taken


class Webcams(unittest.TestCase):
    """Which two pictures are put together."""

    def worst(self, offset, busy, every=.032):
        """(largest gap, oldest picture) in ms over 25 pairs, with the program
        busy for a while after each one."""
        cams = camera_io.StereoCameras.__new__(camera_io.StereoCameras)
        cams.left, cams.right = FakeCam("left", 0, every), FakeCam("right", offset, every)
        clock = Namespace(monotonic=lambda: max(cams.left.now, cams.right.now))
        picked, gaps, ages = {}, [], []
        real = camera_io.time, camera_io.decode_gray
        camera_io.time, camera_io.decode_gray = clock, lambda f: picked.update({f[0]: f[1]})
        # hand the time on together with the picture
        for c in (cams.left, cams.right):
            c.read = (lambda read: lambda: (lambda f: (f, f[1]))(read()))(c.read)
        try:
            for _ in range(25):
                start = clock.monotonic()
                cams.pair()
                gaps.append(abs(picked["left"] - picked["right"]))
                ages.append(start - min(picked.values()))
                cams.left.now = cams.right.now = clock.monotonic() + busy
        finally:
            camera_io.time, camera_io.decode_gray = real
        return max(gaps) * 1000, max(ages) * 1000

    def test_close_in_time_and_never_old(self):
        for offset in (0, .005, .013, .017, .022, .030):
            for busy in (0, .03, .1, .37, .5, .52):
                gap, age = self.worst(offset, busy)
                self.assertLess(gap, 20, (offset, busy))
                self.assertLessEqual(age, 0, (offset, busy))

    def test_slow_webcams_in_the_dark(self):
        """15 pictures a second: up to 33 ms apart is the best there is."""
        for offset in (.01, .033, .05):
            self.assertLess(self.worst(offset, .4, every=.066)[0], 34)

    def test_a_dead_webcam_is_an_error(self):
        cams = camera_io.StereoCameras.__new__(camera_io.StereoCameras)
        cams.left, cams.right = FakeCam("left", 0, .032), Namespace(name="right", read=lambda: None)
        with self.assertRaises(camera_io.CameraError):
            cams.pair()


class BoardPage(unittest.TestCase):
    def status(self, text):
        with tempfile.TemporaryDirectory() as d:
            old, pi_web.BOARD_STATUS = pi_web.BOARD_STATUS, os.path.join(d, "s.json")
            try:
                if text is not None:
                    with open(pi_web.BOARD_STATUS, "w") as f:
                        f.write(text)
                return json.loads(pi_web.board_status())["state"]
            finally:
                pi_web.BOARD_STATUS = old

    def test_only_a_running_tool_is_shown(self):
        now = time.time()
        self.assertEqual(self.status(json.dumps({"state": "running", "t": now})), "running")
        self.assertEqual(self.status(json.dumps({"state": "running", "t": now - 90})), "idle")
        self.assertEqual(self.status(json.dumps({"state": "done", "t": now - 90})), "done")
        self.assertEqual(self.status("{half a fi"), "idle")
        self.assertEqual(self.status(None), "idle")


if __name__ == "__main__":
    unittest.main(verbosity=1)
