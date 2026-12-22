#!/usr/bin/env python3
"""Checkerboard pictures for calibrating the two webcams, guided step by step.

    python3 capture_calibration_pairs.py --across-mm 242
    python3 capture_calibration_pairs.py --aim            # only show how the webcams point

BEFORE YOU START
  1. Fix both webcams for good. The calibration is only valid until one moves.
     If they point apart, use --aim while you straighten them, then fix them.
  2. On a laptop with a flat screen, open http://<pi address>:8080/board, press
     "Full screen" and turn the brightness up. The page then shows the board.
  3. Measure the line under the board with a ruler, in millimetres. It is as
     long as all 10 squares. That number goes in --across-mm. A 1% error there
     is a 1% error in every distance. Measure in full screen: in a window the
     squares are smaller.

WHILE IT RUNS
    The page shows what to do next, what each webcam sees and how many
    pictures are saved. Move the rig or the laptop, whichever is easier, then
    hold still until it beeps. About 5 minutes. Ctrl+C stops early.

    Holding still matters: the webcams do not take their pictures at the same
    instant (up to 17 ms apart), so a moving board would sit in two different
    places. A picture is saved only when the board has not moved between two
    looks.

WHAT MAKES A GOOD SET (what the guidance steers towards)
    * Tilted views, from the left, right, above and below. Straight-on views
      alone cannot separate focal length from distance.
    * Near, middle and far. This rig's webcams are 10.3 cm apart, so both see
      the whole board from about 0.4 m.
    * The board in all parts of the picture, for the lens distortion.

Pictures land in ./calib_pairs/ as chessboard-L{n}.png / chessboard-R{n}.png at
640x480, the size the recorder uses. An earlier set is moved aside first, so
two different camera positions never mix.
"""
import argparse
import contextlib
import json
import math
import os
import socket
import sys
import tempfile
import time
from collections import deque, namedtuple

import cv2
import numpy as np

import calib_board as cb
from camera_io import CameraError, StereoCameras

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "calib_pairs")
META_FILE = "calib_meta.json"
SIZE = (640, 480)
# Read by pi_web.py for the /board page. In memory, so it does not wear the SD card.
STATUS_FILE = os.path.join("/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir(),
                           "vie_board.json")
STILL_PX = 1.2                # the board may move this much between two looks
MAX_MINUTES = 20
MAX_AIM_DEG = (8.0, 6.0)      # sideways, up/down: beyond this the shared view gets small
TILT_DEG = 12.0
WHITE_RANGE = (110, 247)      # brightness of the white squares that measures well
MAX_EXTRA = 4                 # pictures that help with nothing that is still missing
PATIENCE = 80                 # looks at the board (about 40 s) before asking for something else

# how many are needed; short name; test of a Pose; what to say; test and text
# for when the opposite is being done
Need = namedtuple("Need", "count name test say wrong hint")


def needs(square_m):
    """What a good set contains. Distances follow from the board's size, so a
    big monitor works as well as a laptop."""
    def cm(span):
        return 5 * round(20 * (cb.COLS - 1) * square_m * cb.NOMINAL_F / 640 / span)

    def distance(p):
        return f"{p.dist * 100:.0f} cm now."
    side = "You are looking from the {} now. Go to the other side."
    lean = "The top leans {} you now. Tip it the other way."
    return [
        Need(7, "the middle distance", lambda p: 0.22 <= p.span < 0.34,
             f"Hold the rig about {cm(0.27)} cm from the screen, straight on.",
             lambda p: not 0.22 <= p.span < 0.34, distance),
        Need(5, "views from the left", lambda p: p.turn >= TILT_DEG,
             "Look at the board from the left: move the rig left and aim it back.",
             lambda p: p.turn <= -5, lambda p: side.format("right")),
        Need(5, "views from the right", lambda p: p.turn <= -TILT_DEG,
             "Look at the board from the right: move the rig right and aim it back.",
             lambda p: p.turn >= 5, lambda p: side.format("left")),
        Need(5, "the screen tipped back", lambda p: p.tip >= TILT_DEG,
             "Tip the screen back, or look up at it from below.",
             lambda p: p.tip <= -5, lambda p: lean.format("towards")),
        Need(5, "the screen tipped forward", lambda p: p.tip <= -TILT_DEG,
             "Tip the screen forward, or look down at it from above.",
             lambda p: p.tip >= 5, lambda p: lean.format("away from")),
        Need(7, "close views", lambda p: p.span >= 0.34,
             f"Move closer: about {cm(0.42)} cm from the screen.",
             lambda p: p.span < 0.34, distance),
        Need(6, "far views", lambda p: p.span < 0.22,
             f"Move back: about {cm(0.19)} cm from the screen.",
             lambda p: p.span >= 0.22, distance),
    ]


def is_new(p, saved):
    """Different enough from every saved view to teach the solver something."""
    return all(abs(p.x - q.x) > 0.08 or abs(p.y - q.y) > 0.10 or abs(p.turn - q.turn) > 8
               or abs(p.tip - q.tip) > 8 or abs(math.log(p.dist / q.dist)) > 0.12 for q in saved)


def cells(corners, size=SIZE):
    """The ninths of the picture the board reaches, 0..8 row by row."""
    c = np.clip((3 * corners / size).astype(int), 0, 2)
    return set((3 * c[:, 1] + c[:, 0]).tolist())


def outline(corners):
    """The board's four outer corners, 0..1 of the picture, for the page."""
    if corners is None:
        return None
    q = corners[[0, cb.COLS - 1, -1, -cb.COLS]] / SIZE
    return [[round(float(x), 3), round(float(y), 3)] for x, y in q]


def aim_text(a):
    side, up = a
    parts = [f"{abs(side):.0f}° to the {'right' if side > 0 else 'left'}",
             f"{abs(up):.0f}° {'up' if up > 0 else 'down'}"]
    return "The right webcam points " + " and ".join(parts) + ", compared with the left one."


class Page:
    """Tells the /board page what is going on."""

    def __init__(self, target):
        self.data = dict(state="running", saved=0, target=target, todo=[[], []])

    def show(self, **kw):
        self.data.update(kw, t=time.time())
        tmp = STATUS_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.data, f)
        os.replace(tmp, STATUS_FILE)


class Guide:
    """What has been covered, and what to ask for next."""

    def __init__(self, square_m, target):
        self.needs, self.target = needs(square_m), target
        self.saved, self.cells = [], ([0] * 9, [0] * 9)
        self.extra = 0
        self.passed = [0] * len(self.needs)      # how often it was put off, unmet
        self.waited = 0                          # looks since the last useful picture

    def open(self):
        """Numbers of the needs not met yet."""
        return [i for i, n in enumerate(self.needs) if sum(map(n.test, self.saved)) < n.count]

    def current(self):
        """The need to ask for: least often put off, then furthest behind."""
        left = self.open()
        return min(left, key=lambda i: (self.passed[i], sum(map(self.needs[i].test, self.saved))
                                        / self.needs[i].count, i)) if left else None

    def look(self):
        """The board was seen. Ask for something else if this leads nowhere."""
        self.waited += 1
        i = self.current()
        if self.waited > PATIENCE and i is not None:
            self.passed[i] += 1
            self.waited = 0

    def helps(self, p):
        left = self.open()
        return not left or any(self.needs[i].test(p) for i in left)

    def tried_all(self):
        """Everything still missing has been asked for twice in vain."""
        return all(self.passed[i] >= 2 for i in self.open())

    def wants(self, p):
        """More of the same would not make the result better, only one-sided."""
        return self.helps(p) or self.extra < MAX_EXTRA or self.tried_all()

    def hint(self, p):
        i = self.current()
        return self.needs[i].hint(p) if i is not None and self.needs[i].wrong(p) else ""

    def add(self, p, corners):
        if self.helps(p):
            self.waited = 0
        else:
            self.extra += 1
        self.saved.append(p)
        for count, c in zip(self.cells, corners):
            for k in cells(c):
                count[k] += 1

    def todo(self):
        return [[k for k in range(9) if count[k] < 2] for count in self.cells]

    def done(self):
        n = len(self.saved)
        return n >= self.target and self.tried_all() or n >= self.target + 12

    def missing(self):
        return [self.needs[i].name for i in self.open()]

    def say(self):
        i = self.current()
        if i is not None:
            return self.needs[i].say
        if any(self.todo()):
            return "Move so that the board covers a grey part of one of the pictures."
        return "Any new angle or distance."


def address():
    """This Pi's address on the Wi-Fi. Not <hostname>.local: the team's PC has
    the same name, so that opens the PC."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))       # sends nothing, only picks the network
            return s.getsockname()[0]
        except OSError:
            return "<pi address>"


def new_folder():
    if os.path.isdir(OUT_DIR) and os.listdir(OUT_DIR):
        old = f"{OUT_DIR}_old_{time.strftime('%Y%m%dT%H%M%S')}"
        os.rename(OUT_DIR, old)
        print(f"Earlier pictures moved to {old}/")
    os.makedirs(OUT_DIR, exist_ok=True)


def white_level(gray, corners):
    """Brightness of the white squares."""
    x0, y0 = np.floor(corners.min(0)).astype(int)
    x1, y1 = np.ceil(corners.max(0)).astype(int)
    return float(np.percentile(gray[max(0, y0):y1, max(0, x0):x1], 90))


def run(args, square_m, cams, page, guide):
    before = None                     # corners of the previous look, both webcams
    aims = deque(maxlen=5)
    settled, light_t = False, 0.0
    told, told_t = "", 0.0
    stop_at = time.monotonic() + MAX_MINUTES * 60

    def tell(text):
        nonlocal told, told_t
        if text != told or time.monotonic() - told_t > 15:
            print(f"  {text}", flush=True)
            told, told_t = text, time.monotonic()

    # The light may have changed a lot since the exposure was last set.
    page.show(say=guide.say(), now="Adjusting to the light...", left=None, right=None)
    cams.settle()
    page.show(say=guide.say(), now="Looking for the board...")
    while not guide.done():
        if time.monotonic() > stop_at:
            print(f"Stopped after {MAX_MINUTES} minutes.")
            break
        grays = cams.pair()
        found = [cb.find(g, quick=True) for g in grays]
        view = dict(left=outline(found[0]), right=outline(found[1]))
        if any(c is None for c in found):
            before = None
            who = ("Neither webcam sees" if found[0] is None and found[1] is None
                   else "The left webcam does not see" if found[0] is None
                   else "The right webcam does not see")
            page.show(say=guide.say(), now=f"{who} the whole board.", **view)
            tell(f"{who} the whole board.")
            continue

        # Exposure is set on the board itself, not on whatever the webcams saw at the start.
        level = [white_level(g, c) for g, c in zip(grays, found)]
        bad = min(level) < WHITE_RANGE[0] or max(level) > WHITE_RANGE[1]
        if not settled or (bad and time.monotonic() - light_t > 20):
            page.show(say="Hold the rig still for a moment.", now="Adjusting to the light...", **view)
            cams.settle()
            settled, light_t, before = True, time.monotonic(), None
            continue

        poses = [cb.pose(c, square_m, SIZE) for c in found]
        aims.append(cb.aim(*poses))
        a = np.median(aims, axis=0)
        off = abs(a[0]) > MAX_AIM_DEG[0] or abs(a[1]) > MAX_AIM_DEG[1]
        if args.aim:
            text = aim_text(a)
            page.show(say=text, now="Too far apart: turn it back." if off else
                      "Good. Fix both webcams like this.", **view)
            tell(text)
            continue
        warn = (aim_text(a) + " Stop, straighten it and start again."
                if off and len(aims) == aims.maxlen else "")

        still = before is not None and all(
            np.abs(c - b).mean() < STILL_PX for c, b in zip(found, before))
        before = found
        p = poses[0]
        guide.look()
        if not is_new(p, guide.saved):
            now = guide.hint(p) or "Saved. Now move to a new position."
        elif not guide.wants(p):
            now = guide.hint(p) or "There are enough pictures like this one."
        elif not still:
            now = "Hold still..."
        else:
            n = len(guide.saved)
            for side, g in zip("LR", grays):
                cv2.imwrite(os.path.join(OUT_DIR, f"chessboard-{side}{n}.png"), g)
            guide.add(p, found)
            now, before = "Saved.", None
            print(f"[{n + 1}] saved: {p.dist * 100:.0f} cm away, turned {p.turn:+.0f}°, "
                  f"tipped {p.tip:+.0f}°.  Next: {guide.say()}", flush=True)
        page.show(saved=len(guide.saved), say=guide.say(), now=now, warn=warn, todo=guide.todo(),
                  **view)
        if warn:
            tell("WARNING: " + warn)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--across-mm", type=float, help="the line under the board (all 10 squares), measured, in mm")
    g.add_argument("--square-mm", type=float, help="one square, in mm")
    ap.add_argument("--target", type=int, default=32, help="pictures to take (default 32)")
    ap.add_argument("--aim", action="store_true",
                    help="save nothing, only show how the webcams point")
    args = ap.parse_args()
    square_mm = args.square_mm or (args.across_mm or 0) / (cb.COLS + 1)
    if args.aim:
        square_mm = square_mm or 24.0           # angles do not depend on it
    if not 5 <= square_mm <= 120:
        ap.error("give the measured size: --across-mm <length of the line under the board, in mm>")

    if not args.aim:
        new_folder()
        with open(os.path.join(OUT_DIR, META_FILE), "w") as f:
            json.dump({"cols": cb.COLS, "rows": cb.ROWS, "square_m": square_mm / 1000,
                       "width": SIZE[0], "height": SIZE[1],
                       "captured": time.strftime("%Y-%m-%dT%H:%M:%S")}, f, indent=2)
        print(f"Squares of {square_mm:.2f} mm.")
    print(f"Follow the page http://{address()}:8080/board on the laptop. Ctrl+C stops.")

    page, guide = Page(args.target), Guide(square_mm / 1000, args.target)
    if args.aim:
        page.data.update(saved=None)
    try:
        with StereoCameras(SIZE) as cams:
            run(args, square_mm / 1000, cams, page, guide)
    except KeyboardInterrupt:
        print("\nStopped.")
    except CameraError as e:
        page.show(state="error", say="A webcam stopped working.", now=str(e))
        sys.exit(f"ERROR: {e}")
    if args.aim:
        with contextlib.suppress(OSError):
            os.remove(STATUS_FILE)            # back to the steps on the page
        return
    n = len([f for f in os.listdir(OUT_DIR) if f.startswith("chessboard-L")])
    short = f"Not enough of: {', '.join(guide.missing())}." if guide.missing() else ""
    page.show(state="done", say="Finished. You can close this page." if n >= 20 else "Stopped.",
              now=f"{n} pictures saved. {short}", warn="")
    print(f"\n{n} pictures in {OUT_DIR}/.")
    if short:
        print(f"{short} The result will be less accurate.")
    if n < 20:
        print("Too few for a good calibration: 20 at least, 32 is better.")
    print("Next: python3 run_stereo_calibration.py")


if __name__ == "__main__":
    main()
