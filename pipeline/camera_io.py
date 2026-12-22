#!/usr/bin/env python3
"""Both webcams, opened ONCE and kept open.

WHY NOT lock_cameras.apply_settings() + a fresh open
    Seen 2026-12-22: after the exposure is frozen and the camera closed, the
    next open sometimes fails ("Failed to set UVC probe control: -71") and the
    camera is gone for about 25 s until the kernel resets it. Settling and
    then recording on the SAME open handle avoids that.

RAW JPEG
    The cameras send JPEGs. Frames are passed on exactly as they arrive (no
    decode, no re-compression), which costs almost no CPU and loses nothing:
    30 fps from both cameras at 640x480, against ~14 fps when decoding.
    Each frame carries the kernel's timestamp, on the time.monotonic() clock.
"""
import sys
import threading
import time

import cv2
import numpy as np

import lock_cameras as lc
from rig_devices import LEFT_DEV, RIGHT_DEV

OPEN_TIMEOUT_S = 45            # a crashed camera needs ~25 s to come back


class CameraError(RuntimeError):
    pass


def decode_gray(jpeg):
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)


class Camera:
    def __init__(self, dev, name, size):
        self.dev, self.name, self.size = dev, name, tuple(size)
        self.cap = None
        deadline = time.monotonic() + OPEN_TIMEOUT_S
        told = False
        while True:
            self.cap = self._try_open()
            if self.cap is not None:
                return
            if time.monotonic() > deadline:
                raise CameraError(f"the {name} webcam does not respond. Check its plug and "
                                  f"the USB hub's power, then try again.")
            if not told:
                print(f"The {name} webcam is not responding yet; waiting up to "
                      f"{OPEN_TIMEOUT_S} s for it to recover...", flush=True)
                told = True
            time.sleep(2)

    def _try_open(self):
        cap = cv2.VideoCapture(self.dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            return None
        w, h = self.size
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if got != self.size:
            cap.release()
            raise CameraError(f"the {self.name} webcam gave {got[0]}x{got[1]}, not {w}x{h}")
        if not cap.read()[0]:
            cap.release()
            return None
        return cap

    def read(self):
        """(jpeg bytes, capture time) or None if the frame is missing/damaged."""
        ok, buf = self.cap.read()
        now = time.monotonic()
        if not ok or buf is None:
            return None
        data = buf.tobytes()
        end = data.rfind(b"\xff\xd9")
        if not data.startswith(b"\xff\xd8") or end < 0:
            return None
        t = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if not 0 <= now - t < 1.0:       # no usable kernel timestamp
            t = now
        return data[:end + 2], t

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class StereoCameras:
    """with StereoCameras((640, 480)) as cams: cams.settle(); cams.pair()"""

    def __init__(self, size=(640, 480)):
        self.left = Camera(LEFT_DEV, "left", size)
        try:
            self.right = Camera(RIGHT_DEV, "right", size)
        except Exception:
            self.left.release()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()

    def release(self):
        self.left.release()
        self.right.release()

    def _both(self, n):
        """n frames from each camera at once; the last good JPEG of each."""
        out = {}

        def run(cam):
            for _ in range(n):
                f = cam.read()
                if f:
                    out[cam.name] = f
        ts = [threading.Thread(target=run, args=(c,)) for c in (self.left, self.right)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        return out

    def settle(self):
        """Automatic exposure until it converges, then frozen, same as
        lock_cameras.py but without closing the cameras. Returns mean greys."""
        cams = (self.left, self.right)
        for c in cams:
            lc.v4l2_set(c.dev, **lc.FIXED_CONTROLS)
            lc.v4l2_set(c.dev, auto_exposure=lc.AUTO_EXPOSURE_MODE, white_balance_automatic=1)
        self._both(lc.SETTLE_FRAMES)
        for c in cams:
            lc.v4l2_set(c.dev, white_balance_automatic=0)
            lc.v4l2_set(c.dev, auto_exposure=lc.MANUAL_EXPOSURE_MODE)
        last = self._both(12)
        means = [float(decode_gray(last[c.name][0]).mean()) if c.name in last else 0.0
                 for c in cams]
        print(f"Cameras settled and locked (brightness left {means[0]:.0f}, right "
              f"{means[1]:.0f})", flush=True)
        if min(means) < lc.DARK:
            print("WARNING: the picture is dark. Add light, or depth will be poor.",
                  file=sys.stderr)
        return means

    def _fresh(self):
        """The first good frame of each camera that is taken from now on. When
        the program was busy, each camera has two old frames waiting and has
        dropped the ones after them."""
        start, out = time.monotonic(), {}

        def run(cam):
            for _ in range(10):
                f = cam.read()
                if f and f[1] >= start:
                    out[cam.name] = f
                    return
        ts = [threading.Thread(target=run, args=(c,)) for c in (self.left, self.right)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        return out

    def pair(self):
        """One (left grey, right grey), taken after this call and at nearly the
        same moment: at 30 pictures a second never more than 17 ms apart."""
        best = None
        for _ in range(3):
            f = self._fresh()
            for _ in range(3):
                if len(f) < 2:
                    break
                gap = f["left"][1] - f["right"][1]
                if best is None or abs(gap) < best[0]:
                    best = abs(gap), f["left"][0], f["right"][0]
                if best[0] < 0.02:
                    break
                # The one that is behind may do better with its next frame.
                behind = self.left if gap < 0 else self.right
                new = behind.read()
                if new:
                    f[behind.name] = new
            if best and best[0] < 0.05:       # slow webcams in the dark get no closer than 33 ms
                return decode_gray(best[1]), decode_gray(best[2])
        raise CameraError("the cameras are not delivering pictures together")
