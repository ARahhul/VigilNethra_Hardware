#!/usr/bin/env python3
"""Threaded dual-camera capture test.

Hypothesis under test: the ~12.7fps plateau seen in the single-threaded
grab/retrieve loop (flat across 640x480 -> 352x288, a 3x pixel reduction)
is Python main-loop serialization overhead, not USB bandwidth or JPEG
decode cost. cv2's grab() releases the GIL while blocked on the USB
ioctl, so two threads each blocked in their own grab() should genuinely
overlap instead of serializing on one thread. If that hypothesis is
right, fps should rise substantially here. If it doesn't move much,
the cap is elsewhere (decode, bus, retrieve) and needs to be
re-investigated rather than declared fixed by threading.

Also re-verifies (does NOT assume) that the known ~300-400ms startup
stream-negotiation stall still lands fully inside the warmup-discard
window under threaded timing, since threading changes the wall-clock
duration of that window versus the single-threaded version it was
tuned against.
"""
import subprocess
import sys
import threading
import time

import cv2

LEFT_DEV = "/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.3:1.0-video-index0"
RIGHT_DEV = "/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.2:1.0-video-index0"

WIDTH, HEIGHT = 352, 288
TEST_SECONDS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
WARMUP_FRAMES = 10


def open_cam(dev):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open {dev}")
    return cap


class GrabWorker(threading.Thread):
    """Blocks in cap.grab() on its own thread; main thread triggers each grab
    via an Event so both cameras' grab() calls overlap in real wall-clock time."""

    def __init__(self, cap):
        super().__init__(daemon=True)
        self.cap = cap
        self.go = threading.Event()
        self.done = threading.Event()
        self.ok = False
        self.t_grabbed = None
        self.running = True

    def run(self):
        while self.running:
            self.go.wait()
            self.go.clear()
            if not self.running:
                break
            self.ok = self.cap.grab()
            self.t_grabbed = time.time()
            self.done.set()

    def trigger(self):
        self.done.clear()
        self.go.set()

    def wait_done(self, timeout=2.0):
        return self.done.wait(timeout)

    def stop(self):
        self.running = False
        self.go.set()


def dmesg_since(marker_time):
    out = subprocess.run(["dmesg", "-T"], capture_output=True, text=True).stdout
    lines = out.strip().splitlines()
    return [l for l in lines if "usb" in l.lower() and ("reset" in l.lower() or "urb" in l.lower())][-5:]


def main():
    left_cap = open_cam(LEFT_DEV)
    right_cap = open_cam(RIGHT_DEV)
    left_w = GrabWorker(left_cap)
    right_w = GrabWorker(right_cap)
    left_w.start()
    right_w.start()

    print(f"dmesg (recent USB reset/URB lines) before test:")
    for l in dmesg_since(0):
        print(f"  {l}")

    warmup_start = time.time()
    warmup_wall = time.strftime("%H:%M:%S")
    for _ in range(WARMUP_FRAMES):
        left_w.trigger()
        right_w.trigger()
        left_w.wait_done()
        right_w.wait_done()
        left_cap.retrieve()
        right_cap.retrieve()
    warmup_elapsed = (time.time() - warmup_start) * 1000
    warmup_end_wall = time.strftime("%H:%M:%S")
    print(f"Warmup: {warmup_wall} -> {warmup_end_wall}, {warmup_elapsed:.1f}ms, {WARMUP_FRAMES} frames discarded")

    frame_count = 0
    fail = 0
    skews = []
    start = time.time()
    while time.time() - start < TEST_SECONDS:
        left_w.trigger()
        right_w.trigger()
        ok_l = left_w.wait_done()
        ok_r = right_w.wait_done()
        if not (ok_l and ok_r and left_w.ok and right_w.ok):
            fail += 1
            continue
        ok1, fl = left_cap.retrieve()
        ok2, fr = right_cap.retrieve()
        if not (ok1 and ok2):
            fail += 1
            continue
        skew_ms = abs(left_w.t_grabbed - right_w.t_grabbed) * 1000
        skews.append(skew_ms)
        frame_count += 1
        if skew_ms > 100:
            print(f"[{time.strftime('%H:%M:%S')}] SPIKE skew={skew_ms:.1f}ms at frame {frame_count}")

    elapsed = time.time() - start
    left_w.stop()
    right_w.stop()
    left_cap.release()
    right_cap.release()

    fps = frame_count / elapsed if elapsed else 0
    avg_skew = sum(skews) / len(skews) if skews else 0
    max_skew = max(skews) if skews else 0

    print(f"\n--- Threaded results over {elapsed:.1f}s ---")
    print(f"Frames captured: {frame_count}, failed: {fail}")
    print(f"Achieved FPS (paired): {fps:.2f}")
    print(f"Inter-camera grab skew: avg={avg_skew:.2f}ms max={max_skew:.2f}ms")
    print(f"\ndmesg (recent USB reset/URB lines) after test:")
    for l in dmesg_since(0):
        print(f"  {l}")


if __name__ == "__main__":
    main()
