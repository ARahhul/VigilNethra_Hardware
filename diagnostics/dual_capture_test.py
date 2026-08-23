#!/usr/bin/env python3
"""Dual-camera MJPEG capture test: measures achieved fps and inter-camera skew."""
import time
import cv2

LEFT_DEV = "/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.3:1.0-video-index0"
RIGHT_DEV = "/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.2:1.0-video-index0"

import sys

WIDTH, HEIGHT = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (640, 480)
FPS = 30
TEST_SECONDS = int(sys.argv[3]) if len(sys.argv) > 3 else 10


def open_cam(dev):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open {dev}")
    return cap


def main():
    left = open_cam(LEFT_DEV)
    right = open_cam(RIGHT_DEV)

    actual_w = left.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_h = left.get(cv2.CAP_PROP_FRAME_HEIGHT)
    actual_fourcc = int(left.get(cv2.CAP_PROP_FOURCC))
    fourcc_str = "".join([chr((actual_fourcc >> 8 * i) & 0xFF) for i in range(4)])
    print(f"Left negotiated: {actual_w}x{actual_h} fourcc={fourcc_str}")

    # Stream-negotiation warmup: discard the first several grab/retrieve pairs
    # to absorb the ~300-400ms startup stall seen consistently in testing
    # (confirmed one-time via 4 repeat runs, not a recurring mid-stream issue).
    warmup_start = time.time()
    for _ in range(10):
        left.grab()
        right.grab()
        left.retrieve()
        right.retrieve()
    print(f"Warmup done in {(time.time() - warmup_start) * 1000:.1f}ms")

    frame_count = 0
    fail_count = 0
    skews = []
    start = time.time()

    while time.time() - start < TEST_SECONDS:
        t0 = time.time()
        gl = left.grab()
        t1 = time.time()
        gr = right.grab()
        t2 = time.time()

        if not (gl and gr):
            fail_count += 1
            continue

        ok_l, frame_l = left.retrieve()
        ok_r, frame_r = right.retrieve()

        if not (ok_l and ok_r):
            fail_count += 1
            continue

        skew_ms = abs(t2 - t1 - (t1 - t0)) * 1000
        skews.append((t2 - t1) * 1000)  # time between the two grab() calls
        frame_count += 1

        if frame_count == 1:
            cv2.imwrite("left_check.jpg", frame_l)
            cv2.imwrite("right_check.jpg", frame_r)
            print("Saved left_check.jpg / right_check.jpg")

        gap_ms = (t2 - t1) * 1000
        if gap_ms > 100:
            print(f"[{time.strftime('%H:%M:%S')}] SPIKE grab-gap={gap_ms:.1f}ms at frame {frame_count}")

    elapsed = time.time() - start
    left.release()
    right.release()

    fps = frame_count / elapsed
    avg_skew = sum(skews) / len(skews) if skews else 0
    max_skew = max(skews) if skews else 0

    print(f"\n--- Results over {elapsed:.1f}s ---")
    print(f"Frames captured: {frame_count}, failed: {fail_count}")
    print(f"Achieved FPS (paired): {fps:.2f}")
    print(f"Inter-camera grab skew: avg={avg_skew:.2f}ms max={max_skew:.2f}ms")


if __name__ == "__main__":
    main()
