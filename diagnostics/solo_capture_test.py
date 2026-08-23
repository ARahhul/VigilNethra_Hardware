#!/usr/bin/env python3
"""Single-camera fps test at 352x288 to isolate whether the ~8-14fps
plateau seen with both cameras running is caused by shared-USB-bus
contention (solo fps should jump to ~20-25 if so) or something else
entirely, e.g. JPEG decode cost in OpenCV (solo fps would stay capped
around 8-14 too)."""
import sys
import time

import cv2

DEV = sys.argv[1] if len(sys.argv) > 1 else "/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.3:1.0-video-index0"
WIDTH, HEIGHT = 352, 288
TEST_SECONDS = int(sys.argv[2]) if len(sys.argv) > 2 else 30
WARMUP_FRAMES = 10


def main():
    cap = cv2.VideoCapture(DEV, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open {DEV}")

    actual_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    print(f"Negotiated: {actual_w}x{actual_h}")

    for _ in range(WARMUP_FRAMES):
        cap.grab()
        cap.retrieve()

    frame_count = 0
    fail = 0
    start = time.time()
    while time.time() - start < TEST_SECONDS:
        ok = cap.grab()
        if not ok:
            fail += 1
            continue
        ok2, frame = cap.retrieve()
        if not ok2:
            fail += 1
            continue
        frame_count += 1

    elapsed = time.time() - start
    cap.release()
    fps = frame_count / elapsed if elapsed else 0
    print(f"\n--- Solo results over {elapsed:.1f}s ---")
    print(f"Frames: {frame_count}, failed: {fail}")
    print(f"FPS: {fps:.2f}")


if __name__ == "__main__":
    main()
