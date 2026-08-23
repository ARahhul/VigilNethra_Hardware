#!/usr/bin/env python3
"""Visual rectification check: capture a FRESH pair (not from the
calibration set), apply the saved rectification maps, draw horizontal
reference lines, and save for visual inspection. If rectification is
correct, the same physical feature should land on the same horizontal
line in both images."""
import time
import cv2
import numpy as np

LEFT_DEV = "/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.3:1.0-video-index0"
RIGHT_DEV = "/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.2:1.0-video-index0"
WIDTH, HEIGHT = 352, 288
WARMUP_FRAMES = 10
LINE_SPACING = 25


def open_cam(dev):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open {dev}")
    return cap


def draw_lines(img, spacing=LINE_SPACING, color=(0, 255, 0)):
    out = img.copy()
    h, w = out.shape[:2]
    for y in range(0, h, spacing):
        cv2.line(out, (0, y), (w, y), color, 1)
    return out


def main():
    calib = np.load("stereo_calibration.npz")
    left_map1, left_map2 = calib["Left_Map1"], calib["Left_Map2"]
    right_map1, right_map2 = calib["Right_Map1"], calib["Right_Map2"]

    left = open_cam(LEFT_DEV)
    right = open_cam(RIGHT_DEV)

    print(f"Warming up ({WARMUP_FRAMES} frames)...")
    for _ in range(WARMUP_FRAMES):
        left.grab()
        right.grab()
        left.retrieve()
        right.retrieve()

    time.sleep(0.5)
    gl = left.grab()
    gr = right.grab()
    ok_l, frame_l = left.retrieve()
    ok_r, frame_r = right.retrieve()
    left.release()
    right.release()

    if not (gl and gr and ok_l and ok_r):
        raise RuntimeError("failed to capture fresh pair")

    cv2.imwrite("fresh_L.png", frame_l)
    cv2.imwrite("fresh_R.png", frame_r)

    rect_l = cv2.remap(frame_l, left_map1, left_map2, cv2.INTER_LINEAR)
    rect_r = cv2.remap(frame_r, right_map1, right_map2, cv2.INTER_LINEAR)

    cv2.imwrite("rectified_L.png", rect_l)
    cv2.imwrite("rectified_R.png", rect_r)

    lined_l = draw_lines(rect_l)
    lined_r = draw_lines(rect_r)

    side_by_side = cv2.hconcat([lined_l, lined_r])
    cv2.imwrite("rectified_sidebyside.png", side_by_side)

    # also an overlay: rectified L in red channel, rectified R in green channel
    # -- perfect vertical alignment shows as clean yellow/gray blend with no
    # vertical ghosting between the two colors
    gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)
    overlay = np.zeros((*gray_l.shape, 3), dtype=np.uint8)
    overlay[:, :, 2] = gray_l  # red = left
    overlay[:, :, 1] = gray_r  # green = right
    overlay = draw_lines(overlay, color=(255, 255, 255))
    cv2.imwrite("rectified_overlay.png", overlay)

    print("Wrote: fresh_L.png, fresh_R.png, rectified_L.png, rectified_R.png, "
          "rectified_sidebyside.png, rectified_overlay.png")


if __name__ == "__main__":
    main()
