#!/usr/bin/env python3
"""Identify which hub port (1.2 / 1.3) corresponds to which physical camera
by watching mean brightness while the user covers one lens."""
import time
import cv2
import numpy as np

DEVS = {
    "port_1.2": "/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.2:1.0-video-index0",
    "port_1.3": "/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.3:1.0-video-index0",
}


def open_cam(dev):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open {dev}")
    return cap


def main():
    caps = {name: open_cam(dev) for name, dev in DEVS.items()}
    print("Sampling brightness for 15s. Cover ONE lens now and keep it covered.")
    print(f"{'time':>6}  {'port_1.2':>10}  {'port_1.3':>10}")

    start = time.time()
    while time.time() - start < 15:
        row = []
        for name, cap in caps.items():
            cap.grab()
            ok, frame = cap.retrieve()
            brightness = float(np.mean(frame)) if ok else -1
            row.append(brightness)
        t = time.time() - start
        print(f"{t:6.1f}  {row[0]:10.1f}  {row[1]:10.1f}")
        time.sleep(1)

    for cap in caps.values():
        cap.release()


if __name__ == "__main__":
    main()
