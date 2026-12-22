#!/usr/bin/env python3
"""Record a drive: both webcams, IMU, GPS and impact switches.

    python3 record_incident.py                      # 60 s
    python3 record_incident.py --seconds 120 --tag corridor
    (Ctrl-C stops early and keeps what was recorded)

While driving it only SAVES; nothing is computed. When it stops,
export_incident.py turns the recording into the two files the website takes:

    ~/recordings/<name>/<name>_video.mp4
    ~/recordings/<name>/<name>_sensor_log.json
    ~/recordings/<name>/raw/...          everything as recorded

Every time in raw/ is on ONE clock (time.monotonic(), which clock changes over
Wi-Fi cannot disturb). The camera frames use the kernel's own timestamps on
that same clock.

A missing sensor is reported and skipped; only the left webcam is essential.
"""
import argparse
import csv
import json
import os
import queue
import signal
import sys
import threading
import time

RECORDINGS = os.path.expanduser("~/recordings")
SIZE = (640, 480)
MAX_SECONDS = 600              # the website takes clips of up to 10 minutes
BYTES_PER_SECOND = 3_500_000   # both cameras, measured, with some room
IMU_HZ = 100
ACCEL_RANGE_G = 8


class CsvLog:
    """A CSV written from any thread."""

    def __init__(self, path, header):
        self._f = open(path, "w", newline="")
        self._w = csv.writer(self._f)
        self._w.writerow(header)
        self._lock = threading.Lock()
        self.n = 0

    def row(self, *values):
        with self._lock:
            if not self._f.closed:
                self._w.writerow(values)
                self.n += 1

    def close(self):
        with self._lock:
            self._f.close()


class FrameWriter:
    """One camera's JPEGs, back to back in one file, plus an index of times.

    The SD card sometimes stalls for a moment; a queue keeps such a stall from
    costing camera frames."""

    def __init__(self, folder, name):
        self.f = open(os.path.join(folder, f"{name}.mjpeg"), "wb", buffering=1 << 20)
        self.index = CsvLog(os.path.join(folder, f"{name}.csv"), ["t", "offset", "size"])
        self.q = queue.Queue(maxsize=150)          # about 5 s of frames
        self.dropped = 0
        self.error = None
        self.thread = threading.Thread(target=self._run)
        self.thread.start()

    def put(self, jpeg, t):
        try:
            self.q.put_nowait((jpeg, t))
        except queue.Full:
            self.dropped += 1

    def _run(self):
        pos = 0
        while True:
            item = self.q.get()
            if item is None:
                return
            if self.error:
                continue
            jpeg, t = item
            try:
                self.f.write(jpeg)
                self.index.row(f"{t:.6f}", pos, len(jpeg))
                pos += len(jpeg)
            except OSError as e:
                self.error = str(e)

    def close(self):
        self.q.put(None)
        self.thread.join()
        self.f.close()
        self.index.close()


def camera_loop(cam, writer, stop, counts):
    misses = 0
    while not stop.is_set():
        fr = cam.read()
        if fr is None:
            misses += 1
            counts[cam.name + "_missed"] = counts.get(cam.name + "_missed", 0) + 1
            if misses >= 30:
                print(f"WARNING: the {cam.name} webcam stopped sending pictures", flush=True)
                counts[cam.name + "_lost"] = True
                return
            time.sleep(0.02)
            continue
        misses = 0
        writer.put(*fr)


def imu_loop(imu, log, stop, counts):
    period, nxt = 1.0 / IMU_HZ, time.monotonic()
    while not stop.is_set():
        t = time.monotonic()
        try:
            v = imu.read()
            log.row(f"{t:.6f}", *(f"{x:.5f}" for x in v))
        except OSError:                          # a loose wire: skip, keep going
            counts["imu_errors"] = counts.get("imu_errors", 0) + 1
            time.sleep(0.05)
        nxt += period
        delay = nxt - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            nxt = time.monotonic()               # fell behind: don't rush to catch up


def gps_loop(gps, log, stop):
    last = None
    while not stop.wait(0.1):
        fix = gps.fix(max_age=2)
        if fix and fix["t"] != last:
            last = fix["t"]
            spd = fix["speed_kmh"]
            log.row(f"{fix['t']:.6f}", f"{fix['lat']:.7f}", f"{fix['lon']:.7f}",
                    "" if spd is None else f"{spd / 3.6:.3f}", fix["satellites"])


def start_switches(log, counts):
    """Impact switches; returns the buttons (keep a reference) or None."""
    import hw_config as cfg
    from gpiozero import Button
    from impact_monitor import HitFilter
    filt, buttons = HitFilter(), []
    for name, pin in cfg.SWITCHES.items():
        b = Button(pin, pull_up=True)
        if b.is_pressed:
            print(f"WARNING: the {name} switch already reads pressed; it is ignored. "
                  f"Is it jammed, or wired to NC instead of NO?")
            b.close()
            counts.setdefault("switches_ignored", []).append(name)
            continue

        def pressed(name=name):
            t = time.monotonic()
            if filt.accept(name, t):
                log.row(f"{t:.6f}", name)
                print(f"  HIT: {name} switch", flush=True)
        b.when_pressed = pressed
        buttons.append(b)
    return buttons


def make_name(tag):
    name = time.strftime("%Y%m%d_%H%M%S")
    if tag:
        safe = "".join(c if c.isascii() and (c.isalnum() or c == "-") else "-" for c in tag)
        name += "_" + safe.strip("-")[:40]
    return name


def record(seconds, tag, out_root=RECORDINGS):
    """Record and return the recording's folder."""
    import shutil

    from camera_io import CameraError, StereoCameras

    os.makedirs(out_root, exist_ok=True)
    if shutil.disk_usage(out_root).free < 500_000_000 + seconds * BYTES_PER_SECOND:
        sys.exit("Not enough room on the SD card. Delete old folders in ~/recordings first.")

    stop, counts, sensors = threading.Event(), {}, {}
    try:
        cams = StereoCameras(SIZE)
    except CameraError as e:
        sys.exit(f"Can't record: {e}")
    name = make_name(tag)
    folder = os.path.join(out_root, name)
    raw = os.path.join(folder, "raw")
    os.makedirs(raw)
    logs, threads, buttons = {}, [], []
    writers = {}
    try:
        cams.settle()
        alignment = check_alignment(cams)

        logs["imu"] = CsvLog(os.path.join(raw, "imu.csv"),
                             ["t", "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"])
        logs["gps"] = CsvLog(os.path.join(raw, "gps.csv"),
                             ["t", "lat", "lon", "speed_mps", "satellites"])
        logs["hits"] = CsvLog(os.path.join(raw, "hits.csv"), ["t", "switch"])
        try:
            from mpu6500 import MPU6500
            imu = MPU6500(accel_range_g=ACCEL_RANGE_G)
            imu.read()
            threads.append(threading.Thread(target=imu_loop, args=(imu, logs["imu"], stop, counts)))
            sensors["imu"] = "ok"
        except Exception as e:
            sensors["imu"] = f"not working ({e})"
        try:
            from gps_reader import GPS
            gps = GPS().start()
            threads.append(threading.Thread(target=gps_loop, args=(gps, logs["gps"], stop)))
            sensors["gps"] = "ok"
        except Exception as e:
            gps, sensors["gps"] = None, f"not working ({e})"
        try:
            buttons = start_switches(logs["hits"], counts)
            sensors["switches"] = "ok"
        except Exception as e:
            sensors["switches"] = f"not working ({e})"
        for k, v in sensors.items():
            if v != "ok":
                print(f"WARNING: {k} {v}. Recording without it.")

        for cam in (cams.left, cams.right):
            writers[cam.name] = FrameWriter(raw, cam.name)
            threads.append(threading.Thread(target=camera_loop,
                                            args=(cam, writers[cam.name], stop, counts)))
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        t_start, epoch = time.monotonic(), time.time()
        [t.start() for t in threads]
        print(f"RECORDING {name} for {seconds:g} s. Ctrl-C stops early.", flush=True)
        while not stop.wait(0.5):
            if time.monotonic() - t_start >= seconds:
                break
            if counts.get("left_lost"):
                print("Stopping: there is no video without the left webcam.")
                break
            if any(w.error for w in writers.values()):
                print("Stopping: the SD card can't be written.")
                break
        elapsed = time.monotonic() - t_start
    finally:
        stop.set()
        [t.join(timeout=5) for t in threads if t.is_alive()]
        for w in writers.values():
            w.close()
        for b in buttons:
            b.close()
        for lg in logs.values():
            lg.close()
        cams.release()

    if sensors.get("gps") == "ok":
        if gps.error:
            sensors["gps"] = f"not working ({gps.error})"
        elif not gps.sentences:
            sensors["gps"] = "silent (check its wiring)"
        elif not logs["gps"].n:
            sensors["gps"] = f"no position fix ({gps.satellites} satellites)"
    meta = {
        "name": name, "tag": tag, "size": SIZE, "start_monotonic": t_start,
        "start_epoch": epoch, "seconds": round(elapsed, 2), "sensors": sensors,
        "alignment": alignment, "accel_range_g": ACCEL_RANGE_G, "counts": counts,
        "frames": {k: w.index.n for k, w in writers.items()},
        "frames_dropped": {k: w.dropped for k, w in writers.items()},
        "samples": {k: lg.n for k, lg in logs.items()},
    }
    with open(os.path.join(raw, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Recorded {elapsed:.1f} s: " + ", ".join(
        [f"{k} video {w.index.n / elapsed:.1f} fps" for k, w in writers.items()]
        + [f"IMU {logs['imu'].n / elapsed:.0f} Hz", f"{logs['hits'].n} switch hits",
           f"{logs['gps'].n} GPS positions"]), flush=True)
    return folder


def check_alignment(cams):
    """Do the cameras still sit the way they were calibrated? Never blocks a
    recording: the exporter checks again and leaves out depth it can't trust."""
    try:
        from depth_engine import DepthEngine, calib_path_default
        g = DepthEngine(calib_path_default(), SIZE).check_alignment(*cams.pair())
    except Exception as e:
        print(f"WARNING: depth is not available ({e})")
        return {"status": "unavailable", "why": str(e)}
    row = g["row_offset_px"]
    if g["status"] == "ok":
        print(f"Webcam alignment OK (rows within {abs(row):.1f} px).")
    elif g["status"] == "unknown":
        print("Webcam alignment: can't tell from this view (too little detail).")
    elif g["status"] == "swapped":
        print("WARNING: left and right webcams are swapped, so there will be no depth. "
              "Swap their USB plugs, or LEFT_DEV and RIGHT_DEV in rig_devices.py.")
    else:
        print("WARNING: a webcam has moved since calibration"
              + (f" (rows are off by {row:+.0f} px)" if row is not None else
                 " (the two pictures no longer match)")
              + ", or something is right in front of a lens. Video and sensors are fine, "
                "but there will be no depth. After a small nudge, face something far away "
                "and run `python3 realign_far.py --distance <metres>`; after a big one, "
                "calibrate again.")
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--tag", help="short label added to the name, e.g. corridor")
    ap.add_argument("--no-export", action="store_true",
                    help="only record; run export_incident.py later")
    a = ap.parse_args()
    if not 1 <= a.seconds <= MAX_SECONDS:
        ap.error(f"--seconds must be between 1 and {MAX_SECONDS}")
    folder = record(a.seconds, a.tag)
    if a.no_export:
        print(f"Next: python3 export_incident.py {folder}")
        return
    signal.signal(signal.SIGINT, signal.default_int_handler)
    import export_incident
    export_incident.export(folder)


if __name__ == "__main__":
    main()
