#!/usr/bin/env python3
"""Watch the 4 impact switches; log each hit with time and GPS position.

    python3 impact_monitor.py                       # print + log to hits.csv
    python3 impact_monitor.py --no-gps              # switches only
    python3 impact_monitor.py --sms-to +91XXXXXXXXXX   # also text the location

No SMS is ever sent without --sms-to. epoch_time uses the same clock as
depth_imu_log.csv, so hits can be matched to the depth recording.
"""
import argparse
import csv
import os
import queue
import signal
import sys
import threading
import time
from datetime import datetime

import hw_config as cfg
from gps_reader import GPS, maps_link

FIELDS = ["epoch_time", "local_time", "switch", "lat", "lon", "satellites"]


class HitFilter:
    """One hit per bump. Reports the FIRST contact at once, then ignores that
    switch until `lockout` seconds pass without another contact. Ordinary
    debouncing waits for a steady level and would miss a short, sharp knock."""

    def __init__(self, lockout=0.3):
        self.lockout = lockout
        self._last = {}
        self._lock = threading.Lock()

    def accept(self, name, now):
        with self._lock:
            last = self._last.get(name)
            self._last[name] = now
            return last is None or now - last >= self.lockout


def message(name, when, fix):
    where = maps_link(fix) if fix else "GPS position not available"
    return f"IMPACT detected: {name} at {when:%d-%b %H:%M:%S}. {where}"


def sms_worker(jobs, number, cooldown, open_modem):
    """Sends in its own thread so a slow network never blocks hit detection."""
    last_sent = None
    while True:
        job = jobs.get()
        if job is None:
            return
        if last_sent is not None and time.monotonic() - last_sent < cooldown:
            print("  SMS skipped (cooldown)", flush=True)
            continue
        for attempt in (1, 2):
            try:
                m = open_modem()
                try:
                    m.send_sms(number, job)
                finally:
                    m.close()
                last_sent = time.monotonic()
                print("  SMS accepted by the network", flush=True)
                break
            except Exception as e:
                print(f"  SMS attempt {attempt} FAILED: {e}", flush=True)
                # A timeout can mean "sent, but no confirmation": do not resend.
                if "timed out" in str(e):
                    break


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default="hits.csv")
    ap.add_argument("--no-gps", action="store_true")
    ap.add_argument("--sms-to", metavar="NUMBER")
    ap.add_argument("--cooldown", type=float, default=60,
                    help="seconds between SMS messages (default 60)")
    a = ap.parse_args()

    from gpiozero import Button
    gps = None if a.no_gps else GPS().start()
    hits, jobs = queue.Queue(), queue.Queue()
    if a.sms_to:
        from sim_modem import Modem, check_number
        try:
            number = check_number(a.sms_to)
        except ValueError as e:
            sys.exit(f"ERROR: {e}")
        threading.Thread(target=sms_worker, daemon=True,
                         args=(jobs, number, a.cooldown, Modem.open)).start()

    filt = HitFilter()
    buttons = []
    for name, pin in cfg.SWITCHES.items():
        b = Button(pin, pull_up=True)       # released = HIGH, pressed = LOW
        if b.is_pressed:
            print(f"WARNING: {name} (GPIO{pin}) already reads pressed: is it wired "
                  "to NC instead of NO, or jammed?")

        def pressed(name=name):
            if filt.accept(name, time.monotonic()):
                hits.put((name, time.time()))
        b.when_pressed = pressed
        buttons.append(b)

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)

    new = not os.path.exists(a.log) or os.path.getsize(a.log) == 0
    with open(a.log, "a", newline="") as fh:
        out = csv.DictWriter(fh, FIELDS)
        if new:
            out.writeheader()
        print(f"Watching {', '.join(cfg.SWITCHES)}; logging to {a.log}. Ctrl-C stops.",
              flush=True)
        try:
            while True:
                name, t = hits.get()
                fix = gps.fix() if gps else None
                when = datetime.fromtimestamp(t)
                out.writerow({"epoch_time": f"{t:.6f}",
                              "local_time": when.isoformat(timespec="milliseconds"),
                              "switch": name,
                              "lat": f"{fix['lat']:.6f}" if fix else "",
                              "lon": f"{fix['lon']:.6f}" if fix else "",
                              "satellites": fix["satellites"] if fix else ""})
                fh.flush()
                print(message(name, when, fix), flush=True)
                if a.sms_to:
                    jobs.put(message(name, when, fix))
        except KeyboardInterrupt:
            print("\nstopped")


if __name__ == "__main__":
    main()
