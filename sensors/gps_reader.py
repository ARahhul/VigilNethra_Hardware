#!/usr/bin/env python3
"""Read position from a serial GPS (NEO-6M/7M/8M or any NMEA module).

    python3 gps_reader.py           # live position, Ctrl-C to stop
    python3 gps_reader.py --raw     # raw sentences, to check the wiring

The first fix needs open sky and can take several minutes.
"""
import argparse
import sys
import threading
import time

import hw_config as cfg


def checksum_ok(line):
    if not line.startswith("$") or "*" not in line:
        return False
    body, _, given = line[1:].partition("*")
    c = 0
    for ch in body:
        c ^= ord(ch)
    try:
        return c == int(given[:2], 16)
    except ValueError:
        return False


def to_degrees(value, hemi):
    """NMEA ddmm.mmmm -> signed decimal degrees."""
    v = float(value)
    deg = int(v // 100)
    d = deg + (v - deg * 100) / 60
    return -d if hemi in "SW" else d


class GPS:
    """Feed it NMEA lines, or call start() to read a port in the background."""

    def __init__(self):
        self._lock = threading.Lock()
        self._fix = None
        self.satellites = 0
        self.sentences = 0
        self.error = None

    def feed(self, line):
        line = line.strip()
        if not checksum_ok(line):
            return
        f = line[1:].split("*")[0].split(",")
        try:
            with self._lock:
                self.sentences += 1
                kind = f[0][2:]            # any talker: GP, GN, GL...
                if kind == "GGA":
                    self.satellites = int(f[7] or 0)
                    if f[6] in ("", "0"):
                        self._fix = None
                    else:
                        self._update(f[2], f[3], f[4], f[5],
                                     altitude_m=float(f[9]) if f[9] else None)
                elif kind == "RMC":
                    if f[2] != "A":
                        self._fix = None
                    else:
                        self._update(f[3], f[4], f[5], f[6],
                                     speed_kmh=float(f[7]) * 1.852 if f[7] else None)
        except (ValueError, IndexError):
            pass                            # incomplete sentence

    def _update(self, lat, ns, lon, ew, **extra):
        old = self._fix or {"altitude_m": None, "speed_kmh": None}
        self._fix = {**old, "lat": to_degrees(lat, ns), "lon": to_degrees(lon, ew),
                     "t": time.monotonic(), **extra}

    def fix(self, max_age=10):
        """Latest position, or None if there is none within max_age seconds."""
        with self._lock:
            if not self._fix or time.monotonic() - self._fix["t"] > max_age:
                return None
            return {**self._fix, "satellites": self.satellites}

    def start(self, port=None, baud=None, raw=False):
        threading.Thread(target=self._run, daemon=True,
                         args=(port or cfg.GPS_PORT, baud or cfg.GPS_BAUD, raw)).start()
        return self

    def _run(self, port, baud, raw):
        while True:                         # survives the USB adapter dropping out
            try:
                import serial
                with serial.Serial(port, baud, timeout=2) as ser:
                    self.error = None
                    while True:
                        line = ser.readline().decode("ascii", "replace")
                        if raw and line.strip():
                            print(line.strip(), flush=True)
                        self.feed(line)
            except (OSError, ImportError) as e:
                self.error = str(e)
                time.sleep(3)


def maps_link(fix):
    return f"https://maps.google.com/?q={fix['lat']:.6f},{fix['lon']:.6f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help=f"default {cfg.GPS_PORT}")
    ap.add_argument("--baud", type=int)
    ap.add_argument("--raw", action="store_true")
    a = ap.parse_args()
    g = GPS().start(a.port, a.baud, a.raw)
    try:
        while True:
            time.sleep(2)
            if a.raw and not g.error:
                continue
            fix = g.fix()
            if fix:
                alt = "?" if fix["altitude_m"] is None else f"{fix['altitude_m']:.0f}"
                spd = "?" if fix["speed_kmh"] is None else f"{fix['speed_kmh']:.1f}"
                print(f"{fix['lat']:.6f}, {fix['lon']:.6f}  alt {alt} m  {spd} km/h  "
                      f"{fix['satellites']} satellites  {maps_link(fix)}", flush=True)
            elif g.error:
                print(f"GPS port problem: {g.error}", flush=True)
            elif not g.sentences:
                print("no GPS data: check power, GPS TX -> adapter RX, baud", flush=True)
            else:
                print(f"GPS is talking, no position yet ({g.satellites} satellites)",
                      flush=True)
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
