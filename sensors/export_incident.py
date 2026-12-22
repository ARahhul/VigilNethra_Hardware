#!/usr/bin/env python3
"""Turn a recording into the two files the VigilNethra website takes.

    python3 export_incident.py                     # newest recording
    python3 export_incident.py ~/recordings/<name>
    python3 export_incident.py --all               # e.g. after a new calibration

record_incident.py runs this by itself when a recording ends. It only reads
raw/, so it can be repeated at any time.

THE VIDEO  <name>_video.mp4
    The left webcam at a steady 15 pictures per second of REAL time. The
    website works out times as frames / fps, so every video second must be a
    real second: each picture shown is the latest one the camera had taken by
    then, and a gap repeats a picture instead of shortening the video.

THE SENSOR LOG  <name>_sensor_log.json
    A list of readings; "t" is seconds from the video's first picture.
      imu_ax, imu_ay, imu_az            m/s2, gravity included
      gps_lat, gps_lon, gps_speed_mps   only when there was a position fix
      depth_m                           distance straight ahead, about 2 a second
      impact_switch                     "front", "back", "left" or "right"
    Something not measured is left out. It is never filled in with a guess.
"""
import argparse
import bisect
import csv
import json
import math
import multiprocessing
import os
import sys
import time

import cv2
import numpy as np

FPS = 15
G = 9.80665
DEPTH_EVERY_S = 0.5
PAIR_MAX_SKEW_S = 0.020        # left and right pictures at most this far apart
AGREE_FRAC = 0.20              # two neighbouring readings must agree this well
DEPTH_WORKERS = 3
ALIGN_CHECKS = 5
RECORDINGS = os.path.expanduser("~/recordings")


# ---------------------------------------------------------------- raw data
def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


class Frames:
    """One camera's recorded JPEGs. A last frame cut short (power loss) is
    left out."""

    def __init__(self, raw, name):
        self.path = os.path.join(raw, f"{name}.mjpeg")
        size = os.path.getsize(self.path) if os.path.exists(self.path) else 0
        rows = []
        for r in read_csv(os.path.join(raw, f"{name}.csv")):
            try:
                t, off, n = float(r["t"]), int(r["offset"]), int(r["size"])
            except (TypeError, ValueError):
                continue
            if off + n <= size and (not rows or t > rows[-1][0]):
                rows.append((t, off, n))
        self.rows = rows
        self.t = [r[0] for r in rows]
        self._f = None

    def __len__(self):
        return len(self.rows)

    def jpeg(self, i):
        if self._f is None:
            self._f = open(self.path, "rb")
        _, off, n = self.rows[i]
        self._f.seek(off)
        return self._f.read(n)

    def image(self, i, flags=cv2.IMREAD_COLOR):
        return cv2.imdecode(np.frombuffer(self.jpeg(i), np.uint8), flags)

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None


# ------------------------------------------------------------------- video
def timeline(times, fps=FPS):
    """For each output picture, the index of the latest frame taken by then."""
    if not times:
        return []
    n = int(math.floor((times[-1] - times[0]) * fps + 1e-6)) + 1
    return [bisect.bisect_right(times, times[0] + k / fps + 1e-6) - 1 for k in range(n)]


def _encode(frames, picks, path, codec):
    import av
    with av.open(path, "w", format="mp4", options={"movflags": "+faststart"}) as out:
        st = out.add_stream(codec, rate=FPS)
        h, w = frames.image(picks[0]).shape[:2]
        st.width, st.height, st.pix_fmt = w, h, "yuv420p"
        if codec == "libx264":
            st.options = {"preset": "veryfast", "crf": "20"}
        else:
            st.bit_rate = 4_000_000
        last_i, img = None, None
        for k, i in enumerate(picks):
            if i != last_i:
                fresh = frames.image(i)
                img = fresh if fresh is not None else img      # damaged: keep the last one
                last_i = i
            fr = av.VideoFrame.from_ndarray(img, format="bgr24").reformat(format="yuv420p")
            fr.pts = k
            for p in st.encode(fr):
                out.mux(p)
        for p in st.encode():
            out.mux(p)


def frames_in(path):
    cap = cv2.VideoCapture(path)
    n = 0
    while cap.grab():
        n += 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return n, fps


def write_video(frames, path):
    """Hardware encoder first; the software one if that fails or loses frames."""
    picks = timeline(frames.t)
    problem = None
    for codec in ("h264_v4l2m2m", "libx264"):
        try:
            _encode(frames, picks, path, codec)
            n, fps = frames_in(path)
            if n == len(picks) and abs(fps - FPS) < 0.01:
                return len(picks), codec
            problem = f"{codec} wrote {n} of {len(picks)} pictures at {fps:g} fps"
        except Exception as e:
            problem = f"{codec}: {e}"
    raise RuntimeError(f"could not write the video ({problem})")


# ------------------------------------------------------------------- depth
def match_pairs(lt, rt, max_skew=PAIR_MAX_SKEW_S):
    """(left index, right index) of pictures taken at nearly the same moment."""
    out = []
    for i, t in enumerate(lt):
        j = bisect.bisect_left(rt, t)
        best = min((k for k in (j - 1, j) if 0 <= k < len(rt)),
                   key=lambda k: abs(rt[k] - t), default=None)
        if best is not None and abs(rt[best] - t) <= max_skew:
            out.append((i, best))
    return out


def alignment_over_time(frames_l, frames_r, pairs, engine):
    """[(time, check)] at several moments. The CURRENT calibration is used, so
    an old recording can be exported again after calibrating."""
    out = []
    for k in np.linspace(0, len(pairs) - 1, min(ALIGN_CHECKS, len(pairs))).astype(int):
        i, j = pairs[k]
        gl, gr = frames_l.image(i, cv2.IMREAD_GRAYSCALE), frames_r.image(j, cv2.IMREAD_GRAYSCALE)
        if gl is not None and gr is not None:
            out.append((frames_l.t[i], engine.check_alignment(gl, gr)))
    return out


def judge_alignment(checks):
    """(status, row offset, time after which depth can't be trusted or None).

    A crash can knock a webcam: if the pictures match at first and never again
    after some point, the distances before that point are still good. A single
    bad moment in between is a passing hand or a blank wall, not a knock."""
    told = [(t, g) for t, g in checks if g["status"] != "unknown"]
    good = [t for t, g in told if g["status"] == "ok"]
    rows = [g["row_offset_px"] for _, g in told
            if g["status"] == "ok" or (not good and g["row_offset_px"] is not None)]
    row = round(float(np.median(rows)), 1) if rows else None
    if not told:
        return "unknown", None, None
    if not good:
        kinds = [g["status"] for _, g in told]
        return max(set(kinds), key=kinds.count), row, None
    after = [t for t, _ in told if t > good[-1]]
    return "ok", row, (after[0] if after else None)


_W = {}


def _worker_init(raw, calib, fit):
    cv2.setNumThreads(1)
    from depth_engine import DepthEngine
    _W["l"], _W["r"] = Frames(raw, "left"), Frames(raw, "right")
    first = _W["l"].image(0, cv2.IMREAD_GRAYSCALE)
    _W["e"] = DepthEngine(calib, (first.shape[1], first.shape[0]), correction=False)
    _W["e"].fit = fit                            # read once, by the main process


def _reading(job):
    """One reading from two neighbouring moments, or None plus the reason."""
    zs = []
    for i, j in job:
        gl = _W["l"].image(i, cv2.IMREAD_GRAYSCALE)
        gr = _W["r"].image(j, cv2.IMREAD_GRAYSCALE)
        if gl is None or gr is None:
            return None, "damaged picture"
        z, why, _ = _W["e"].measure(gl, gr)
        if z is None:
            return None, why
        zs.append(z)
    if max(zs) - min(zs) > AGREE_FRAC * min(zs):
        return None, "unsteady"
    return float(np.mean(zs)), "ok"


def depth_readings(raw, calib, workers=DEPTH_WORKERS):
    """([(monotonic time, metres)], info)"""
    fl, fr = Frames(raw, "left"), Frames(raw, "right")
    try:
        return _depth_readings(raw, calib, workers, fl, fr)
    finally:
        fl.close()
        fr.close()


def _depth_readings(raw, calib, workers, fl, fr):
    from depth_engine import DepthEngine
    pairs = match_pairs(fl.t, fr.t)
    if len(pairs) < 2:
        return [], {"status": "no right webcam pictures"}
    first = fl.image(0, cv2.IMREAD_GRAYSCALE)
    try:
        engine = DepthEngine(calib, (first.shape[1], first.shape[0]))
    except (OSError, KeyError, ValueError) as e:
        return [], {"status": "not calibrated", "why": str(e)}
    status, row, until = judge_alignment(alignment_over_time(fl, fr, pairs, engine))
    info = {"status": status, "row_offset_px": row,
            "near_limit_m": round(float(engine.near_limit_m), 2),
            "tape_corrected": engine.fit is not None}
    if status in ("moved", "swapped"):
        return [], info
    if until is not None:
        info["knocked_at_s"] = round(until - fl.t[0], 1)
        pairs = [q for q in pairs if fl.t[q[0]] < until]
    jobs, times, nxt = [], [], fl.t[0]
    for a, b in zip(pairs, pairs[1:]):
        t = fl.t[a[0]]
        if t + 1e-6 >= nxt and fl.t[b[0]] - t < 0.25:
            jobs.append((a, b))
            times.append((t + fl.t[b[0]]) / 2)
            nxt = max(nxt + DEPTH_EVERY_S, t)
    ctx = multiprocessing.get_context("spawn")       # fork + OpenCV threads can hang
    out, reasons, t0 = [], {}, time.time()
    with ctx.Pool(workers, _worker_init, (raw, calib, engine.fit)) as pool:
        for n, (t, (z, why)) in enumerate(zip(times, pool.imap(_reading, jobs, chunksize=2)), 1):
            reasons[why] = reasons.get(why, 0) + 1
            if z is not None:
                out.append((t, z))
            if n % 40 == 0:
                left = (time.time() - t0) / n * (len(jobs) - n)
                print(f"  depth {n}/{len(jobs)}, about {left:.0f} s left", flush=True)
    info.update(tried=len(jobs), readings=len(out), reasons=reasons)
    return out, info


# -------------------------------------------------------------- sensor log
def build_log(raw, t0, duration, depth):
    """The website's sample list, in time order, t = 0 at the first picture."""
    samples = []

    def add(t, **fields):
        t = round(t - t0, 4)
        if 0 <= t <= duration:
            samples.append({"t": t, **fields})

    def rows(name, *cols):
        for r in read_csv(os.path.join(raw, name)):
            try:
                yield [float(r[c]) for c in cols], r
            except (TypeError, ValueError, KeyError):     # half-written last line
                continue

    for (t, ax, ay, az), _ in rows("imu.csv", "t", "ax_g", "ay_g", "az_g"):
        add(t, imu_ax=round(ax * G, 4), imu_ay=round(ay * G, 4), imu_az=round(az * G, 4))
    for (t, lat, lon), r in rows("gps.csv", "t", "lat", "lon"):
        speed = {"gps_speed_mps": float(r["speed_mps"])} if r.get("speed_mps") else {}
        add(t, gps_lat=lat, gps_lon=lon, **speed)
    for t, z in depth:
        add(t, depth_m=round(z, 3))
    for (t,), r in rows("hits.csv", "t"):
        if r.get("switch"):
            add(t, impact_switch=r["switch"])
    samples.sort(key=lambda s: s["t"])
    return samples


def write_log(samples, path):
    """One reading per line: small, and readable in any text editor."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("[\n" + ",\n".join(json.dumps(s, separators=(",", ":")) for s in samples) + "\n]\n")


# -------------------------------------------------------------------- main
def export(folder, calib=None, with_depth=True):
    """Write both files into `folder`; returns the summary that the Pi's web
    page shows."""
    from depth_engine import calib_path_default
    folder = os.path.abspath(os.path.expanduser(folder))
    name, raw = os.path.basename(folder), os.path.join(folder, "raw")
    left = Frames(raw, "left")
    if len(left) < 2:
        raise RuntimeError(f"{folder} has no left webcam pictures")
    began = time.time()
    print(f"Making the upload files for {name}...", flush=True)

    tmp_v, tmp_l = os.path.join(raw, "tmp_video.mp4"), os.path.join(raw, "tmp_log.json")
    try:
        n, codec = write_video(left, tmp_v)
    finally:
        left.close()
    duration = n / FPS
    print(f"  video: {duration:.1f} s ({codec}, {time.time() - began:.0f} s to make)", flush=True)

    depth, info = [], {"status": "skipped"}
    if with_depth:
        depth, info = depth_readings(raw, calib or calib_path_default())
        print(f"  webcam alignment: {info['status']}", flush=True)
    t0 = left.t[0]
    samples = build_log(raw, t0, duration, depth)
    write_log(samples, tmp_l)

    meta = {}
    if os.path.exists(os.path.join(raw, "meta.json")):
        with open(os.path.join(raw, "meta.json")) as f:
            meta = json.load(f)
    gaps = np.diff(left.t)
    summary = {
        "name": name, "duration_s": round(duration, 2),
        "start_epoch": meta["start_epoch"] + t0 - meta["start_monotonic"] if meta else None,
        "hits": [{"t": s["t"], "switch": s["impact_switch"]}
                 for s in samples if "impact_switch" in s],
        "imu_samples": sum("imu_ax" in s for s in samples),
        "gps_samples": sum("gps_lat" in s for s in samples),
        "depth": info, "camera_fps": round((len(left) - 1) / (left.t[-1] - t0), 1),
        "longest_video_gap_s": round(float(gaps.max()), 3),
        "sensors": meta.get("sensors", {}), "exported_epoch": time.time(),
    }
    # Swap in finished files only, so nobody downloads half a file.
    video, log = (os.path.join(folder, f"{name}_{k}") for k in ("video.mp4", "sensor_log.json"))
    os.replace(tmp_v, video)
    if samples:
        os.replace(tmp_l, log)
    else:
        os.remove(tmp_l)
        print("  No sensor worked, so there is no sensor log.")
    tmp_s = os.path.join(raw, "tmp_summary.json")
    with open(tmp_s, "w") as f:
        json.dump(summary, f, indent=2)
    os.replace(tmp_s, os.path.join(raw, "summary.json"))

    d = {"moved": "none: a webcam has moved since calibration",
         "swapped": "none: left and right webcams are swapped",
         "not calibrated": "none: not calibrated for this picture size"}.get(
             info["status"], f"{info.get('readings', 0)} of {info.get('tried', 0)} readings usable")
    if "knocked_at_s" in info:
        d += f" (a webcam was knocked by {info['knocked_at_s']:.0f} s; nothing after that)"
    print(f"  sensor log: {summary['imu_samples']} IMU, {summary['gps_samples']} GPS, "
          f"{len(summary['hits'])} switch hits; depth {d}")
    if info.get("reasons"):
        print("  depth detail: " + ", ".join(f"{k} {v}" for k, v in sorted(info["reasons"].items())))
    print(f"Ready after {time.time() - began:.0f} s:\n  {video}\n  {log if samples else '-'}", flush=True)
    return summary


def newest():
    found = sorted(d for d in (os.listdir(RECORDINGS) if os.path.isdir(RECORDINGS) else [])
                   if os.path.isdir(os.path.join(RECORDINGS, d, "raw")))
    if not found:
        sys.exit("There are no recordings yet. Run record_incident.py first.")
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", help="recording folder (default: the newest)")
    ap.add_argument("--all", action="store_true", help="every recording")
    ap.add_argument("--no-depth", action="store_true", help="skip depth (much faster)")
    a = ap.parse_args()
    folders = [a.folder] if a.folder else (
        [os.path.join(RECORDINGS, d) for d in (newest() if a.all else newest()[-1:])])
    failed = 0
    for f in folders:
        try:
            export(f, with_depth=not a.no_depth)
        except RuntimeError as e:
            failed += 1
            print(f"FAILED: {e}", file=sys.stderr)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
