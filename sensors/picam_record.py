#!/usr/bin/env python3
"""Pi Camera (CSI, OV5647) video recorder with a per-frame sync timestamp log.

ROLE IN THE RIG
    This camera is NOT part of the stereo pair -- the two USB webcams stay
    the stereo pair (see pipeline/). The Pi Camera records independently
    (e.g. a wider establishing view), so its frames need to be aligned
    against the webcam captures and the IMU log after the fact rather than
    during capture.

WHY A SEPARATE TIMESTAMP LOG, NOT JUST THE VIDEO FILE'S OWN TIMING
    An encoded video's internal frame timing is presentation-time-since-
    start, not wall-clock time -- useless for lining up against the IMU CSV
    or webcam captures, which log real epoch time via sync_clock. Picamera2
    calls pre_callback for every request just before encoding, so stamping
    sync_clock.now() there gives a real wall-clock time for frame N with
    zero extra I/O per frame (just an in-memory list, written once at the
    end).

Run on the Pi:
    python3 sync_clock.py --start          # once, before starting any sensor
    python3 picam_record.py --seconds 30 --out clip.h264 --log frame_log.csv
"""
import argparse
import csv
import sys
import time

import sync_clock

try:
    from picamera2 import Picamera2
    from picamera2.encoders import H264Encoder
except ImportError:
    print("ERROR: picamera2 not installed. sudo apt install python3-picamera2",
          file=sys.stderr)
    raise


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--width", type=int, default=1296)
    ap.add_argument("--height", type=int, default=972)
    ap.add_argument("--out", default="picam_clip.h264")
    ap.add_argument("--log", default="picam_frame_log.csv")
    args = ap.parse_args()

    session = sync_clock.create_session()
    print(f"Attached to session {session['session_id']}")

    picam2 = Picamera2()
    config = picam2.create_video_configuration(
        main={"size": (args.width, args.height)})
    picam2.configure(config)

    frame_times = []

    def stamp_frame(request):
        # Called once per request, right before it's handed to the encoder --
        # the closest this API gets to "the frame just left the sensor".
        frame_times.append(sync_clock.now())

    picam2.pre_callback = stamp_frame

    encoder = H264Encoder()
    print(f"Recording {args.seconds}s at {args.width}x{args.height} -> {args.out}")
    picam2.start_recording(encoder, args.out)
    time.sleep(args.seconds)
    picam2.stop_recording()
    picam2.close()

    with open(args.log, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_index", "epoch_time", "elapsed_s"])
        for i, ts in enumerate(frame_times):
            writer.writerow([i, f"{ts:.6f}", f"{ts - session['start_epoch']:.6f}"])

    print(f"Wrote {len(frame_times)} frame timestamps to {args.log}")


if __name__ == "__main__":
    main()
