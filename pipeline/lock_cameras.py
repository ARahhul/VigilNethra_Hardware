#!/usr/bin/env python3
"""Lock both stereo webcams to fixed, matched image settings.

WHY THIS EXISTS
    The SPCA2281 webcams default to automatic exposure ("Aperture Priority")
    and automatic white balance, each camera deciding independently, frame
    by frame. For stereo matching that is noise: the same surface gets a
    different brightness in the left and right image, and a different
    brightness from one frame to the next, which shifts block-matching
    costs and therefore the disparity -- and the depth -- slightly every
    frame. Calibration images taken under one auto state and recordings
    under another add a further inconsistency.

HOW: SETTLE, THEN FREEZE (never write an exposure value)
    These cameras have a hidden analogue gain that the automatic mode sets
    together with the exposure time, and their firmware mishandles writes to
    exposure_time_absolute. Measured 2026-12-11 at 352x288:
        auto mode                         -> mean grey 128
        switch to manual, write nothing   -> 128 (frozen, survives reopen)
        then write the SAME exposure back -> 68
        write 295 instead of 325          -> 4 (black)
    So the old approach (binary-search exposure_time_absolute) gave
    arbitrary results: left 60 vs right 179 in one calibration capture.
    Now both cameras run on automatic exposure and white balance while
    streaming at the pipeline's frame size until they settle, and are then
    switched to manual WITHOUT writing exposure_time_absolute or
    white_balance_temperature. Whatever the automatics chose (exposure,
    gain, colour gains) stays frozen until the camera is power-cycled.

    white_balance_temperature is not written at all: both units reject it
    (UVC error -32 / Broken pipe), and those failed requests appear in the
    kernel log just before the hub resets a camera.

    apply_settings() (called by record_session.py, capture_calibration_pairs.py,
    depth_correction.py and selfcal_extrinsics.py) re-applies the fixed
    controls and keeps a camera in manual mode. If a camera was reset by a
    USB glitch (it is back on automatic), it is re-settled and re-frozen,
    with a note, because its frozen state is gone.

    No focus control exists on these cameras (fixed focus), so nothing to
    lock there.

Run on the Pi, with the rig in the lighting you will record in:
    python3 lock_cameras.py            # settle on auto, freeze, save
    python3 lock_cameras.py --apply    # re-apply (re-freeze a reset camera)
    python3 lock_cameras.py --show     # print the current controls
    python3 lock_cameras.py --auto     # hand control back to the cameras
"""
import argparse
import json
import os
import subprocess
import sys
import time

from rig_devices import LEFT_DEV, RIGHT_DEV  # port mapping lives in rig_devices.py
SETTINGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "camera_settings.json")

# Identical on both cameras. Sharpening is off because it creates halo edges
# that differ between units and bias block matching; backlight compensation
# is off because it is another per-camera automatic adjustment.
FIXED_CONTROLS = {
    "backlight_compensation": 0,
    "sharpness": 0,
    "brightness": 0,
    "contrast": 34,
    "saturation": 56,
    "gamma": 120,
    "power_line_frequency": 1,     # 50 Hz mains (India) -- avoids flicker bands
}
AUTO_EXPOSURE_MODE = 3             # auto_exposure menu: 3 = Aperture Priority
MANUAL_EXPOSURE_MODE = 1           # auto_exposure menu: 1 = Manual Mode
SETTLE_FRAMES = 70                 # ~2.3 s at 30 fps for the automatics to converge
# Failure to set these aborts; anything else only warns.
ESSENTIAL_CONTROLS = {"auto_exposure", "white_balance_automatic"}
DARK, BRIGHT = 50, 200             # warn outside this mean-grey range


def v4l2_set(dev, **controls):
    """Set controls one at a time, in order, retrying each once.

    One-at-a-time because a batched --set-ctrl fails as a whole if any single
    control is rejected, and the retry absorbs the brief USB resets these
    webcams do on a marginally powered hub.
    """
    for k, v in controls.items():
        for attempt in range(2):
            r = subprocess.run(["v4l2-ctl", "-d", dev, f"--set-ctrl={k}={v}"],
                               capture_output=True, text=True)
            if r.returncode == 0:
                break
            time.sleep(0.5)
        else:
            msg = (f"could not set {k}={v} on {os.path.basename(dev)}: "
                   f"{(r.stderr or r.stdout).strip()} (camera reset? check the USB "
                   f"hub's power)")
            if k in ESSENTIAL_CONTROLS:
                raise RuntimeError(msg)
            print(f"WARNING: {msg}")


def v4l2_get(dev, name):
    out = subprocess.run(["v4l2-ctl", "-d", dev, f"--get-ctrl={name}"],
                         check=True, capture_output=True, text=True).stdout
    return int(out.split(":")[1].strip().split()[0])


def calib_frame_size(default=(640, 480)):
    """Frame size the pipeline actually streams at (the calibration's).

    Settling must happen at that size: the same controls gave a ~3x
    different brightness at 352x288 vs 640x480 on this rig (2026-12-11).
    """
    try:
        import numpy as np
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "stereo_calibration.npz")
        h, w = np.load(p)["Left_Map1"].shape[:2]
        return int(w), int(h)
    except Exception:
        return default


def settle_and_freeze(devs, quiet=False, size=None):
    """Run the automatics on `devs` (streaming together, at the pipeline's
    frame size) until they converge, then freeze them. Returns mean grey
    per device after freezing.

    size: the frame size the caller will actually stream at. Defaults to the
    calibration's; record_session.py passes its capture size when it records
    at 640x480 through mode_map.json, since brightness differs per mode."""
    import cv2
    import numpy as np
    w, h = size or calib_frame_size()
    for dev in devs:
        v4l2_set(dev, **FIXED_CONTROLS)
        v4l2_set(dev, auto_exposure=AUTO_EXPOSURE_MODE, white_balance_automatic=1)
    caps = []
    try:
        for dev in devs:
            cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                raise RuntimeError(f"failed to open {dev}")
            caps.append(cap)
        for _ in range(SETTLE_FRAMES):
            for cap in caps:
                cap.read()
        for dev in devs:
            # Order matters: freeze white balance, then exposure. Do NOT write
            # exposure_time_absolute or white_balance_temperature (see top).
            v4l2_set(dev, white_balance_automatic=0)
            v4l2_set(dev, auto_exposure=MANUAL_EXPOSURE_MODE)
        for _ in range(10):
            for cap in caps:
                cap.read()
        means = []
        for cap in caps:
            vals = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean()
                    for ok, f in (cap.read() for _ in range(4)) if ok]
            means.append(float(np.mean(vals)) if vals else 0.0)
    finally:
        for cap in caps:
            cap.release()
    return means


def apply_settings(settings=None, quiet=False, size=None):
    """Keep both cameras locked. Returns True if they are locked.

    size: frame size to settle at (default: the calibration's).

    A camera still in manual mode keeps its frozen exposure; only the fixed
    controls are re-applied. A camera found back on automatic (USB reset,
    power cycle) is re-settled and re-frozen.
    """
    if settings is None:
        if not os.path.exists(SETTINGS_FILE):
            if not quiet:
                print(f"NOTE: no {os.path.basename(SETTINGS_FILE)} -- cameras left "
                      f"on automatic exposure. Run lock_cameras.py to lock them.")
            return False
        with open(SETTINGS_FILE) as f:
            settings = json.load(f)
    if settings.get("method") != "settle_freeze":
        if not quiet:
            print("NOTE: camera_settings.json is from the old exposure-writing "
                  "method -- run lock_cameras.py once to re-lock. Leaving the "
                  "cameras as they are.")
        return False
    # Always re-settle both cameras. A camera reset by the hub (observed
    # 2026-12-11, "reset_resume") comes back REPORTING manual mode, but the
    # driver has re-written exposure_time_absolute -> black frames. Checking
    # the mode cannot detect that, so each script start re-freezes (~2.5 s).
    means = settle_and_freeze([LEFT_DEV, RIGHT_DEV], size=size)
    if not quiet:
        print(f"Camera settings locked (exposure and white balance frozen; "
              f"mean grey L={means[0]:.0f} R={means[1]:.0f})")
    if min(means) < DARK:
        print(f"WARNING: a camera is dark after locking (L={means[0]:.0f} "
              f"R={means[1]:.0f}) -- add light or check the lens.")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--apply", action="store_true", help="re-apply saved settings")
    g.add_argument("--show", action="store_true", help="print current controls")
    g.add_argument("--auto", action="store_true", help="restore automatic modes")
    args = ap.parse_args()

    if args.show:
        for side, dev in (("LEFT", LEFT_DEV), ("RIGHT", RIGHT_DEV)):
            print(f"--- {side}")
            print(subprocess.run(["v4l2-ctl", "-d", dev, "--list-ctrls"],
                                 capture_output=True, text=True).stdout)
        return
    if args.auto:
        for dev in (LEFT_DEV, RIGHT_DEV):
            v4l2_set(dev, auto_exposure=AUTO_EXPOSURE_MODE, white_balance_automatic=1)
        print("Cameras back on automatic exposure and white balance.")
        return
    if args.apply:
        sys.exit(0 if apply_settings() else 1)

    w, h = calib_frame_size()
    print(f"Settling automatic exposure/white balance at {w}x{h}, then freezing "
          f"(rig must be in its recording lighting)...")
    means = settle_and_freeze([LEFT_DEV, RIGHT_DEV])
    for side, m in zip(("left", "right"), means):
        flag = ""
        if m < DARK:
            flag = "  <- dark: add light"
        elif m > BRIGHT:
            flag = "  <- very bright"
        print(f"  {side:5s}: mean grey {m:.0f}{flag}")
    if min(means) > 0 and max(means) / min(means) > 1.3:
        print("  NOTE: left/right brightness differ by >30% -- check both lenses "
              "see similar light (no lamp straight into one).")
    settings = {"method": "settle_freeze", "fixed": FIXED_CONTROLS,
                "frame_size": [w, h],
                "frozen_mean_grey": {"left": round(means[0], 1),
                                     "right": round(means[1], 1)},
                "locked_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(SETTINGS_FILE, "w") as f:
        json.dump(settings, f, indent=2)
    print(f"Saved to {SETTINGS_FILE}. Re-run this whenever the lighting changes.")


if __name__ == "__main__":
    main()
