#!/usr/bin/env python3
"""Single shared clock for cross-sensor timestamp alignment.

WHY THIS MODULE EXISTS
    The stereo webcams, the Pi Camera, and the MPU-6500 IMU are three
    independent capture processes (possibly started seconds apart, from
    separate SSH sessions). Their recordings are useless together unless
    every sample -- a webcam frame, a Pi Camera frame, an IMU reading --
    is stamped from the exact same clock. If each script called time.time()
    on its own that would still technically be "the same clock" (the Pi has
    one system clock), but there would be no shared marker to prove they
    were all part of the same recording run, and no single place to change
    the clock source later (e.g. to CLOCK_MONOTONIC) without editing three
    scripts. now() is that one place; every logger in sensors/ imports it
    instead of calling time.time() directly.

WALL CLOCK, NOT MONOTONIC
    time.time() (epoch seconds) is used deliberately, matching the
    convention already used in diagnostics/dual_capture_test.py. This
    makes timestamps directly human-readable and directly comparable
    across process restarts, at the cost of being vulnerable to NTP
    step-corrections mid-recording. The Pi Zero 2 W has no RTC and no
    reliable network time source by default, so a session start marker
    (below) records what the clock read at t=0 -- if a jump is suspected,
    compare that marker against another wall-clock reference after the
    session.

SESSION FILE
    A session is just a JSON file recording when a recording run began.
    Any of the three capture scripts can create it (first one wins); the
    others attach to the existing one. This gives every log an
    unambiguous "elapsed seconds since session start" column, which is
    what you actually plot/merge on -- not raw epoch time.

DEPLOYMENT NOTE
    Deployed flat into the Pi's home directory alongside the other
    scripts (see README), so `import sync_clock` resolves there.
"""
import json
import os
import subprocess
import time

DEFAULT_SESSION_FILE = os.path.expanduser("~/vie_session.json")


def now():
    """The one clock every sensor logger should call. See module docstring."""
    return time.time()


def ntp_synchronized():
    """True/False if the system clock is NTP-disciplined, None if unknown.

    WHY THIS MATTERS ON THIS BOARD
        The Pi Zero 2 W has no battery-backed RTC (`timedatectl` reports
        "RTC time: n/a"). With no network at boot the kernel resumes the
        clock from the last shutdown time, so time.time() returns a
        plausible-looking but WRONG epoch -- silently. Every epoch_time in
        a log recorded in that state is fiction, and nothing about the
        numbers looks unusual.

        This is not fixable in software; the honest response is to record
        whether the clock was trustworthy at session start so the log
        carries its own provenance. elapsed_s (relative to session start)
        stays valid either way -- only absolute epoch time is affected.
    """
    try:
        out = subprocess.run(
            ["timedatectl", "show", "-p", "NTPSynchronized", "--value"],
            capture_output=True, text=True, timeout=5)
        val = out.stdout.strip().lower()
        if val in ("yes", "true"):
            return True
        if val in ("no", "false"):
            return False
    except (OSError, subprocess.SubprocessError):
        pass
    # Fallback: systemd-timesync drops this file once it has synced.
    if os.path.exists("/run/systemd/timesync/synchronized"):
        return True
    return None


def create_session(path=DEFAULT_SESSION_FILE, force=False):
    """Write a new session marker, or return the existing one.

    force=True always starts a fresh session (use when you deliberately
    want a new recording run, not to attach to a stale leftover file).
    """
    if not force and os.path.exists(path):
        return load_session(path)
    synced = ntp_synchronized()
    session = {
        "session_id": time.strftime("%Y%m%dT%H%M%S", time.localtime()),
        "start_epoch": now(),
        # Provenance for every timestamp in this session -- see
        # ntp_synchronized(). None means "could not determine".
        "ntp_synchronized": synced,
    }
    with open(path, "w") as f:
        json.dump(session, f, indent=2)
    if synced is not True:
        state = "NOT synchronized" if synced is False else "UNKNOWN"
        print(f"WARNING: system clock is {state} (no RTC on this board).\n"
              f"         Absolute epoch_time values in this session may be "
              f"wrong by hours or more.\n"
              f"         elapsed_s is still valid -- it is relative to "
              f"session start.\n"
              f"         Fix: connect the Pi to a network and wait for NTP "
              f"(check `timedatectl`).")
    return session


def load_session(path=DEFAULT_SESSION_FILE):
    """Attach to a session another script already started.

    Raises FileNotFoundError with a clear message if no session exists yet
    -- callers should create one (e.g. via create_session) rather than
    silently starting an unsynced recording.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No session at {path}. Start one first: "
            f"python3 sync_clock.py --start")
    with open(path) as f:
        return json.load(f)


def elapsed(session):
    """Seconds since this session began, using the shared clock."""
    return now() - session["start_epoch"]


if __name__ == "__main__":
    import sys

    if "--start" in sys.argv:
        session = create_session(force=True)
        print(f"Started session {session['session_id']} "
              f"at epoch {session['start_epoch']:.3f} -> {DEFAULT_SESSION_FILE}")
        print(f"Clock: NTP synchronized = {session.get('ntp_synchronized')}")
    else:
        try:
            session = load_session()
            print(f"Active session {session['session_id']}, "
                  f"started {elapsed(session):.1f}s ago")
            print(f"Clock at session start: NTP synchronized = "
                  f"{session.get('ntp_synchronized')}")
        except FileNotFoundError as e:
            print(e)
            sys.exit(1)
