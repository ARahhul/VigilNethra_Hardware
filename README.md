# Stereo Depth Camera (Raspberry Pi)

A dual-USB-camera **stereo vision rig** running on a Raspberry Pi that measures the
real-world distance to an object from two side-by-side camera images — the same
principle your two eyes use to perceive depth.

The project takes you from two raw, uncalibrated USB webcams all the way to a
**metric depth estimate**, and then to a synced multi-sensor recording:

```
capture chessboard pairs -> calibrate + rectify -> verify alignment
    -> measure depth -> record depth+IMU+video -> annotate the log
```

> **Documentation map**
> - **README.md** (this file) — how to run each stage, hardware, and install.
> - **[PRINCIPLES.md](PRINCIPLES.md)** — the *what* and *why*: the theory, tools, and methods, with flowcharts and block diagrams.
> - **[PROJECT_EXPLAINED.md](PROJECT_EXPLAINED.md)** — a full, line-by-line walkthrough of every script and decision, with diagrams.

---

## Record a drive and upload it

The rig records a drive with every sensor on one clock, and turns it into two
files that the [VigilNetra site](https://github.com/ARahhul/VIE-) reads directly.

**1. Record**, on the Pi:

```bash
python3 record_incident.py --seconds 60 --tag test
```

Both webcams at 640×480 and 30 fps, the motion sensor at 100 Hz, GPS, and the
impact switches. When it stops, `export_incident.py` runs by itself. That takes
about 1 to 3 times as long as the recording.

**2. Download**, from any phone or laptop on the same Wi-Fi: open
`http://<pi-ip>:8080`. Each drive has a player and two buttons.

| File | What is in it |
|------|---------------|
| `<name>_video.mp4` | Left webcam, H.264, 15 fps, plays in real time |
| `<name>_sensor_log.json` | Acceleration (m/s²), GPS, measured distance ahead (`depth_m`) and switch hits (`impact_switch`). `t = 0` is the first video frame |

**3. Upload** both files on the site. If a switch was hit, leave the accident
time empty: the site reads it from the log. If nothing was hit, the site asks
for the time.

The page is read-only and has no password: anyone on the same Wi-Fi can watch
and download the recordings. To start it at boot, add this to `crontab -e`:

```
@reboot sleep 5; cd /home/vie && /usr/bin/python3 pi_web.py >> /home/vie/pi_web.log 2>&1
```

**A distance is left out rather than guessed.** There is no reading when the
surface is too plain or too close (under about 0.3 m), when the matches
disagree, or when the two pictures no longer line up row by row because a
webcam has moved.

**A webcam turned purely sideways is not noticed.** One degree changes a
distance of 0.5 m by about 10%, and farther ones by more. Fix both webcams
firmly, and check with a tape ([Stage 4](#stage-4--measure-depth)) after a knock.

Distances are not final yet: the webcams still need the checkerboard
calibration at their new spacing (Stages 1 to 4 below).

Checks that need no hardware: `python3 test_incident.py` and
`python3 test_calibration.py`.

---

## Quick start — running the pipeline

> Stages 1 and 2 and the tape check in Stage 4 are for the current rig (webcams
> 10.3 cm apart, 640×480). The rest was written for the first, wide rig (73.6 cm,
> 352×288): the steps are the same today, the distances and ranges it quotes are
> not. See [Hardware](#1-hardware) for the current rig.

Everything runs **on the Pi**, headless over SSH, from the home directory (see
[Software setup](#2-software-setup) below to get there first). Run these stages
**in order** — each one produces the input the next stage needs.

### Stage 0 (once) — identify which camera is which

```bash
python3 lr_identify.py
# Cover ONE lens when prompted; the port whose brightness drops is that lens.
```

### Stage 1 — take the checkerboard pictures

1. Straighten both webcams and fix them for good. A calibration is only valid
   until one of them moves.
2. On a laptop with a flat screen, open `http://<pi-ip>:8080/board`, press
   "Full screen" and turn the brightness up. If the page does not open, start it
   on the Pi with `python3 pi_web.py`.
3. See how the webcams point. This saves nothing:

   ```bash
   python3 capture_calibration_pairs.py --aim
   ```

4. Still in full screen, measure the line under the board in millimetres. A 1%
   error here is a 1% error in every distance. Then start, with your own number:

   ```bash
   python3 capture_calibration_pairs.py --across-mm 242
   ```

The page now shows what to do next, what each webcam sees and how many pictures
are saved. Move the rig or the laptop, then hold still until it beeps. It takes
32 pictures, in about 5 minutes. `Ctrl+C` stops early. The pictures go to
`./calib_pairs/`; an earlier set is moved aside first.

### Stage 2 — calibrate + rectify

```bash
python3 run_stereo_calibration.py              # about 2.5 minutes on the Pi
python3 run_stereo_calibration.py --dry-run    # only shows the result
```

Works out both lenses, how the webcams sit, and how far the laptop screen is
bent. Pairs that do not fit the others are left out, at most one in five. It
writes **`stereo_calibration.npz`** (intrinsics, extrinsics, rectification maps,
Q matrix) and keeps the previous one in `./archive/`.

| Line in the result | What to look for |
|------|--------|
| `rows` | Under 0.3 px on average. More means a webcam moved or the board was not still |
| `spacing` | Must agree with a ruler held between the two lenses (10.3 cm). If not, the line under the board was measured wrong |
| `uncertainty` | The distance error to expect at 0.5, 1 and 2 m. It cannot see a wrong measurement of the board: the tape check in Stage 4 can |

### Stage 3 — verify rectification

```bash
python3 rectify_check.py
```

- Captures a **fresh** pair, applies the maps, and writes side-by-side +
  red/green overlay images with horizontal reference lines.
- Correct rectification = the same physical feature sits on the **same row** in
  both images.

Quantify it (no eyeballing):

```bash
python3 measure_vertical_offset.py   # ORB + RANSAC; mean vertical offset should be ~0 px
```

### Stage 4 — measure depth

**Check against a tape**, after every calibration. Open
`http://<pi-ip>:8080/dots` full screen on the laptop, put it square-on to the
rig in the middle of the view, and measure from the front of the webcams to the
screen:

```bash
python3 depth_correction.py measure --true 1.000   # repeat at 0.5, 0.75, 1.5 and 2 m
python3 depth_correction.py fit
```

`fit` corrects what the calibration left behind, but only if that clearly helps
at distances it was not given. Recordings use the correction by themselves.

**A single test picture**, with the older StereoBM matcher:

```bash
python3 disparity_test.py <known_distance_cm>
# e.g. place a textured object at a measured 80 cm:
python3 disparity_test.py 80
```

- Computes a StereoBM disparity map, converts to metric depth via the Q matrix,
  and reports the estimated distance at the frame centre (plus error vs the known
  distance you passed).
- **Range with the 73.6 cm baseline:** near limit ~2.3 m (set by
  `numDisparities=128`), far end usable to ~15 m in principle — but **only 2.6 m
  has been validated by measurement**. Use a **textured** object (not a blank wall
  or repetitive fabric — those give garbage disparity regardless of calibration).

Tune without re-capturing:

```bash
python3 stereobm_sweep.py       # sweep StereoBM params over the last captured pair
python3 reanalyze_depth.py 80   # re-measure the last pair over several candidate ROIs
```

### Stage 5 (optional) — synced depth + IMU recording, with video kept separate

`record_session.py` is the deliverable-shaped version of this: it drives the
stereo pair (Stage 4's depth pipeline) and the MPU-6500 IMU together, on one
shared clock, and produces exactly two outputs — a video file with no log
data mixed into it, and one CSV with a depth+IMU row per sample.

```bash
python3 sync_clock.py --start
python3 record_session.py --seconds 60 --rate 8
python3 record_session.py --seconds 60 --tag hallway15m   # label the run
python3 record_session.py --seconds 60 --no-video         # log only
```

Each run creates its own timestamped folder, so a second run can never
overwrite the first, and everything from one session stays together:

```
~/sessions/20260830T225354_hallway15m/
    depth_imu_log.csv   raw measurements, one row per sample
    clip.h264           Pi Camera footage (no log data mixed in)
    summary.txt         auto-generated -- which rows are trustworthy
```

`summary.txt` is written automatically at the end of every run, so the
interpretation always travels with the raw data (see Stage 6). Pass `--log`
or `--video` explicitly if you need a specific path instead.

- `depth_imu_log.csv` columns: `epoch_time, elapsed_s, depth_m,
  depth_valid_pct, roi_samples, imu_frame_dt_ms, ax_g, ay_g, az_g, gx_dps,
  gy_dps, gz_dps`. `depth_m` is blank when the centred ROI had no usable
  disparity. **`depth_valid_pct` is not a confidence signal** — it does not
  separate good rows from the ~10% gross failures; `roi_samples` does that
  better (see Stage 6).
- `clip.h264` is Pi Camera footage only — the 2 USB webcams stay the stereo
  pair and are never written to disk (used only to compute `depth_m` in
  memory, frame by frame).
- The rig checks at startup that the cameras are not physically swapped, and
  aborts if they are.
- Run `python3 mpu6500.py --calibrate-gyro` once (rig still) to zero the
  gyro's +1.86 °/s Y-axis bias before integrating orientation.
- Loop rate is bounded by StereoBM compute time (~18fps ceiling on this CPU,
  see `pipeline/disparity_test.py`); `--rate` above that just runs as fast
  as the matcher allows.
- `sync_clock.py --start` writes `~/vie_session.json` (session id + start
  epoch) — every logger attaches to it automatically if it already exists.

For sync verification (not everyday use) — logging the IMU or the Pi Camera
frame-by-frame on their own, to prove the shared clock lines samples up
across processes — see `sensors/mpu6500.py` and `sensors/picam_record.py`.

### Stage 6 — make a log safe to hand to an LLM (or a human)

**Do not feed `depth_imu_log.csv` to an LLM raw.** About 10% of depth rows
are gross failures reading ~2x too far, and `depth_valid_pct` does *not*
flag them — a failed row and a good row both sit near 0.5–1.0% coverage.
A reader that does not know this will narrate those spikes as real events
("the object jumped to 6.9m") that never happened.

```bash
python3 describe_session.py depth_imu_log.csv
```

This produces a plain-text account that flags suspect rows by temporal
consistency (good readings repeat to ~3%; failures land 2x away), reports
rig motion from the IMU, and states the rig's measured limitations inline
so they travel with the data instead of being assumed:

```
Depth readings    : 88 usable, 11 suspect, 0 missing
  Distance ... stayed around 2.6m     (range 2.3m–2.6m, std 0.05m)
  stationary  99 rows (100%)
SUSPECT READINGS (do NOT narrate these as real events)
  t=  20.6s  read 6.9m  while neighbours were ~2.6m  [motion: stationary]
```

Suspect rows are **flagged, never deleted** — a genuinely fast-approaching
object would also deviate, which is why IMU motion state is printed
alongside each flag so the difference is judgeable.

### Measured performance

From `diagnostics/depth_metrics.py` (20 trials against a ruler-measured
260cm target), reported honestly as two populations because they behave
differently:

| | All readings | Excluding gross failures |
|---|---|---|
| Mean signed error | +4.9% *(cancellation artefact)* | **−7.5%** |
| RMSE | 97.8 cm | **20.5 cm** |
| AbsRel | 0.184 | **0.075** |
| Spread (CoV) | 35.5% | **2.7%** |
| δ < 1.25 | 90.0% | **100%** |

Read the right-hand column as "what this rig does when it works", and the
10% failure rate as the reason both columns are shown. The −7.5% bias is a
known systematic offset from 2.10px residual rectification error (see
`pipeline/stereo_params.py`); it is deliberately not corrected by a fudge
factor. Temporal median filtering was tested and does **not** fix the
failures — they persist across consecutive frames, so they are
scene-dependent rather than sporadic noise.

---

## 1. Hardware

| Item | Detail |
|------|--------|
| Compute | Raspberry Pi Zero 2 W (armv7l, Debian/Raspbian, kernel 6.18.x) |
| Cameras | 2× identical USB (UVC) webcams, recorded at 640×480 as the JPEGs they send |
| USB | Both cameras on the same USB hub (root device `3f980000.usb`) |
| Baseline | **10.3 cm** between the lenses since 21 Dec 2026, to fit the toy car (73.6 cm in August, ~9.6 cm before that — see note below) |
| Calibration target | Checkerboard of **10×7 squares → 9×6 inner corners**, shown full screen on a flat laptop by the Pi's `/board` page and measured with a ruler each time (in August: 6×5 squares of 26 mm on a 10.2in iPad) |
| Motion sensor | MPU-6500 at I²C address 0x68 (SDA pin 3, SCL pin 5) |
| GPS | NEO-6M on the header UART, 9600 baud (GPS TX → pin 10, GPS RX → pin 8) |
| Impact switches | One lever limit switch per side, COM to the GPIO and NO to ground. Front GPIO17 (pin 11) and back GPIO27 (pin 13) are wired; left GPIO22 (pin 15) and right GPIO23 (pin 16) are planned |
| SIM module | SIM800L, planned |

Pins and ports are set in one file, `sensors/hw_config.py`.

> **Why the baseline was changed in August:** `disparity(px) = focal_length(px) × baseline / distance`.
> At the original ~9.6cm baseline, a 15m-distant object produces only ~2.5px
> of disparity — physically unresolvable, not a tuning problem. Widening
> to ~75-80cm brings 15m back into a workable ~20px of disparity, at the cost
> of a much smaller close-range overlap zone: both cameras' fields of view
> only fully overlap past **~0.9m**, which is why the calibration target
> shrank (a printed board's squares would be unreadably small at that
> distance).
> **The old `stereo_calibration.npz` is invalid the moment the cameras move**
> — Stage 1+2 must be re-run at the new spacing before Stage 4 depth numbers
> mean anything again.

**Confirmed camera → port mapping** (verified by covering one lens and watching brightness — see `diagnostics/lr_identify.py`):

| Role | USB hub port | Device path |
|------|--------------|-------------|
| **LEFT** | 1.4 | `/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.4:1.0-video-index0` |
| **RIGHT** | 1.2 | `/dev/v4l/by-path/platform-3f980000.usb-usb-0:1.2:1.0-video-index0` |

> ⚠️ The device paths live in **one file**, `pipeline/rig_devices.py`. They are
> keyed to the *physical USB port*, not the camera, so they stay stable across
> reboots — **but if you move a camera to a different port, re-run
> `lr_identify.py` and update that file.**

---

## 2. Software setup

The pipeline runs **on the Pi**, headless, over SSH (no display required).

### 2.1 System packages

```bash
sudo apt update
sudo apt install -y python3 python3-pip python3-opencv v4l-utils
```

`v4l-utils` gives you `v4l2-ctl` for inspecting what resolutions/formats the
cameras actually support.

For the optional MPU-6500 / Pi Camera stage (`sensors/`), also install:

```bash
sudo apt install -y python3-smbus2 python3-picamera2 rpicam-apps i2c-tools
sudo raspi-config nonint do_i2c 0   # enable I2C, then reboot once
```

### 2.2 Python packages

OpenCV and NumPy are the only two dependencies. If you prefer pip over the apt
OpenCV build:

```bash
pip3 install numpy opencv-python
```

Verify OpenCV can see the cameras:

```bash
v4l2-ctl --list-devices
v4l2-ctl -d /dev/v4l/by-path/platform-3f980000.usb-usb-0:1.3:1.0-video-index0 --list-formats-ext
```

> **Resolution note:** 320×240 is *not* a supported discrete MJPEG size on these
> cameras. The first rig used **352×288**; recordings are now **640×480**, which
> cuts the depth error of a one-pixel mismatch by about 45%. A 352×288
> calibration still works: 352×288 is the whole 640×480 picture, squeezed, and
> `mode_map.py` holds the exact scaling.

### 2.3 Get the code onto the Pi

This repo holds the archived copy. To deploy to the Pi, copy the pipeline scripts
into the home directory (they expect to run from a directory that also contains
`calib_pairs/` and `stereo_calibration.npz`):

```bash
scp pipeline/*.py diagnostics/*.py diagnostics/*.sh sensors/*.py web/*.py tests/*.py vie@<pi-ip>:~/
```

---

## 3. Principles this project follows

The full theory (with diagrams) lives in [PRINCIPLES.md](PRINCIPLES.md); the
short version, as it shows up in the code:

- **Single source of truth for tuning.** StereoBM settings and the disparity→depth
  math live in one place (`pipeline/stereo_params.py`) and every script imports
  them, so a diagnostic tool can never quietly drift from what the real pipeline
  runs.
- **Measure, don't assume.** Camera ports, baseline, square size, and the
  0.3–2 m usable depth range are all *measured* values, not datasheet guesses —
  see `docs/session_log_summary.txt` for the raw findings behind them.
- **Headless-first.** No `imshow`/GUI dependency anywhere — every diagnostic
  writes annotated images to disk instead, because the Pi is only ever reached
  over SSH.
- **Reject bad data before it costs you a re-shoot.** Calibration scores every
  view's own reprojection error and drops the worst outliers automatically,
  rather than silently averaging in a bad chessboard pose.
- **Every non-default knob has a measured reason.** Thread counts, filter
  toggles, and memory trade-offs (e.g. `--low-mem`, `--wls`) are opt-in flags
  backed by numbers in the script docstrings, not defaults changed on a hunch.

---

## 4. Folder layout

```
Hardware/
├── README.md                    <- this file (run steps first, then setup)
├── PRINCIPLES.md                <- theory, tools, methods, diagrams
├── PROJECT_EXPLAINED.md         <- full detailed walkthrough
├── pipeline/                    <- the 4 core stages, run in order
│   ├── capture_calibration_pairs.py   (Stage 1)
│   ├── run_stereo_calibration.py      (Stage 2)
│   ├── calib_board.py                 (finding the checkerboard, for Stages 1 and 2)
│   ├── rectify_check.py               (Stage 3)
│   ├── disparity_test.py              (Stage 4)
│   ├── stereo_params.py               (shared matcher config + depth math)
│   ├── depth_engine.py                (the distance ahead, computed one way everywhere)
│   ├── camera_io.py                   (both webcams, opened once and kept open)
│   ├── rig_devices.py                 (which USB port is left and right)
│   ├── lock_cameras.py                (freeze exposure and white balance)
│   ├── mode_map.py                    (352×288 calibration on 640×480 pictures)
│   ├── realign_far.py                 (undo a small camera nudge from a far view)
│   ├── selfcal_extrinsics.py          (camera angles from ordinary scenes)
│   ├── depth_correction.py            (accuracy against a tape measure)
│   └── depth_view.py                  (picture of what the depth sees)
├── diagnostics/                 <- exploratory + verification tools
│   ├── lr_identify.py                 (which camera is which)
│   ├── dual_capture_test.py           (fps / inter-camera skew)
│   ├── threaded_capture_test.py       (threaded capture experiment)
│   ├── solo_capture_test.py           (single-camera fps baseline)
│   ├── diagnose_pairs.py              (flag bad calibration pairs, older 9×7 board)
│   ├── draw_corners.py                (visualise corner detection, older 9×7 board)
│   ├── measure_vertical_offset.py     (quantify rectification quality)
│   ├── stereobm_sweep.py              (StereoBM parameter sweep)
│   ├── reanalyze_depth.py             (re-measure depth over ROIs)
│   └── run_test.sh                    (capture test + memory logging)
├── sensors/                      <- recording, and every sensor besides the webcams
│   ├── record_incident.py             (record a drive: webcams, IMU, GPS, switches)
│   ├── export_incident.py             (turn it into the two files the site reads)
│   ├── hw_config.py                   (every pin and port)
│   ├── impact_monitor.py              (impact switches)
│   ├── gps_reader.py                  (NEO-6M)
│   ├── sim_modem.py                   (SIM800L, not wired yet)
│   ├── test_hardware.py               (check each part on its own)
│   ├── sync_clock.py                  (shared wall-clock session, everything stamps off this)
│   ├── record_session.py              (Stage 5: depth+IMU log + separate video file)
│   ├── mpu6500.py                     (I2C IMU driver + CSV logger)
│   └── picam_record.py                (CSI camera recorder + per-frame timestamp log)
├── web/
│   └── pi_web.py                      (watch and download recordings over Wi-Fi)
├── tests/
│   ├── test_calibration.py            (calibration tools and webcam pairing, no hardware needed)
│   └── test_incident.py               (recorder, exporter and page, no hardware needed)
└── docs/
    └── session_log_summary.txt        (Pi diagnostics findings, 2026-08-19)
```

> **Runtime artifacts** (not stored in git): `calib_pairs/`,
> `stereo_calibration.npz`, and the various `*.png` output images all live on the
> Pi and are produced by the scripts as you run them.

---

## 5. Quick troubleshooting

| Symptom | Likely cause / fix |
|---------|--------------------|
| `failed to open <dev>` | Wrong device path, or camera on a different port — re-run `lr_identify.py`. |
| First frame stalls ~300–400 ms | Known one-time USB stream-negotiation reset. All scripts discard the first 10 warmup frames to absorb it. |
| Calibration warns about the spacing | The line under the board was measured wrong, or not in full screen. Measure again and repeat Stage 1. |
| Calibration warns about the rows | A webcam moved between two pictures, or the board was not still. Fix both webcams and repeat Stage 1. |
| Depth "No valid samples" | Object untextured, out of the 0.3–2 m range, or not centred. Use a textured target; try `reanalyze_depth.py`. |
| Low fps (~8–14) | Known, not yet root-caused (see `docs/session_log_summary.txt`). Irrelevant for static calibration; revisit for real-time depth. |
