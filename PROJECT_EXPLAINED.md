# The Whole Project, Explained

This is the complete, leave-nothing-out walkthrough — written so that someone who
has never seen the project can understand **every script, every constant, and every
decision**. If you only want to run it, read **[README.md](README.md)**. If you
want the theory and diagrams at a glance, read **[PRINCIPLES.md](PRINCIPLES.md)**.
This document is the deep dive.

---

## Table of contents

1. [What we are building and why](#1-what-we-are-building-and-why)
2. [How stereo depth works (the intuition, then the math)](#2-how-stereo-depth-works)
3. [The hardware, in detail](#3-the-hardware-in-detail)
4. [The pipeline, stage by stage](#4-the-pipeline-stage-by-stage)
   - [Stage 1 — Capture calibration pairs](#stage-1--capture-calibration-pairs)
   - [Stage 2 — Calibrate and rectify](#stage-2--calibrate-and-rectify)
   - [Stage 3 — Verify rectification](#stage-3--verify-rectification)
   - [Stage 4 — Disparity and depth](#stage-4--disparity-and-depth)
   - [Stage 5 — Multi-sensor recording](#stage-5--multi-sensor-recording)
   - [Stage 6 — Making a log safe to read](#stage-6--making-a-log-safe-to-read)
5. [The diagnostic toolbox](#5-the-diagnostic-toolbox)
6. [The calibration file, field by field](#6-the-calibration-file-field-by-field)
7. [War stories: bugs found and fixed](#7-war-stories-bugs-found-and-fixed)
8. [Glossary](#8-glossary)

---

## 1. What we are building and why

A **stereo depth camera**: two ordinary USB webcams bolted a fixed distance apart,
plus software that turns their two images into a **distance measurement** ("that
object is 2.4 m away"). It's the same trick your eyes and brain use — compare two
slightly different views and infer depth from how much things shift.

Around that core sits a **recording system**: an MPU-6500 IMU (accelerometer +
gyroscope) and a Raspberry Pi Camera, all stamped against one shared clock so a
depth reading, an inertial sample, and a video frame can be lined up afterwards.
The deliverable is not a single number — it is a session you can go back and
reason about.

Why build it from webcams instead of buying a depth sensor? Because it teaches the
full computer-vision pipeline end to end: camera I/O, lens calibration, epipolar
geometry, stereo matching, multi-sensor time sync, and the honest accounting of
where the measurement stops being trustworthy.

That last part is not decoration. About **10 % of this rig's depth readings are
gross failures** that look exactly like valid data, and the header column that
appears to be a confidence signal does not separate them. A large part of this
document is about how that was found and what the system does about it.

---

## 2. How stereo depth works

### 2.1 The intuition

Hold a finger up and blink one eye, then the other. Your finger jumps left/right
against the background. Move it closer — it jumps more. That "jump" is
**disparity**. Big jump = close. Small jump = far.

### 2.2 The math

For two cameras that are perfectly side by side (same orientation, offset only
horizontally), a 3-D point projects to column `xL` in the left image and `xR` in
the right. Their difference is disparity:

```
disparity  d = xL − xR      (in pixels, always ≥ 0 for real points)

               f · B
depth   Z  =  ───────
                 d
```

- `f` = focal length in **pixels** (comes from calibration).
- `B` = baseline in **metres** (0.7356 m here).
- `Z` = distance to the point in **metres**.

### 2.3 Why we can't just do this on raw images

Two problems make raw webcam images unusable for that formula:

1. **Lens distortion.** Real lenses bend straight lines (barrel/pincushion).
   Uncorrected, a "pixel column" isn't where the math thinks it is.
2. **The cameras aren't perfectly aligned.** In reality the two cameras are
   slightly rotated and vertically offset relative to each other. So a point in
   the left image is *not* on the same row in the right image — you'd have to
   search the whole 2-D image to find its match.

**Calibration** solves (1) by measuring each lens's distortion. **Rectification**
solves (2) by warping both images so that matching points always land on the
**same row** — collapsing the match search from 2-D to a fast 1-D scan along a row.
That 1-D scan is exactly what a stereo block matcher does.

```mermaid
flowchart LR
    RAW["Raw L/R images<br/>distorted, misaligned"] --> UND["Undistort<br/>(remove lens bending)"]
    UND --> RECT["Rectify<br/>(row-align the two views)"]
    RECT --> MATCH["1-D block match<br/>along each row -> disparity"]
    MATCH --> DEPTH["Q matrix -> depth in metres"]
    style DEPTH fill:#2d6a4f,color:#fff
```

---

## 3. The hardware, in detail

- **Compute:** Raspberry Pi Zero 2 W (ARMv7l, 4 cores, **424 MB RAM**, no RTC).
- **Two identical USB (UVC) webcams** (ZEB LIVE PRO) on a **single shared USB hub**
  (root device `3f980000.usb`). Sharing one bus is the source of a couple of
  quirks documented below (a startup stall, and an fps ceiling).
- **Baseline = 73.56 cm** between lens centres, recovered by calibration and
  cross-checked against a tape measure (~75 cm). This single number sets the
  usable depth range.
- **Raspberry Pi Camera (OV5647)** on the CSI ribbon — records video only, and is
  **not** part of the stereo pair.
- **MPU-6500 IMU** on I²C at address `0x68`: 3-axis accelerometer (±2 g) and
  gyroscope (±250 °/s). Wired VCC→pin 1 (3.3 V), GND→pin 6, SDA→pin 3 (GPIO 2),
  SCL→pin 5 (GPIO 3).
- **Calibration target:** a chessboard displayed **full-screen on a 10.2 in iPad**
  (7th/8th/9th gen share this panel), **6×5 squares → 5×4 inner corners** (20
  points per image), square size **26 mm**, **measured with a ruler against the
  screen** rather than computed from the rated PPI.

### Why the baseline was rebuilt from 9.6 cm to 73.6 cm

The original rig had a ~9.6 cm baseline and an honest working range of 0.3–2 m.
Reaching 15 m is not a tuning problem — it is arithmetic:

| Baseline | Disparity at 15 m | Usable? |
|---|---:|---|
| 9.6 cm | 2.5 px | No — below the noise floor |
| 73.6 cm | 19.6 px | Yes |

The cost is at the near end. Two cameras 73.6 cm apart do not see the same scene
until roughly **0.9 m** away, so anything closer is invisible to one of them.
Widening the baseline trades near range for far range; nothing else does.

This rebuild is also why the calibration target changed. At the ~1–1.5 m standoff
now needed for both fields of view to overlap, the old printed board's 26.67 mm
squares would be a handful of pixels across and undetectable — hence a physically
larger, coarser board with fewer corners per view (20 vs 48), compensated by
capturing more views (40 vs 30).

### Camera identity — a real problem, twice

`/dev/video0` and `/dev/video1` can swap on every boot, so the project never uses
them. Instead it uses **`by-path`** names tied to the physical USB port:

| Role | Port | Device path |
|------|------|-------------|
| LEFT | 1.2 | `…usb-0:1.2:1.0-video-index0` |
| RIGHT | 1.3 | `…usb-0:1.3:1.0-video-index0` |

Note these are the **opposite** of what earlier versions of this document said.
`by-path` naming solves boot-order instability, but it binds a role to a *port* —
and when the cameras were remounted at the wider baseline, the camera on port 1.3
ended up physically on the right. Nothing errored; the pipeline simply produced
confident nonsense for an entire session (see [§7.5](#75-the-swapped-cameras)).

Which port is physically left vs right is confirmed empirically by
`lr_identify.py` (cover a lens, watch which port darkens), and is now also
verified automatically at startup by `stereo_params.verify_orientation()`.

---

## 4. The pipeline, stage by stage

Stages 1–4 live in `pipeline/`, Stages 5–6 in `sensors/`. The first four share
the same camera-opening helper:

```python
def open_cam(dev):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)                        # force V4L2 backend
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))    # MJPEG (fits 2 on 1 bus)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)                         # 352
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)                       # 288
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                             # newest frame, no lag
    ...
```

Two details that matter:

- **MJPEG** — raw/YUYV would exceed the shared bus's bandwidth with two cameras;
  MJPEG compresses in-camera so both streams fit.
- **`BUFFERSIZE = 1`** — we always want the *latest* frame, not a stale queued one.
  Critical for keeping the left and right captures close in time.

And the **grab-then-retrieve** pattern (used wherever a synchronized pair matters):

```python
gl = left.grab();  gr = right.grab()      # cheap: latch a frame on BOTH first
ok_l, frame_l = left.retrieve()           # then decode each
ok_r, frame_r = right.retrieve()
```

`grab()` is the fast "snap now" call; `retrieve()` is the slow decode. Grabbing
both *before* decoding either minimizes the time skew between the two cameras.

---

### Stage 1 — Capture calibration pairs

**File:** `pipeline/capture_calibration_pairs.py`

**Goal:** collect ~15–30 image *pairs* of the chessboard in varied poses, so the
calibrator has enough views to solve for the cameras' parameters.

**How it works:**

```mermaid
flowchart TD
    A["Open both cameras (MJPEG 352x288)"] --> B["Warmup: discard 10 frames<br/>(absorb USB startup stall)"]
    B --> C["Grab a synchronized L/R pair"]
    C --> D{"Cooldown elapsed?<br/>(>=1.5s since last save)"}
    D -->|No| C
    D -->|Yes| E{"Both cameras detect<br/>full 8x6 board?"}
    E -->|No| C
    E -->|Yes| F["detected_streak += 1"]
    F --> G{"streak >= 2?<br/>(debounce)"}
    G -->|No| C
    G -->|Yes| H["Save chessboard-L{n}.png / R{n}.png<br/>reset streak, stamp cooldown"]
    H --> I{"saved >= 30?"}
    I -->|No| C
    I -->|Yes| J([Done])
    style J fill:#2d6a4f,color:#fff
```

**Why the clever bits:**

- **Headless, no `imshow`** — you run this over SSH with no display. It auto-saves
  the instant both cameras cleanly see the board, so you don't need to watch a
  screen; you just move the board through poses.
- **Two-frame detection streak** — a single lucky frame mid-motion (blurry, board
  half-out) could pass detection once. Requiring **two consecutive** clean
  detections is a cheap debounce against saving motion-blurred junk.
- **1.5 s cooldown** — stops one physical pose from being saved dozens of times
  while you hold still, keeping the set diverse.
- **`findChessboardCornersSB`** with `CALIB_CB_ACCURACY` — the robust sector-based
  detector; it also validates the **exact corner count** (48) so partial detections
  are rejected.

**Output:** `calib_pairs/chessboard-L{n}.png` and `chessboard-R{n}.png`.

---

### Stage 2 — Calibrate and rectify

**File:** `pipeline/run_stereo_calibration.py`

**Goal:** turn the captured pairs into a full mathematical model of the two
cameras, and precompute the warp tables that row-align them. This is the heart of
the project.

**The five steps inside:**

```mermaid
flowchart TD
    A["Find L/R pairs in calib_pairs/"] --> B["For each pair (streamed):<br/>findChessboardCornersSB<br/>build object points (3-D board coords)"]
    B --> C["calibrateCamera (LEFT)<br/>-> mtxL, distL"]
    B --> D["calibrateCamera (RIGHT)<br/>-> mtxR, distR"]
    C --> E["stereoCalibrate (CALIB_FIX_INTRINSIC)<br/>-> stereo RMS"]
    D --> E
    E --> R{"Score every view.<br/>Does dropping the worst<br/>improve stereo RMS?"}
    R -->|Yes| DROP["drop worst view"]
    DROP --> C
    R -->|No| F["stereoRectify<br/>-> RL, RR, PL, PR, Q"]
    F --> G["initUndistortRectifyMap x2<br/>-> Left_Map1/2, Right_Map1/2"]
    G --> H["np.savez -> stereo_calibration.npz"]
    style H fill:#e76f51,color:#fff
    style R fill:#e9c46a,color:#000
```

**Step by step:**

1. **Build correspondences.** For every pair, detect the 48 corners in both images.
   Build the matching `objp` array — the corners' *known* 3-D positions on the flat
   board, in metres (`8×6` grid × `0.02667 m`). Pairs where detection fails or the
   corner count is wrong are **skipped and reported**.

   Images are read **one pair at a time** and released immediately; only the ~39 KB
   of corner arrays is retained, so image count never affects peak RAM. Note there
   is **no `cornerSubPix` pass** — `findChessboardCornersSB` already returns
   sub-pixel corners, and re-refining them with the classic detector can *degrade*
   SB output.

2. **Per-camera calibration** (`calibrateCamera`, twice). Solves each camera's
   **intrinsics** — focal length, principal point (the camera matrix `mtx`) — and
   its **distortion coefficients** (`dist`). Returns an RMS reprojection error per
   camera (lower = better).

3. **Stereo calibration** (`stereoCalibrate` with **`CALIB_FIX_INTRINSIC`**).
   With each camera's intrinsics now known and *frozen*, this solves for the
   **relationship between the two cameras**: rotation `R` and translation `T`
   (whose length is the baseline), plus the essential/fundamental matrices `E`/`F`.
   Freezing the intrinsics here is critical — see [war stories](#7-war-stories-bugs-found-and-fixed).

4. **Rectification** (`stereoRectify`, `rectify_scale=0`). Computes the rotations
   (`RL`,`RR`) and new projection matrices (`PL`,`PR`) that, when applied, make the
   two image planes coplanar and row-aligned. Also returns **`Q`**, the
   4×4 matrix that maps `(x, y, disparity) → (X, Y, Z)` in metres. `rectify_scale=0`
   crops to the valid region (no black borders).

5. **Remap tables** (`initUndistortRectifyMap`, twice). Bakes "undistort + rectify"
   into fast lookup tables (`Left_Map1/2`, `Right_Map1/2`) so later stages warp a
   frame with a single cheap `cv2.remap`.

Everything is saved into **`stereo_calibration.npz`**.

**6. Per-view outlier rejection** (the step that made the biggest difference).

Calibration fits **all views jointly**, so a single bad pose — motion blur, a
grazing angle, a corner-ordering flip that slipped past capture — pulls the fitted
model away from the truth *for every other view*. The original code fed all pairs
in unconditionally.

Instead, the calibrator now scores each view by its own reprojection error
(`cv2.projectPoints` vs the detected corners), drops the single worst, re-calibrates,
and repeats — **stopping at the first step that doesn't meaningfully improve stereo
RMS**. Dropping views isn't free (fewer views = a less-constrained distortion model),
so it prunes conservatively rather than greedily.

Measured on this rig's existing 30-pair set — no re-capture needed:

| | Before | After |
|---|---:|---:|
| Stereo RMS | 1.4248 | **0.4587** |
| Left RMS | 0.8285 | **0.3678** |
| Right RMS | 1.1048 | **0.3393** |
| Baseline | 9.73 cm | 9.72 cm |
| Views used | 30 | 29 (dropped view 1) |
| Peak RAM | 134.1 MB | **121.8 MB** |

That crossed the calibration from "**> 1.0 means re-shoot**" into "**< 0.5 is good**"
by discarding *one* photo. Use `--no-reject` to restore the old all-views behaviour,
and `--rational` for the 8-coefficient distortion model.

**Reading the output — the built-in sanity checks:**

```
Left  RMS reprojection error: 0.xx
Right RMS reprojection error: 0.xx
Stereo RMS reprojection error: 0.xx      <- < 0.5 good, 0.5-1.0 usable, > 1.0 re-shoot
Baseline (measured from calibration): ~73.6 cm  <- should match your tape measure
```

If the recovered baseline is wildly off (the code once produced **88 cm** from a
bug), the calibration is not trustworthy no matter what the RMS says.

---

### Stage 3 — Verify rectification

**File:** `pipeline/rectify_check.py` (+ `diagnostics/measure_vertical_offset.py`)

**Goal:** *prove* the rectification is correct before trusting any depth. A good
RMS is necessary but not sufficient — you want direct evidence that matching points
land on the same row.

**What it does:**

1. Captures a **fresh** pair (deliberately *not* from the calibration set — using
   calibration images would be marking your own homework).
2. Applies the saved remap tables (`cv2.remap`).
3. Writes three visual aids:
   - `rectified_sidebyside.png` — both rectified images side by side with green
     horizontal reference lines. A feature should sit on the same line in both.
   - `rectified_overlay.png` — left in the **red** channel, right in the **green**
     channel. Perfect vertical alignment shows as clean yellow/grey with **no
     vertical color ghosting**.
   - `fresh_L/R.png` and `rectified_L/R.png` — the raw inputs and warped outputs.

**Then quantify it** (`measure_vertical_offset.py`), because eyeballing isn't proof:

```mermaid
flowchart LR
    A["rectified_L/R.png"] --> B["ORB: detect ~1000 features each"]
    B --> C["BFMatcher (Hamming) + Lowe ratio test"]
    C --> D["findFundamentalMat + RANSAC<br/>reject false matches"]
    D --> E["y_offset = L.y − R.y over inliers"]
    E --> F{{"mean/median ~ 0 px<br/>=> rectification correct"}}
    style F fill:#2d6a4f,color:#fff
```

The **RANSAC step is essential here**: a chessboard's repetitive pattern makes ORB
produce many confident-but-wrong matches between visually identical corners.
RANSAC on the fundamental matrix keeps only the geometrically consistent matches.
If the surviving inliers have a mean vertical offset near 0 px, rows are aligned.

---

### Stage 4 — Disparity and depth

**File:** `pipeline/disparity_test.py` (+ tuning tools `stereobm_sweep.py`,
`reanalyze_depth.py`)

**Goal:** the payoff — measure the distance to a real object and report the error
against a known ground-truth distance.

**Flow:**

```mermaid
flowchart TD
    A["Capture fresh pair + warmup"] --> B["Remap both -> rectified L/R"]
    B --> C["Grayscale both"]
    C --> D["StereoBM.compute (+ post-filters)<br/>-> raw disparity (int16, 1/16 px)"]
    D --> W{"--wls ?"}
    W -->|Yes| WF["right matcher + WLS<br/>edge-aware filter"]
    W -->|No| E
    WF --> E["disp = raw / 16.0"]
    E --> F["depth = Q[2,3] / (Q[3,2]·disp + Q[3,3])"]
    F --> G["depth = |Z|, zero where disp <= 0"]
    G --> H["Sample centre ROI (15% of frame)<br/>reject depth <=0 or >10 m"]
    H --> I["median depth = estimated distance"]
    I --> J{"known distance given?"}
    J -->|Yes| K["report error in cm and %"]
    J -->|No| L["report distance only"]
    style K fill:#2d6a4f,color:#fff
```

**The important details:**

- **StereoBM, not SGBM.** SGBM is more accurate but too slow on this CPU. StereoBM
  is fast block matching — adequate for 0.3–2 m.
- **`numDisparities = 96`** (must be divisible by 16), **`blockSize = 9`** (odd) —
  the value `stereobm_sweep.py` found best. `--wide` restores blockSize 15.
- **Post-filters are on by default.** Plain block matching accepts ambiguous
  matches and emits isolated speckle, which leaks straight into the depth median.
  Four cheap filters fix that at no measurable RAM cost:
  `uniquenessRatio=10` (reject matches not clearly better than the runner-up),
  `speckleWindowSize=100`/`speckleRange=32` (remove isolated disparity islands),
  `disp12MaxDiff=1` (left–right consistency check), and `textureThreshold=10`
  (reject unmatchable flat regions). `--raw` disables them for comparison.
- **`--wls` (opt-in).** opencv-contrib's `ximgproc` edge-aware filter, driven by a
  left+right matcher pair, fills holes and smooths disparity while preserving
  object edges — the biggest quality lever available without changing hardware.
  Costs ~7 MB peak RAM and roughly doubles compute, hence opt-in.
- **Disparity units.** StereoBM returns `int16` in **1/16-pixel** units, so the
  code divides by 16 to get real pixel disparity.
- **Depth via `Q`, without the point cloud.** Depth comes straight from the Q
  coefficients: `Z = Q[2,3] / (Q[3,2]·disp + Q[3,3])`. This is algebraically
  identical to reading `reprojectImageTo3D`'s Z channel, but avoids allocating a
  full `H×W×3` float32 point cloud just to discard two thirds of it. Depth is `|Z|`
  (the sign depends on T's sign convention; magnitude is what's physical), and
  invalid pixels are zeroed rather than left as `inf`/`nan`.
- **Robust ROI sampling.** Rather than trusting a single centre pixel, it takes the
  **median** over a centre 15% ROI and rejects non-physical values (`≤0` or `>10 m`)
  that near-zero disparity can produce at edges.
- **Honesty about range.** Range is set by baseline: at 73.6 cm the near limit is
  ~0.9 m (FOV overlap) / ~2.3 m (`numDisparities`), and 15 m is reachable in
  principle. Only 2.6 m has been empirically validated. Use a
  **textured** object — repetitive/blank surfaces give garbage disparity regardless
  of calibration quality.
- **`--equalize` flag.** A diagnostic that histogram-equalizes both images to test
  whether an L/R brightness mismatch is suppressing matches.
- **`--reuse` flag.** Re-runs the whole depth path on the last saved rectified
  pair instead of capturing — so parameters can be compared with no camera and no
  scene changing underneath you.

**How long a depth measurement takes** (measured on the Pi, 352×288, 4 threads):

| Phase | Time |
|---|---:|
| Rectify (2× `remap`) | 12.9 ms |
| Grayscale (2×) | 1.5 ms |
| **StereoBM compute** | **52.8 ms** ← dominant |
| Disparity → depth | 15.6 ms |
| ROI median | 0.7 ms |
| **Total per frame** | **83.5 ms → 12.0 fps** |
| With `--wls` | 213.0 ms → 4.7 fps |

Running the *script* once takes ~6.5 s camera-free (~7–8 s with capture) — but
**5.8 s of that is `import cv2`**, paid once per process. The depth math is ~1% of
a one-shot run. So depth estimation is fast; process startup is what you feel. A
continuous loop pays the import once and then sustains 12 fps, which sits inside
the 8–14 fps the cameras deliver — meaning capture and compute are roughly
balanced and want to be overlapped on separate threads.

Do not confuse this with **calibration (~91 s)**: that is a one-time, offline,
camera-free setup step, not part of measuring depth.

**Companion tuning tools** (in `diagnostics/`, so you don't re-capture each time):

- `stereobm_sweep.py` — runs several StereoBM parameter sets over the *last captured*
  rectified pair and reports coverage **plus depth spread (std)** in a centred
  ROI. Scoring by coverage alone rewards the wrong answer — disabling the
  filters maximises "valid" pixels by accepting mismatches — so read the std.
- `reanalyze_depth.py <known_cm>` — re-measures the last pair across several
  candidate ROIs (centre, upper band, quadrants…) to find a clean patch of pure
  object surface, instead of assuming dead-centre is safe.

---

### Stage 5 — Multi-sensor recording

`sensors/record_session.py` is the deliverable-shaped stage. It drives the stereo
pair, the IMU and the Pi Camera together and produces exactly two artifacts plus
an interpretation:

```
~/sessions/20260830T225354_hallway15m/
    depth_imu_log.csv   one row per sample: depth + IMU
    clip.h264           Pi Camera footage, no log data mixed in
    summary.txt         written automatically (Stage 6)
```

**The shared clock.** `sensors/sync_clock.py` writes `~/vie_session.json` holding
a session id and `start_epoch`. Every logger stamps against it, so streams
started from separate processes stay alignable. `now()` exists as a single
function so the clock source can be changed in one place.

It also records **`ntp_synchronized`**. This board has no RTC — `timedatectl`
reports `RTC time: n/a` — so if it boots without a network, the kernel resumes
time from the last shutdown and `time.time()` returns a plausible but wrong
epoch, silently. That cannot be fixed in software, so the session file records
whether the clock was trustworthy. `elapsed_s` is valid either way.

**The loop, and a bug it exposed.** Each iteration:

1. grab + rectify a stereo pair (`t_frame`)
2. **read the IMU immediately** (`t_imu`)
3. compute disparity → depth
4. write one row, including `imu_frame_dt_ms = t_imu − t_frame`

Step 2 used to come *after* step 3. Because the StereoBM pass takes ~140 ms, every
IMU sample described the rig ~200 ms after its frame — invisible until
`imu_frame_dt_ms` was actually recorded. Reordering cut mean skew to **46 ms**;
the remainder is camera grab/retrieve/remap and is now visible per row rather
than assumed away.

**The columns:**

| Column | Meaning |
|---|---|
| `epoch_time` | Wall clock — trustworthy only if `ntp_synchronized` was true |
| `elapsed_s` | Seconds since session start — always valid |
| `depth_m` | Median depth in the centred ROI; blank when nothing matched |
| `depth_valid_pct` | Fraction of the frame that matched. **Not a confidence signal** — see below |
| `roi_samples` | Pixels the median was computed over. *This* correlates with trustworthiness |
| `imu_frame_dt_ms` | Measured IMU-vs-frame offset for this row |
| `ax_g … gz_dps` | Accelerometer (g) and gyroscope (°/s), 3 decimals |

**Gyro bias.** At rest the gyro reads **+1.86 °/s on Y** — a stable offset, not
noise. Harmless for instantaneous rates, but ~111° of phantom rotation per minute
if integrated for orientation. `python3 mpu6500.py --calibrate-gyro` averages 500
stationary samples, stores them in `~/mpu6500_bias.json`, and every subsequent
read subtracts them.

### Stage 6 — Making a log safe to read

This stage exists because of an uncomfortable measured fact: **~10 % of depth
readings are gross failures** reading roughly 2× too far, and `depth_valid_pct`
does *not* distinguish them — a failed row and a good row both sit near
0.5–1.0 % coverage.

Handed the raw CSV, any reader — human or LLM — narrates those spikes as real
events ("the object jumped to 6.9 m and came back"). On a 225-row session that
is 19 fabricated events, from a rig that never moved.

`sensors/describe_session.py` (run automatically at the end of every Stage 5 run)
flags them using **temporal consistency**: good readings cluster tightly (CoV
2.5 %), failures land 2× away, so a row deviating sharply from a local rolling
median is suspect. The rolling median deliberately **excludes the row being
tested**, or a failure would drag the very median it is compared against.

A second, corroborating signal is `roi_samples`. Measured on one session: good
rows averaged 138 samples, failures 32, and a threshold of 60 caught 10/10
failures at a cost of 4/51 good rows. It is used only to *support* the temporal
test, never alone — it was fitted on a single session, and a genuinely
low-texture-but-correct reading would also score low.

Crucially, suspect rows are **flagged, never deleted**, and each flag prints the
IMU motion state beside it — because a genuinely fast-approaching object would
also deviate from its neighbours. The output states the rig's measured
limitations inline so they travel with the data rather than being remembered.

---

## 5. The diagnostic toolbox

These live in `diagnostics/`. They aren't part of the day-to-day run, but each one
answered a real question during bring-up and is the evidence behind a pipeline
decision.

| Script | Question it answers | Key finding |
|--------|--------------------|-------------|
| `lr_identify.py` | Which USB port is the left vs right camera? | Cover a lens, watch mean brightness drop. → port 1.3 = LEFT, 1.2 = RIGHT. |
| `dual_capture_test.py` | What fps and inter-camera skew do we get with both cameras? | ~12–14 fps @ 640×480; skew tiny after warmup. |
| `solo_capture_test.py` | Is the fps cap from USB-bus contention or per-frame cost? | Solo fps ≈ threaded-dual fps → *not* pure bus contention. |
| `threaded_capture_test.py` | Does threading the grabs raise fps? | **No** — hypothesis rejected; fps stayed flat. Also watches `dmesg` for USB resets. |
| `run_test.sh` | Does memory grow during long capture? | Wraps a capture test with 1 Hz `free -m` logging to `memlog.txt`. |
| `diagnose_pairs.py` | Which calibration pair is corrupt? | Flags pairs whose per-corner L→R displacement is inconsistent (a corner-ordering flip). |
| `draw_corners.py` | Is corner *ordering* consistent between L and R? | Annotates corner-0 + detection order on sample pairs for visual confirmation. |
| `measure_vertical_offset.py` | Is rectification *actually* correct? | ORB+RANSAC vertical offset ≈ 0 px confirms alignment. |
| `stereobm_sweep.py` | Which StereoBM params give usable disparity? | Found blockSize 9 + relaxed thresholds beat the defaults. |
| `reanalyze_depth.py` | Which ROI gives a clean depth reading? | Sweeps candidate ROIs over the last pair. |

### The fps investigation (a model of honest debugging)

The full story is in `docs/session_log_summary.txt`. In short:

- Observed an fps plateau (~8–14 fps) that *didn't improve* when resolution
  dropped 3× (640×480 → 352×288).
- Hypothesis: Python main-loop serialization is the ceiling → threading should
  help. **Tested with `threaded_capture_test.py`. Rejected** — fps didn't rise.
- Solo camera fps ≈ threaded-dual fps → argues against pure USB-bus contention too.
- **Conclusion:** run-to-run variance dominates; root cause not cleanly isolated
  (candidates: JPEG decode, UVC driver overhead, background load). Explicitly
  **not pursued further**, because calibration uses static single shots where fps
  is irrelevant — it only matters again for a future real-time depth pipeline.

That "we couldn't fully isolate it, here's why it doesn't matter yet" is exactly
how the diagnostics are documented — no false certainty.

---

## 6. The calibration file, field by field

`stereo_calibration.npz` (produced by Stage 2, consumed by Stages 3 & 4):

| Key | Meaning |
|-----|---------|
| `mtxL`, `mtxR` | Per-camera intrinsic matrices (from `calibrateCamera`). |
| `distL`, `distR` | Per-camera lens distortion coefficients. |
| `MLS`, `dLS`, `MRS`, `dRS` | Intrinsics/distortion as returned by `stereoCalibrate` (fixed = same as above). |
| `R`, `T` | Rotation and translation between the two cameras. `‖T‖` = baseline. |
| `E`, `F` | Essential and fundamental matrices (epipolar geometry). |
| `RL`, `RR` | Rectification rotations for left/right. |
| `PL`, `PR` | New projection matrices after rectification. |
| **`Q`** | 4×4 reprojection matrix: `(x, y, disparity) → (X, Y, Z)` in metres. |
| `Left_Map1/2`, `Right_Map1/2` | Precomputed undistort+rectify remap tables (for `cv2.remap`). |

---

## 7. War stories: bugs found and fixed

These are documented in code comments; collected here because they're the most
instructive part of the project.

### 7.1 The 88 cm baseline / RMS 73 blowup

**Symptom:** stereo calibration reported RMS ≈ 73 and a baseline of ~88 cm (on the
original ~9.6 cm rig). Completely unusable.

**Cause:** `getOptimalNewCameraMatrix` produces a *different* camera matrix meant
for use *after* undistortion. It had been paired with the **original** distortion
coefficients and fed into `stereoCalibrate` — a self-inconsistent camera model
(new matrix, old distortion).

**Fix:** pass the camera matrix and distortion coefficients **exactly as
`calibrateCamera` returned them**, together, and use `CALIB_FIX_INTRINSIC`.
`stereoRectify` already provides the crop/alpha control that
`getOptimalNewCameraMatrix` would have been used for, so it isn't needed at all.
(See the long comment in `pipeline/run_stereo_calibration.py`.)

### 7.2 The USB startup stall

**Symptom:** the very first captured frame stalled ~300–400 ms.

**Investigation:** four 60 s runs. The stall fired only at frame 1, never
mid-stream, and **alternated which physical port it hit** (1.3, then 1.2, then 1.2)
→ a shared hub/bus stream-negotiation reset, not a defective camera.

**Mitigation (not a cure):** every capture script **discards the first 10 frames**
before timing/saving. The reset still happens; warmup just ensures it lands inside
the discarded window. Open caveat: this was verified single-threaded; under
threading the interaction is unconfirmed, so `threaded_capture_test.py` watches
`dmesg` for resets.

### 7.3 The resolution that didn't exist

**Symptom:** requesting 320×240 didn't behave.

**Cause:** 320×240 is not a supported *discrete* MJPEG mode on these cameras.

**Fix:** standardize on **352×288** (nearest 4:3 match), keeping aspect ratio
consistent with the 640×480 tests so intrinsics stay comparable.

### 7.4 Corner-ordering flips corrupting calibration

**Symptom:** occasional pairs dragging the whole calibration off.

**Cause:** `findChessboardCornersSB` can order the 48 corners starting from a
*different physical corner* in L vs R for a given pose. That silently scrambles the
correspondences for that pair.

**Detection:** `diagnose_pairs.py` computes each corner's L→R displacement; a
correct pose gives a smooth, consistent shift, while a flip gives wildly
inconsistent per-corner vectors (high std/range vs mean). `draw_corners.py` marks
corner-0 so you can confirm visually. Drop the flagged pairs and re-shoot.

### 7.5 The swapped cameras

**Symptom.** After remounting the cameras at the wider baseline, four runs of one
*static* scene gave 379 / 435 / 441 / 694 cm. Not merely inaccurate —
**non-reproducible**, which is the signature of measuring noise rather than a
scene. Valid disparity coverage sat at 0.26 %.

**Cause.** The USB ports never changed, but the physical positions did: the camera
on port 1.3 ended up on the physical *right*. StereoBM searches **positive
disparity only**, so with the feeds swapped every true correspondence sits at
negative disparity. The matcher found almost nothing real and reported medians
built from spurious matches.

**Why it was hard.** Nothing errors. Calibration still succeeded — `stereoCalibrate`
happily solves the mirrored geometry, returning a good RMS (0.356) and a correct
baseline magnitude (73.56 cm). The output looks like *bad depth*, not like a
wiring fault, so the instinct is to tune the matcher.

**Diagnosis.** Visual inspection of the pair: an object appeared further *right*
in the frame labelled RIGHT, which is backwards. Confirmed quantitatively by
feeding the pair in both orders — swapped gave **12× more** valid pixels (0.26 %
→ 3.19 %) and a plausible median disparity instead of one pegged at the ceiling.

**Fix.** No re-shoot was needed. The 40 captured pairs were fine, merely labelled
backwards — swapping the filenames and re-running calibration reproduced the same
quality with correct ordering. Device paths were swapped in all six scripts, and
`verify_orientation()` now aborts at startup if this ever recurs.

**Lesson.** A silent failure that produces plausible numbers is worse than a
crash. Add the check that turns it into a crash.

### 7.6 numDisparities: the fix that broke the frame centre

**Symptom.** After widening the baseline, close objects could not be measured.
Raising `numDisparities` from 96 → 256 to lower the near limit made it *worse*:
`Center ROI: 0/2236 pixels have usable depth`, on every run, regardless of scene.

**Cause.** `numDisparities` sets the **near** limit
(`Z_min = f·B / numDisparities`), so raising it looks like the obvious fix. But
StereoBM cannot compute disparity in the leftmost `numDisparities` columns — there
is nothing to the left to search into. At 256 on a 352 px-wide frame, the valid
region began at x = 256, and the frame **centre** (x = 176) fell inside the dead
zone. The centred ROI was structurally guaranteed to be empty.

**Fix.** Capped at 128, which keeps the centre valid (128 < 176) with a ~2.29 m
near limit. The far end is unaffected — 15 m is ~19.6 px, searchable in any of
these ranges. After the fix the same scene measured 241.5 cm against a 260 cm
ground truth: 13.8 % error, versus 50–150 % before.

**Lesson.** A parameter with an obvious lower bound can have a non-obvious upper
one. "More search range" cost the only region being sampled.

### 7.7 Two fixes that made things worse

Both were plausible, both were tested, both were reverted. Kept on the record
because a negative result is still a result.

**WLS edge-aware filtering.** Expected to fill holes and raise coverage. Instead
it *reduced* usable output to zero: coverage fell 1.58 % → 0.25 %, and the centre
ROI returned nothing on all four runs. Traced on a fixed image pair — WLS
propagates from confident anchor pixels, which requires a reasonably dense input.
At ~1 % density it had nothing to propagate from and regressed toward zero,
collapsing disparity from 25–127 px to **0.1–15.8 px**. Right tool at 40–60 %
coverage, wrong tool at 1 %.

**Locking exposure and white balance.** Hypothesis: the two webcams auto-adjust
independently, and that photometric drift degrades matching. Confirmed they were
both on auto. Locking them *did* eliminate gross failures (6.7 % → 0 %), but cut
coverage 1.58 % → 0.69 % and raised null returns 0 % → 20 %. A later run under
changed ambient light collapsed entirely — 0.19 % coverage, every reading in the
355–624 cm band — because a locked camera cannot adapt. Auto-exposure was
restored, and the rig's **best recorded results** came immediately after.

### 7.8 The bug the instrumentation found

Adding `imu_frame_dt_ms` to the log was meant to *document* IMU-vs-frame skew.
The first run reported **160–230 ms** — the IMU was being read after the ~140 ms
StereoBM pass, so every IMU sample in every log recorded up to that point was
~200 ms out of step with its frame.

The bug had been there the whole time and was invisible because nothing measured
it. Moving the read to directly after the frame grab cut mean skew to **46 ms**.

**Lesson.** Instrument the part you assume is fine.

---

## 8. Glossary

| Term | Meaning |
|------|---------|
| **Baseline** | Physical distance between the two camera lens centres (73.56 cm here). Sets the resolvable depth range. |
| **Disparity** | Horizontal pixel shift of a point between the left and right image. Bigger = closer. |
| **Intrinsics** | A camera's internal parameters: focal length, principal point, distortion. |
| **Extrinsics** | The pose (rotation `R`, translation `T`) of one camera relative to the other. |
| **Rectification** | Warping both images so matching points share the same row (1-D match search). |
| **Reprojection error (RMS)** | How far, on average, calibration's predicted corner positions miss the detected ones. Lower = better. |
| **Q matrix** | 4×4 matrix mapping `(x, y, disparity)` to metric 3-D `(X, Y, Z)`. |
| **StereoBM** | OpenCV block-matching stereo algorithm — fast, used here. |
| **SGBM** | Semi-global block matching — more accurate, too slow on this Pi. |
| **MJPEG** | Motion-JPEG; per-frame JPEG compression in the camera, used to fit two streams on one USB bus. |
| **ORB** | Fast feature detector/descriptor, used to verify rectification. |
| **RANSAC** | Robust fitting that rejects outliers — here, false feature matches from the repetitive chessboard. |
| **UVC / V4L2** | USB Video Class device standard / the Linux Video4Linux2 capture API. |
| **IMU** | Inertial Measurement Unit — here an MPU-6500: 3-axis accelerometer + 3-axis gyroscope. |
| **Gyro bias** | A gyroscope's non-zero reading while stationary. Harmless for instantaneous rates; accumulates badly if integrated for orientation. |
| **`numDisparities`** | How far StereoBM searches along a row. Sets the **near** limit, and blanks the leftmost columns by that same amount. |
| **Disparity density (ρ)** | Fraction of pixels receiving a valid match. A reliability measure, not an accuracy one. |
| **AbsRel** | Mean absolute relative error, `mean(|Z_pred − Z_gt| / Z_gt)` — a standard depth metric. |
| **δ < 1.25** | Standard depth-estimation accuracy threshold: fraction of predictions within a 1.25× factor of ground truth. |
| **Epipolar offset (Δy)** | Residual vertical mismatch between corresponding points after rectification. Should be ~0; measured 2.10 px here. |
| **RTC** | Real-Time Clock — battery-backed hardware clock. This Pi has **none**, so wall-clock time is unreliable without a network. |
| **Gross failure** | A depth reading ~2× off caused by the matcher locking onto a wrong-but-self-consistent correspondence. ~10 % of readings. |
| **`by-path` device** | A stable device name tied to the physical USB port, immune to `/dev/videoN` renumbering. |
