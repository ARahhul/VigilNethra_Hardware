# Principles & Design

This document explains **what the project contains**, **which tools and techniques
it uses**, and **how depth is actually recovered** — with block diagrams and
flowcharts. For step-by-step setup see **[README.md](README.md)**; for a
line-by-line tour of every script see **[PROJECT_EXPLAINED.md](PROJECT_EXPLAINED.md)**.

---

## 1. The core idea: depth from two eyes

Two cameras a fixed distance apart see the same scene from slightly different
viewpoints. A nearby object shifts a lot between the two images; a far object
shifts a little. That horizontal shift is called **disparity**, and it is
inversely proportional to distance:

```
          focal_length (px)  ×  baseline (m)
depth  =  ─────────────────────────────────────
                    disparity (px)
```

- **baseline** — physical distance between the two lens centres (**73.56 cm**,
  recovered by calibration; originally ~9.6 cm — see below).
- **focal_length** — recovered by calibration, in pixels (398.68 px here).
- **disparity** — how many pixels a point moved between left and right image.

> **Why the baseline changed.** The rig was rebuilt from a ~9.6 cm baseline to
> ~73.6 cm to reach longer ranges. Baseline sets what is *physically resolvable*:
> at 9.6 cm a 15 m object produces **2.5 px** of disparity — below the noise
> floor, unrecoverable by any amount of tuning. At 73.6 cm the same object gives
> **19.6 px**, which the matcher handles. Widening the baseline is the only
> lever that moves this; it is not a software problem.
>
> The cost is at the near end: the two fields of view no longer overlap until
> ~0.9 m, so close objects are invisible to one camera. Range is a design
> choice made in hardware, traded near-for-far.

The whole project exists to make that one equation trustworthy: the cameras must
be **calibrated** (so focal length and lens distortion are known) and **rectified**
(so a point in the left image lies on the exact same row in the right image,
turning a 2-D search for matches into a fast 1-D one).

```mermaid
flowchart LR
    subgraph Scene
        O((Object))
    end
    O -->|slightly different view| L[Left camera]
    O -->|slightly different view| R[Right camera]
    L --> D{{Disparity<br/>pixel shift}}
    R --> D
    D -->|depth = f·B / disparity| Z[Distance in cm]
    style Z fill:#2d6a4f,color:#fff
```

---

## 2. What the project contains

Three kinds of scripts, plus documentation:

| Kind | Purpose | Location |
|------|---------|----------|
| **Pipeline** | Stages 1–4: raw cameras → a calibrated depth measurement. Run in order. | `pipeline/` |
| **Sensors** | Stages 5–6: multi-sensor recording (stereo depth + IMU + Pi Camera) on one shared clock, and turning the raw log into something safe to reason over. | `sensors/` |
| **Diagnostics** | Tools built *while debugging* to isolate hardware quirks, verify each stage, tune parameters, and quantify accuracy. | `diagnostics/` |
| **Docs** | Measured evaluation results and the bring-up session log. | `docs/` |

The diagnostics are not filler — each one answers a specific question that came up
during bring-up (which camera is which? why is fps capped? is this calibration
pair corrupt? is rectification actually correct? which StereoBM params work? how
accurate is it really?). They form the evidence trail behind the pipeline's fixed
constants.

The `sensors/` layer exists because the deliverable is not a single distance
reading — it is a **recording**: depth, inertial data, and video captured
together, timestamped against one clock so they can be aligned afterwards.

---

## 3. Tools & techniques used

| Tool / technique | Where | Why |
|------------------|-------|-----|
| **OpenCV** (`cv2`) | everywhere | Camera capture (V4L2 backend), calibration, rectification, stereo matching. |
| **NumPy** | everywhere | Array math, `.npz` persistence of the calibration model. |
| **V4L2 + MJPEG** | all capture | Direct Video4Linux2 access; MJPEG to fit two streams on one USB bus. |
| **`by-path` device naming** | all capture | Stable per-port device paths instead of flaky `/dev/video0/1` numbering. |
| **`findChessboardCornersSB`** | capture, calibrate, diagnose | Robust ("SB" = sector-based) chessboard corner finder, better than the classic detector. |
| **`cornerSubPix`** | calibrate | Refines corners to sub-pixel accuracy before calibration. |
| **`calibrateCamera`** | calibrate | Per-camera intrinsics (focal length, principal point) + distortion. |
| **`stereoCalibrate`** (`CALIB_FIX_INTRINSIC`) | calibrate | Recovers the rotation **R** and translation **T** between the two cameras. |
| **`stereoRectify` + `initUndistortRectifyMap`** | calibrate | Builds the remap tables that row-align the two images. |
| **`StereoBM`** + post-filters | depth | Fast block-matching disparity (chosen over slower SGBM for this CPU), with uniqueness / speckle / left-right-consistency filtering. |
| **`ximgproc` WLS filter** (opt-in) | depth | Edge-aware disparity refinement; biggest quality lever without new hardware (+7 MB RAM). |
| **Q-matrix coefficients** | depth | Converts disparity → metric depth directly, without allocating a full point cloud. |
| **Per-view outlier rejection** | calibrate | Drops the worst-fitting calibration pose while it improves stereo RMS — measured 1.42 → 0.46. |
| **`cv2.setNumThreads(1)`** | calibrate (`--low-mem`, opt-in) | −12 MB peak RSS, but 2.6× slower detection — off by default (measured). |
| **`stereo_params.py`** | depth + its diagnostics | Single source of truth for matcher settings, so tuning tools cannot drift from the pipeline. |
| **ORB + BFMatcher + RANSAC** | rectification check | Independent feature-based verification that rows are aligned. |
| **`equalizeHist`** | depth (optional) | Diagnostic for L/R brightness mismatch suppressing matches. |
| **Warmup-frame discard** | all capture | Absorbs a one-time ~300–400 ms USB stream-negotiation stall. |
| **Threading experiment** | diagnostics | Tested (and rejected) the theory that Python serialization capped fps. |
| **MPU-6500 over I²C** (`smbus2`) | `sensors/mpu6500.py` | 3-axis accel + gyro, burst-read 14 bytes in one transaction. Gyro zero-offset is calibrated and subtracted. |
| **`picamera2` + H264Encoder** | `sensors/picam_record.py` | Pi Camera (OV5647) video, recorded independently of the stereo pair. |
| **Shared session clock** | `sensors/sync_clock.py` | One wall clock every logger stamps against, so streams started from separate processes remain alignable. Records whether NTP was synced, since this board has no RTC. |
| **Orientation guard** | `stereo_params.verify_orientation` | Compares valid-pixel counts with the feeds in both orders; aborts if the cameras are physically swapped. |
| **Temporal-consistency outlier flagging** | `sensors/describe_session.py` | Marks the ~10% gross failures by deviation from a rolling median, corroborated by ROI sample count. |
| **δ-threshold accuracy metrics** | `diagnostics/depth_metrics.py` | Standard depth-estimation statistics (MAE, RMSE, AbsRel, δ<1.25ⁿ) against a measured target. |

---

## 4. System block diagram

```mermaid
flowchart TB
    subgraph HW["Hardware"]
        CAML["Left USB cam<br/>port 1.2"]
        CAMR["Right USB cam<br/>port 1.3"]
        HUB["Shared USB hub<br/>3f980000.usb"]
        PICAM["Pi Camera OV5647<br/>CSI ribbon"]
        IMU["MPU-6500<br/>I2C 0x68"]
        CAML --> HUB
        CAMR --> HUB
    end

    subgraph PI["Raspberry Pi Zero 2 W (headless)"]
        direction TB
        CAP["Stage 1<br/>Capture pairs<br/>(MJPEG, 352x288)"]
        CAL["Stage 2<br/>Calibrate + Rectify"]
        VER["Stage 3<br/>Verify rectification"]
        DEP["Stage 4<br/>Disparity -> Depth"]
        REC["Stage 5<br/>record_session.py<br/>depth + IMU + video"]
        DESC["Stage 6<br/>describe_session.py<br/>flag untrustworthy rows"]
        CAP --> CAL --> VER --> DEP --> REC --> DESC
    end

    HUB --> CAP
    HUB --> REC
    PICAM --> REC
    IMU --> REC
    CLK["sync_clock.py<br/>one shared wall clock"] -.-> REC
    CAL -->|stereo_calibration.npz| VER
    CAL -->|remap tables + Q| DEP
    CAL -->|remap tables + Q| REC
    DEP --> OUT1[("Distance in m<br/>+ error vs ground truth")]
    DESC --> OUT2[("~/sessions/&lt;timestamp&gt;/<br/>log + video + summary")]

    style OUT1 fill:#2d6a4f,color:#fff
    style OUT2 fill:#2d6a4f,color:#fff
    style CLK fill:#457b9d,color:#fff
```

Two hub artifacts:

- **`stereo_calibration.npz`** — the geometric model. Stage 2 produces it once;
  Stages 3, 4 and 5 consume it every run.
- **`~/vie_session.json`** — the shared clock marker. Every logger stamps against
  it, which is what makes an IMU sample and a video frame comparable after the
  fact even when started from separate processes.

Note the stereo pair and the Pi Camera serve different roles: the **webcams are
never written to disk**, they only produce `depth_m` in memory. The Pi Camera
records footage and nothing else.

---

## 5. The pipeline as a flowchart

```mermaid
flowchart TD
    START([Start]) --> ID["lr_identify.py<br/>Which camera is L / R?"]
    ID --> S1["capture_calibration_pairs.py<br/>Hold board in many poses"]
    S1 --> Q1{">= 20 clean pairs?"}
    Q1 -->|No| S1
    Q1 -->|Yes| S2["run_stereo_calibration.py<br/>calibrate + rectify"]
    S2 --> Q2{"Stereo RMS < 1.0<br/>and baseline ~= tape measure?"}
    Q2 -->|No| DIAG["diagnose_pairs.py + draw_corners.py<br/>find & drop bad pairs"]
    DIAG --> S1
    Q2 -->|Yes| S3["rectify_check.py<br/>fresh pair + overlay"]
    S3 --> Q3{"measure_vertical_offset.py<br/>mean |offset| small?"}
    Q3 -->|No| DIAG
    Q3 -->|Yes| S4["disparity_test.py KNOWN_CM<br/>measure depth"]
    S4 --> Q4{"depth_metrics.py<br/>error acceptable?"}
    Q4 -->|No| TUNE["stereobm_sweep.py<br/>reanalyze_depth.py<br/>tune params / ROI"]
    TUNE --> S4
    Q4 -->|Yes| S5["sync_clock.py --start<br/>record_session.py<br/>depth + IMU + video"]
    S5 --> S6["summary.txt written automatically<br/>(describe_session.py)"]
    S6 --> DONE([Recorded, aligned, annotated session])

    style DONE fill:#2d6a4f,color:#fff
    style START fill:#1d3557,color:#fff
```

The baseline check at Stage 2 is deliberately against a **tape measurement**, not
a fixed number: a plausible RMS with an implausible baseline means the solve
converged on the wrong geometry, and RMS alone will not tell you.

---

## 6. Data flow: what each stage reads and writes

```mermaid
flowchart LR
    CAMS[["2× cameras"]] --> S1

    S1["Stage 1<br/>capture_calibration_pairs.py"]
    S1 -->|writes| CP[/"calib_pairs/<br/>chessboard-L*.png<br/>chessboard-R*.png"/]

    CP -->|reads| S2["Stage 2<br/>run_stereo_calibration.py"]
    S2 -->|writes| NPZ[/"stereo_calibration.npz<br/>(intrinsics, R, T, maps, Q)"/]

    NPZ -->|reads| S3["Stage 3<br/>rectify_check.py"]
    CAMS --> S3
    S3 -->|writes| RECT[/"rectified_*.png<br/>overlay + side-by-side"/]

    NPZ -->|reads| S4["Stage 4<br/>disparity_test.py"]
    CAMS --> S4
    S4 -->|writes| OUT[/"disparity_map.png<br/>+ distance in m"/]

    NPZ -->|reads| S5["Stage 5<br/>record_session.py"]
    CAMS --> S5
    IMU[["MPU-6500"]] --> S5
    PICAM[["Pi Camera"]] --> S5
    CLK[/"vie_session.json<br/>(shared clock)"/] -->|reads| S5
    S5 -->|writes| RUN[/"~/sessions/&lt;timestamp&gt;/<br/>depth_imu_log.csv<br/>clip.h264<br/>summary.txt"/]

    style NPZ fill:#e76f51,color:#fff
    style CLK fill:#457b9d,color:#fff
    style OUT fill:#2d6a4f,color:#fff
    style RUN fill:#2d6a4f,color:#fff
```

Every Stage 5 run gets its **own timestamped folder**, so a second run cannot
overwrite the first, and the raw log, the video and the interpretation stay
together as one unit.

---

## 7. Key design decisions (and the evidence behind them)

Every non-obvious constant in the pipeline traces back to a measured finding.
These are documented in full in **[PROJECT_EXPLAINED.md](PROJECT_EXPLAINED.md)**
and `docs/session_log_summary.txt`; the essentials:

1. **Resolution 352×288, not 320×240.**
   320×240 isn't a supported discrete MJPEG mode on these cameras. 352×288 is the
   nearest 4:3 match; keeping 4:3 preserves the intrinsics relationship with the
   640×480 bandwidth tests.

2. **Discard the first 10 frames (warmup).**
   A one-time ~300–400 ms USB stream-negotiation stall fires at frame 1 (confirmed
   across 4 runs; it alternates which port it hits → shared-hub issue, not a bad
   camera). Warmup *hides* it from measurement — it's mitigation, not a cure.

3. **StereoBM, not SGBM.**
   SGBM is more accurate but too slow for this CPU. Block matching is fast enough
   and adequate for the 0.3–2 m working range.

4. **`CALIB_FIX_INTRINSIC` in stereoCalibrate.**
   Intrinsics are computed per-camera first, then *fixed* during stereo
   calibration. Feeding `stereoCalibrate` a `getOptimalNewCameraMatrix` result
   paired with the *original* distortion coefficients once produced a
   self-inconsistent camera model → **RMS = 73, baseline = 88 cm** blowup. The fix
   was to pass the matrices and distortion coeffs exactly as `calibrateCamera`
   returned them.

5. **Depth honesty: range is set by baseline, not by tuning.**
   Depth error grows as `Z² / (f·B)`. At the original ~9.6 cm baseline the
   trustworthy band was 0.3–2 m, and 15 m was *physically* unreachable (2.5 px
   of disparity). Widening to 73.6 cm moves the band outward — 15 m now yields
   19.6 px — at the cost of a ~0.9 m near limit where the two fields of view
   stop overlapping. No amount of parameter tuning substitutes for baseline.

6. **Textured targets only.**
   Block matching needs local texture. Blank walls and the (repetitive) chessboard
   produce garbage disparity for reasons unrelated to calibration quality.

7. **Per-view outlier rejection over re-shooting.**
   Calibration fits all views jointly, so one bad pose degrades the model for
   every other view. Rather than re-capturing, the calibrator scores each view by
   its own reprojection error and drops the worst while that improves stereo RMS.
   Measured on the existing 30-pair set: dropping **one** view took stereo RMS
   **1.4248 → 0.4587**, baseline steady at 9.72 cm. It stops at the first
   non-improving step, since fewer views means a less-constrained distortion model.

8. **StereoBM post-filters are on by default.**
   Plain block matching accepts ambiguous matches and emits isolated speckle,
   which leaks straight into the depth median. Uniqueness ratio, speckle
   rejection, and a left–right consistency check cost no measurable RAM. `--raw`
   disables them for comparison.

9. **Independent rectification check.**
   Rather than trusting the calibration RMS alone, `measure_vertical_offset.py`
   verifies alignment a *different* way (ORB features + RANSAC), because a
   repetitive chessboard causes many false matches that RANSAC must reject.

10. **`numDisparities` has an upper bound, not just a lower one.**
    It sets the *near* limit (`Z_min = f·B / numDisparities`), so the instinct is
    to raise it. But StereoBM cannot compute disparity in the leftmost
    `numDisparities` columns. At 256 on a 352 px-wide frame, the valid region
    started at x = 256 — putting the frame **centre** (x = 176) inside the dead
    zone, so the centred ROI returned zero samples regardless of the scene.
    Capped at 128 (< 176). The far end is unaffected either way.

11. **Fail fast on swapped cameras.**
    `LEFT_DEV`/`RIGHT_DEV` are keyed to USB *ports*, so remounting the cameras
    swaps them with no error. StereoBM searches positive disparity only, so a
    swapped pair matches almost nothing yet still emits numbers — it looks like
    bad depth, not like a wiring fault. `verify_orientation()` compares valid-pixel
    counts in both feed orders at startup and aborts. On the real fault the
    difference was 12× (0.26% vs 3.19%).

12. **Record clock provenance instead of trusting the clock.**
    This board has no RTC. Without a network at boot the kernel resumes time from
    last shutdown, so `time.time()` returns a plausible but wrong epoch, silently.
    Unfixable in software — so the session file records `ntp_synchronized`, and
    every log carries whether its absolute timestamps can be trusted.
    `elapsed_s` is valid regardless.

13. **Sample the IMU next to the frame, not after the matcher.**
    Reading the IMU after the ~140 ms StereoBM pass left every sample ~200 ms
    adrift from its frame. This was invisible until `imu_frame_dt_ms` was
    recorded per row; reordering cut mean skew to 46 ms. *Instrument the thing
    you assume is fine.*

14. **Calibrate the gyro zero-offset.**
    At rest the gyro reads +1.86 °/s on Y — a stable bias, not noise. Harmless
    for instantaneous rates, but ~111° of phantom rotation per minute if
    integrated for orientation. Measured over 500 stationary samples and
    subtracted on every read.

15. **Ship the interpretation with the data.**
    ~10% of depth readings are gross failures reading ~2× too far, and
    `depth_valid_pct` does **not** separate them from good rows. Handed the raw
    CSV, any reader narrates those spikes as real events. Every run therefore
    writes `summary.txt` automatically, flagging suspect rows and stating the
    rig's measured limits inline. Suspect rows are **flagged, never deleted** —
    a genuinely fast-approaching object would deviate too, which is why IMU
    motion state is printed alongside each flag.

16. **Two negative results, kept on the record.**
    - **WLS filtering made things worse.** It propagates from confident anchors
      and needs a dense input; at ~1% density it had nothing to propagate from
      and collapsed disparity to 0.1–15.8 px (from 25–127 px). Still available
      via `--wls`, but off.
    - **Locking exposure made things worse.** Fixed exposure removed gross
      failures but cut density 1.58% → 0.69%, and a later run under changed
      ambient light collapsed to 0.19%. Auto-exposure is doing real work; it
      was restored, and the rig's best recorded results came after.

---

## 8. Depth accuracy model

```mermaid
flowchart LR
    A["Baseline B = 73.56 cm"] --> M
    B["Focal length f = 398.68 px<br/>from calibration"] --> M
    C["Disparity d (px)<br/>from StereoBM"] --> M
    M["depth Z = f·B / d"] --> E["error grows as Z² / (f·B)"]
    E --> R{{"Near limit ~0.9 m (FOV overlap)<br/>~2.3 m (numDisparities=128)<br/>Far: usable to ~15 m"}}
    style R fill:#e9c46a,color:#000
```

With `f·B = 293.3`, the **theoretical** resolution (1 px of disparity error):

| Range | Disparity | ΔZ @ 1 px | Relative |
|---|---:|---:|---:|
| 2 m | 146.7 px | 0.01 m | 0.7 % |
| 5 m | 58.7 px | 0.09 m | 1.7 % |
| 10 m | 29.3 px | 0.34 m | 3.4 % |
| 15 m | 19.6 px | 0.77 m | 5.1 % |
| 20 m | 14.7 px | 1.36 m | 6.8 % |

**Measured** at a tape-measured 260 cm, 15 trials (`diagnostics/depth_metrics.py`):

| Metric | Value |
|---|---|
| Mean signed error | −17.3 cm (**−6.7 %**) |
| MAE / RMSE | 17.3 cm / 18.4 cm |
| AbsRel | 0.067 |
| Inter-trial σ (CoV) | 6.1 cm (**2.5 %**) |
| δ < 1.25 | 100 % |

Two honest caveats:

- The **−6.7 % low bias is systematic**, traced to 2.10 px residual epipolar
  offset from mechanical mount non-coplanarity. It is deliberately *not*
  corrected by a scale factor — that would mask the cause and would not survive
  a re-mount.
- The table above is analytic beyond 2.6 m. **Only 260 cm has been empirically
  validated**; the 15 m claim rests on the disparity budget, not on measurement.

The takeaway: **precision is a function of distance**, and the honest scope is
the range where the rig has actually been tested.

---

## 9. Measured resource profile

Profiled on the Pi (424 MB total RAM), each stage run in isolation. Peak RSS:

| Component | RAM | Note |
|---|---:|---|
| Python interpreter | 8.4 MB | floor |
| NumPy | 9.3 MB | |
| **`import cv2`** | **72.7 MB** | pulls in Qt5, GStreamer, ffmpeg, X11 — none used headless |
| First `findChessboardCornersSB` call | ~30 MB | one-time scratch; **does not scale with image count** |
| Entire calibration solve | **~0 MB** | 30 views of corner data is 39 KB |

**Stage totals**, re-measured across the full pipeline (peak RSS of 424 MB total):

| Stage | Peak RSS | Min system available |
|---|---:|---:|
| Stage 2 — calibration (39 pairs) | **132.2 MB** | 255.4 MB |
| Stage 3 — rectify_check | 106.8 MB | 277.2 MB |
| Stage 4 — disparity_test | 108.2 MB | 272.5 MB |
| Stage 4 — with `--wls` | 107.0 MB | 276.3 MB |
| Stage 5 — depth + IMU (no video) | 112.8 MB | 274.9 MB |
| **Stage 5 — depth + IMU + video** | **130.0 MB** | 204.8 MB |
| Stage 6 — describe_session | 10.6 MB | 301.4 MB |

**Swap was never touched** (6 MB before and after) — the real test on a 424 MB
board. Running the H.264 encoder concurrently with stereo matching costs only
~17 MB, and `describe_session.py` is nearly free because it imports no OpenCV.

### Where the time goes

Two costs that are easy to confuse — one is paid **once**, the other **per frame**.

**Depth estimation, per frame** (352×288, 4 threads):

| Phase | Time |
|---|---:|
| Rectify (2× `remap`) | 12.9 ms |
| Grayscale (2×) | 1.5 ms |
| **StereoBM compute** | **52.8 ms** ← dominant |
| Disparity → depth | 15.6 ms |
| ROI median | 0.7 ms |
| **Total** | **83.5 ms → 12.0 fps** |
| With `--wls` | 213.0 ms → 4.7 fps |

**Startup, paid once per process: `import cv2` alone takes 5.8 s.** A one-shot
`disparity_test.py` run is therefore ~6.5 s camera-free (~7–8 s with capture) —
of which the depth math is 83 ms, about 1% of the run. Depth estimation is not
slow; *process startup* is. A continuous loop pays the 5.8 s once and then holds
12 fps.

That 12 fps sits inside the **8–14 fps the cameras themselves deliver**, so in a
live pipeline capture and compute are roughly balanced — overlap them on separate
threads rather than assuming either one is the bottleneck.

**Calibration is the slow stage at ~91 s, but it runs once**, offline, with no
camera. It is not part of measuring depth.

### The thread-count trade-off

`cv2.setNumThreads(1)` shrinks the detection scratch buffer, but it is **not**
a free win — measured both sides:

| Stage | 4 threads | 1 thread | Verdict |
|---|---|---|---|
| Chessboard detection | 417 ms/frame, 135.0 MB | 1089 ms/frame, 122.4 MB | −12 MB for **2.6× slower** |
| StereoBM compute | 54.2 ms/frame (18.4 fps), 103.4 MB | 175.6 ms/frame (5.7 fps), 103.4 MB | **3.2× slower, saves nothing** |

So it is **opt-in via `--low-mem` on calibration only**, and deliberately absent
from the depth stage, where it would cost 3.2× speed for zero memory benefit —
the savings come from `findChessboardCornersSB`'s buffers, which the depth path
never allocates. Live capture keeps all threads too: detection speed is the
interaction cost while you hold the board.

Two more consequences worth knowing:

- **Capturing more calibration pairs is free.** The SB allocation is first-call
  only, so 30 or 100 pairs cost the same peak RAM.
- **RAM is not a constraint on this rig** — peak 134 MB against 424 MB total,
  with ~300 MB free and swap untouched. That is precisely why `--low-mem`
  defaults off: there is no pressure to trade speed for.

Ruled out by measurement: `MALLOC_ARENA_MAX` tuning (0 MB effect), streaming
frames and skipping the point cloud (<1 MB), lower resolution or fewer views
(~0 MB — the data is 39 KB). The classic corner detector would save 28.6 MB but
is not worth the accuracy risk. The one large untapped lever is a **headless
OpenCV build**, which would target that 72.7 MB import.

> **Tip:** calibration is the heaviest stage *and needs no camera* — only
> `calib_pairs/`. It can be run on a desktop and the resulting
> `stereo_calibration.npz` copied to the Pi, which then never exceeds the
> ~107 MB depth stage.
