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

- **baseline** — physical distance between the two lens centres (~9.6 cm here).
- **focal_length** — recovered by calibration, in pixels.
- **disparity** — how many pixels a point moved between left and right image.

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

Two kinds of scripts:

| Kind | Purpose | Location |
|------|---------|----------|
| **Pipeline** | The 4 stages that turn raw cameras into a depth measurement. Run in order. | `pipeline/` |
| **Diagnostics** | Tools built *while debugging* to isolate hardware quirks, verify each stage, and tune parameters. | `diagnostics/` |

The diagnostics are not filler — each one answers a specific question that came up
during bring-up (which camera is which? why is fps capped? is this calibration
pair corrupt? is rectification actually correct? which StereoBM params work?).
They form the evidence trail behind the pipeline's fixed constants.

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

---

## 4. System block diagram

```mermaid
flowchart TB
    subgraph HW["Hardware"]
        CAML["Left USB cam<br/>port 1.3"]
        CAMR["Right USB cam<br/>port 1.2"]
        HUB["Shared USB hub<br/>3f980000.usb"]
        CAML --> HUB
        CAMR --> HUB
    end

    subgraph PI["Raspberry Pi (OpenCV + NumPy, headless)"]
        direction TB
        CAP["Stage 1<br/>Capture pairs<br/>(MJPEG, 352x288)"]
        CAL["Stage 2<br/>Calibrate + Rectify"]
        VER["Stage 3<br/>Verify rectification"]
        DEP["Stage 4<br/>Disparity -> Depth"]
        CAP --> CAL --> VER --> DEP
    end

    HUB --> CAP
    CAL -->|stereo_calibration.npz| VER
    CAL -->|remap tables + Q| DEP
    DEP --> OUT[("Distance in cm<br/>+ error vs ground truth")]

    style OUT fill:#2d6a4f,color:#fff
```

The calibration model (`stereo_calibration.npz`) is the hub artifact: Stage 2
produces it once, and Stages 3 and 4 consume it every run.

---

## 5. The pipeline as a flowchart

```mermaid
flowchart TD
    START([Start]) --> ID["lr_identify.py<br/>Which camera is L / R?"]
    ID --> S1["capture_calibration_pairs.py<br/>Hold board in many poses"]
    S1 --> Q1{">= 15 clean pairs?"}
    Q1 -->|No| S1
    Q1 -->|Yes| S2["run_stereo_calibration.py<br/>calibrate + rectify"]
    S2 --> Q2{"Stereo RMS < 1.0<br/>and baseline ~9.6cm?"}
    Q2 -->|No| DIAG["diagnose_pairs.py + draw_corners.py<br/>find & drop bad pairs"]
    DIAG --> S1
    Q2 -->|Yes| S3["rectify_check.py<br/>fresh pair + overlay"]
    S3 --> Q3{"measure_vertical_offset.py<br/>mean |offset| ~ 0 px?"}
    Q3 -->|No| DIAG
    Q3 -->|Yes| S4["disparity_test.py KNOWN_CM<br/>measure depth"]
    S4 --> Q4{"Error acceptable?"}
    Q4 -->|No| TUNE["stereobm_sweep.py<br/>reanalyze_depth.py<br/>tune params / ROI"]
    TUNE --> S4
    Q4 -->|Yes| DONE([Calibrated depth camera])

    style DONE fill:#2d6a4f,color:#fff
    style START fill:#1d3557,color:#fff
```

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
    S4 -->|writes| OUT[/"disparity_map.png<br/>+ distance in cm"/]

    style NPZ fill:#e76f51,color:#fff
    style OUT fill:#2d6a4f,color:#fff
```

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

5. **Depth honesty: 0.3–2 m only.**
   Depth error grows as `Z² / (f·B)`. With a ~9.6 cm baseline, beyond ~2 m the
   error balloons — tuning for 3–4 m would just be fitting noise. The code refuses
   to pretend otherwise.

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

---

## 8. Depth accuracy model

```mermaid
flowchart LR
    A["Baseline B ~ 9.6 cm"] --> M
    B["Focal length f (px)<br/>from calibration"] --> M
    C["Disparity d (px)<br/>from StereoBM"] --> M
    M["depth Z = f·B / d"] --> E["error grows as Z² / (f·B)"]
    E --> R{{"Trustworthy: 0.3–2 m<br/>Noise: > 2 m"}}
    style R fill:#e9c46a,color:#000
```

The takeaway: with a small baseline, **precision is a function of distance**. This
rig is deliberately scoped to the range where it can be honest.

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

**Stage totals:** calibration **134.1 MB** (121.8 MB with `--low-mem`),
depth **~103 MB**, depth + WLS **113.4 MB**.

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
