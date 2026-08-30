# VigilNethra: Evaluation Metrics and Experimental Results

> **Provenance note.** Values marked **[M]** are measured on the physical rig
> in this repository and are reproducible via the named script. Values marked
> **[P]** are placeholders for experiments not yet run — do **not** report
> them as results. This separation is deliberate: several metrics below
> (notably depth error across range, and IMU–camera latency) have not been
> characterised, and presenting placeholders as measurements would be
> fabrication.

---

## 1. Metric Definitions

### 1.1 Calibration and Geometric Accuracy

**Reprojection error (RMS).** For a calibrated camera with intrinsics
$\mathbf{K}$, distortion $\mathbf{d}$, and per-view extrinsics
$(\mathbf{R}_i, \mathbf{t}_i)$, let $\mathbf{X}_j$ be the $j$-th chessboard
corner in board coordinates and $\mathbf{x}_{ij}$ its detected image
position in view $i$. The reprojection error is

$$
E_{\text{rms}} \;=\; \sqrt{\frac{1}{NM}\sum_{i=1}^{N}\sum_{j=1}^{M}
\bigl\lVert \mathbf{x}_{ij} - \pi(\mathbf{K}, \mathbf{d}, \mathbf{R}_i, \mathbf{t}_i, \mathbf{X}_j) \bigr\rVert^{2}}
$$

where $\pi(\cdot)$ is the projection function, $N$ the number of views, and
$M$ the corners per view. $E_{\text{left}}$ and $E_{\text{right}}$ are
computed per camera; $E_{\text{stereo}}$ is obtained from
`cv2.stereoCalibrate` under `CALIB_FIX_INTRINSIC`, and jointly constrains the
inter-camera rotation $\mathbf{R}$ and translation $\mathbf{T}$.

**Recovered baseline.** $B = \lVert \mathbf{T} \rVert_2$, compared against a
physical tape measurement as an independent check: a plausible
$E_{\text{stereo}}$ with an implausible $B$ indicates a degenerate or
mislabelled solution.

**Epipolar alignment error.** After rectification, corresponding points must
share a scanline. For $K$ correspondences $(\mathbf{p}_k^{L},
\mathbf{p}_k^{R})$ surviving RANSAC, the vertical residual is

$$
\Delta y \;=\; \frac{1}{K}\sum_{k=1}^{K} \bigl( y_k^{L} - y_k^{R} \bigr),
\qquad
\sigma_{\Delta y} = \operatorname{std}_k\bigl(y_k^{L} - y_k^{R}\bigr)
$$

Ideally $\Delta y \rightarrow 0$. Residual $\Delta y$ propagates directly
into matching error, since block matching assumes a purely horizontal search.

### 1.2 Depth and Disparity Performance

**Disparity-to-depth.** For a rectified pair with focal length $f$ (px) and
baseline $B$ (m), a disparity $d$ (px) yields

$$
Z \;=\; \frac{f \cdot B}{d}
$$

**Disparity density.** The fraction of pixels receiving a valid match:

$$
\rho \;=\; \frac{\lvert \{ (u,v) : d(u,v) > 0 \} \rvert}{W \cdot H} \times 100\%
$$

Density is a *reliability* metric, not an accuracy one: the reported depth is
a median over these pixels, so low $\rho$ makes the estimator sensitive to
which pixels happen to match.

**Depth error.** Against ground truth $Z_{gt}$ with prediction $Z_{pred}$:

$$
e_{\text{signed}} = Z_{pred} - Z_{gt},
\qquad
\text{MAE} = \frac{1}{T}\sum_{t=1}^{T}\lvert e_t \rvert,
\qquad
\text{RMSE} = \sqrt{\frac{1}{T}\sum_{t=1}^{T} e_t^{2}}
$$

$$
\text{AbsRel} = \frac{1}{T}\sum_{t=1}^{T} \frac{\lvert Z_{pred,t} - Z_{gt} \rvert}{Z_{gt}}
$$

The **signed** error is reported alongside the absolute forms because this
system's dominant failure mode is directional — an under-estimated disparity
always yields an over-estimated depth — so sign is diagnostic of cause.

**Threshold accuracy.** Following the convention established for depth
estimation [5], the fraction of predictions within a multiplicative factor:

$$
\delta_n \;=\; \frac{1}{T}\Bigl\lvert \Bigl\{ t : \max\Bigl(\tfrac{Z_{pred,t}}{Z_{gt}}, \tfrac{Z_{gt}}{Z_{pred,t}}\Bigr) < 1.25^{\,n} \Bigr\} \Bigr\rvert,
\quad n \in \{1,2,3\}
$$

**Theoretical depth resolution.** Differentiating $Z = fB/d$:

$$
\Delta Z \;=\; \frac{Z^{2}}{f \cdot B}\,\Delta d
$$

Depth uncertainty grows with the *square* of range — the governing constraint
on this class of system, and the reason baseline $B$ dominates design.

### 1.3 Hardware and Synchronisation

**Inter-camera capture skew.** With per-frame acquisition timestamps
$t^{L}_k, t^{R}_k$:

$$
\Delta t \;=\; \frac{1}{K}\sum_{k=1}^{K} \bigl\lvert t^{L}_k - t^{R}_k \bigr\rvert
$$

Non-zero $\Delta t$ introduces disparity error for moving scenes proportional
to scene velocity.

**Throughput.** $\text{FPS} = 1 / \bar{\tau}$, where $\bar{\tau}$ is mean
end-to-end per-frame latency (capture → rectify → match → depth).

---

## 2. Experimental Setup **[M]**

| Parameter | Value |
|---|---|
| Compute | Raspberry Pi Zero 2 W (ARMv7l, 4 cores, 424 MB RAM) |
| Stereo cameras | 2 × ZEB LIVE PRO USB (UVC), MJPEG |
| Stereo resolution | 352 × 288 px |
| Auxiliary camera | Raspberry Pi Camera (OV5647), 1296 × 972, H.264 |
| IMU | InvenSense MPU-6500, I²C @ 0x68, ±2 g / ±250 °/s |
| Physical baseline | ≈ 75 cm (tape-measured) |
| Calibration target | 5 × 4 inner corners, 26 mm squares, iPad-displayed |
| Calibration views | 40 captured, 39 retained after outlier rejection |
| Matcher | StereoBM, `numDisparities` = 128, `blockSize` = 9 |

---

## 3. Results

### 3.1 Calibration and Geometric Accuracy **[M]**

Reproduce with `pipeline/run_stereo_calibration.py` and
`diagnostics/measure_vertical_offset.py`.

| Metric | Symbol | Value |
|---|---|---|
| Left reprojection RMS | $E_{\text{left}}$ | **0.137 px** |
| Right reprojection RMS | $E_{\text{right}}$ | **0.137 px** |
| Stereo reprojection RMS | $E_{\text{stereo}}$ | **0.356 px** |
| Views retained | $N$ | 39 / 40 |
| Recovered baseline | $B$ | **73.56 cm** (vs ≈ 75 cm measured) |
| Epipolar offset (mean) | $\Delta y$ | **2.10 px** |
| Epipolar offset (median) | — | 1.64 px |
| Epipolar offset (std) | $\sigma_{\Delta y}$ | 2.24 px |
| Correspondences (RANSAC inliers) | $K$ | 156 / 174 |
| Inliers with $\lvert \Delta y \rvert > 3$ px | — | 29 / 156 (18.6 %) |

Sub-pixel monocular RMS (0.137 px) and agreement between the recovered and
tape-measured baseline (73.56 cm vs ≈ 75 cm, 1.9 % deviation) indicate a
well-conditioned calibration. The residual $\Delta y = 2.10$ px is the
system's principal geometric limitation and is attributed to mechanical
non-coplanarity of the two camera mounts at the extended baseline.

### 3.2 Depth Accuracy **[M]**

Ground truth $Z_{gt} = 260$ cm, tape-measured. $T = 15$ trials via
`diagnostics/depth_metrics.py`. Reported for the best-performing
configuration (auto-exposure enabled; see §4.2).

| Metric | Symbol | Value |
|---|---|---|
| Mean estimate | $\bar{Z}_{pred}$ | 242.7 cm |
| Mean signed error | $\bar{e}$ | **−17.3 cm (−6.7 %)** |
| Mean absolute error | MAE | **17.3 cm** |
| Root-mean-square error | RMSE | **18.4 cm** |
| Absolute relative error | AbsRel | **0.067** |
| Inter-trial std. dev. | $\sigma_Z$ | **6.1 cm** |
| Coefficient of variation | CoV | **2.5 %** |
| Threshold accuracy | $\delta_1$ | **100 %** |
| Threshold accuracy | $\delta_2$, $\delta_3$ | 100 %, 100 % |
| Valid trials | — | 15 / 15 (100 %) |

A separate $T = 20$ session recorded a 10 % gross-failure rate
(readings ≈ 2× ground truth), for which unfiltered statistics degrade to
RMSE = 97.8 cm and AbsRel = 0.184 while $\delta_1$ falls to 90 %. Both
populations are reported in §4.1, as the failure rate is scene-dependent
and not eliminated by the current configuration.

### 3.3 Disparity Density **[M]**

| Metric | Value |
|---|---|
| Mean density $\rho$ | **1.63 %** |
| Range | 1.01 – 2.29 % |
| ROI samples per estimate | 199 (range 20 – 409) |

Density is the dominant limitation of this system. At $\rho \approx 1.6\%$
the depth median is computed over $\mathcal{O}(10^2)$ pixels, admitting
occasional convergence onto a self-consistent but incorrect match cluster.
Low density is attributable to (i) large textureless regions in the test
scene, (ii) repetitive texture inducing correspondence ambiguity, and
(iii) residual $\Delta y$ degrading the scanline assumption.

### 3.4 Hardware and Synchronisation **[M]**

| Metric | Value | Source |
|---|---|---|
| Inter-camera skew $\Delta t$ (mean) | **1.31 ms** | `threaded_capture_test.py` |
| Inter-camera skew $\Delta t$ (max) | **3.10 ms** | " |
| Stereo capture rate | 8.3 – 14.4 fps | `dual_capture_test.py` |
| StereoBM matching latency | 54.2 ms/frame (18.4 fps) | isolated benchmark |
| End-to-end depth pipeline | **147 ms/frame (6.8 fps)** | `depth_metrics.py` |
| IMU sampling rate (sustained) | **49.7 Hz** (2982 samples / 60 s) | `mpu6500.py` |
| Pi Camera capture rate | **29.7 fps** (1780 frames / 60 s) | `picam_record.py` |
| Peak RSS, full concurrent pipeline | **130 MB / 424 MB** | depth + IMU + video |
| Swap utilisation | 0 MB (unchanged) | — |

### 3.5 Theoretical Depth Resolution **[M, analytic]**

With $f = 398.68$ px and $B = 0.7358$ m ($fB = 293.3$):

| Range $Z$ | Disparity $d$ | $\Delta Z$ @ $\Delta d$ = 1 px | Relative |
|---|---|---|---|
| 2 m | 146.7 px | 0.01 m | 0.7 % |
| 5 m | 58.7 px | 0.09 m | 1.7 % |
| 10 m | 29.3 px | 0.34 m | 3.4 % |
| 15 m | 19.6 px | 0.77 m | 5.1 % |
| 20 m | 14.7 px | 1.36 m | 6.8 % |

For comparison, the system's original $B = 9.7$ cm configuration yields
$d = 2.5$ px at 15 m — below the noise floor, and the motivation for the
extended baseline.

### 3.6 Not Yet Characterised **[P]**

The following are **required for a complete evaluation but have not been
measured**. Placeholder rows are given for structure only.

| Metric | Status |
|---|---|
| Depth error vs. range (multi-distance sweep) | **[P]** — only $Z_{gt}$ = 260 cm tested |
| Depth variance by distance band | **[P]** — single band |
| IMU–camera temporal latency | **[P]** — shared clock implemented, offset not calibrated |
| Performance under controlled illumination | **[P]** |
| Textured vs. untextured target comparison | **[P]** |

---

## 4. Discussion

### 4.1 Bimodal Performance

The system exhibits two distinct regimes rather than a unimodal error
distribution. In the nominal regime (90–100 % of trials) precision is high
($\sigma_Z = 6.1$ cm, CoV 2.5 %, $\delta_1 = 100\%$). In the failure regime
the matcher converges on an incorrect correspondence cluster, yielding
$Z_{pred} \approx 2 Z_{gt}$. Because a small number of such trials dominates
RMSE, both filtered and unfiltered statistics are reported.

Temporal median filtering over $K$ consecutive captures was evaluated as a
mitigation: $K=3$ halved the failure rate (10 % → 5 %) but $K=5$ produced no
further improvement, at 3–5× capture latency. The failures therefore persist
across consecutive frames and are scene-dependent rather than temporally
independent, and temporal filtering is not an effective remedy.

### 4.2 Exposure Control

Locking exposure and white balance was hypothesised to improve matching by
removing inter-camera photometric drift. The hypothesis was **not supported**:
fixed exposure eliminated gross failures (6.7 % → 0 %) but reduced density
(1.58 % → 0.69 %) and increased null returns (0 % → 20 %); a subsequent trial
under altered ambient lighting degraded to $\rho = 0.19\%$ with all readings
in the 355–624 cm range. Automatic exposure was restored, under which the
system achieved its best recorded performance (§3.2).

### 4.3 Systematic Bias

The −6.7 % mean signed error is consistent across sessions and is attributed
to the residual epipolar offset ($\Delta y = 2.10$ px), which biases
block-matching toward slightly incorrect disparities. It is deliberately not
corrected by a scale factor, as such a correction would mask the underlying
geometric cause and would not transfer across re-mounting or re-calibration.

### 4.4 Limitations

1. Evaluation at a single ground-truth distance; range-dependent behaviour is
   predicted analytically (§3.5) but not empirically validated.
2. Disparity density ≈ 1.6 % is low relative to typical dense-stereo
   operating points, limiting estimator robustness.
3. Edge-aware WLS filtering was evaluated and *reduced* usable output
   (density → 0.25 %); it requires a denser input than this system provides.
4. Uncorrected gyroscope bias of +1.85 °/s on the $y$-axis was observed at
   rest, precluding open-loop orientation integration without prior
   calibration.

---

## 5. LaTeX Table Source

```latex
\begin{table}[t]
\centering
\caption{Calibration and geometric accuracy of the VigilNethra stereo rig.}
\label{tab:calibration}
\begin{tabular}{llr}
\toprule
\textbf{Metric} & \textbf{Symbol} & \textbf{Value} \\
\midrule
Left reprojection RMS      & $E_{\text{left}}$   & 0.137 px \\
Right reprojection RMS     & $E_{\text{right}}$  & 0.137 px \\
Stereo reprojection RMS    & $E_{\text{stereo}}$ & 0.356 px \\
Views retained             & $N$                 & 39 / 40 \\
Recovered baseline         & $B$                 & 73.56 cm \\
Epipolar offset (mean)     & $\Delta y$          & 2.10 px \\
Epipolar offset (std)      & $\sigma_{\Delta y}$ & 2.24 px \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[t]
\centering
\caption{Depth estimation performance at $Z_{gt}=260$\,cm over $T=15$ trials.}
\label{tab:depth}
\begin{tabular}{llr}
\toprule
\textbf{Metric} & \textbf{Symbol} & \textbf{Value} \\
\midrule
Mean signed error       & $\bar{e}$    & $-17.3$ cm ($-6.7\%$) \\
Mean absolute error     & MAE          & 17.3 cm \\
Root-mean-square error  & RMSE         & 18.4 cm \\
Absolute relative error & AbsRel       & 0.067 \\
Inter-trial std.\ dev.  & $\sigma_Z$   & 6.1 cm \\
Coefficient of variation& CoV          & 2.5\% \\
Threshold accuracy      & $\delta_1$   & 100\% \\
Disparity density       & $\rho$       & 1.63\% \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[t]
\centering
\caption{Hardware and synchronisation performance.}
\label{tab:hardware}
\begin{tabular}{lr}
\toprule
\textbf{Metric} & \textbf{Value} \\
\midrule
Inter-camera skew, mean / max & 1.31 / 3.10 ms \\
End-to-end depth pipeline     & 147 ms (6.8 fps) \\
StereoBM matching only        & 54.2 ms (18.4 fps) \\
IMU sustained sampling rate   & 49.7 Hz \\
Auxiliary camera capture rate & 29.7 fps \\
Peak memory (concurrent)      & 130 / 424 MB \\
\bottomrule
\end{tabular}
\end{table}
```

---

## 6. References

[1] Z. Zhang, "A flexible new technique for camera calibration," *IEEE
Transactions on Pattern Analysis and Machine Intelligence*, vol. 22, no. 11,
pp. 1330–1334, 2000.

[2] R. Hartley and A. Zisserman, *Multiple View Geometry in Computer
Vision*, 2nd ed. Cambridge University Press, 2004.

[3] D. Scharstein and R. Szeliski, "A taxonomy and evaluation of dense
two-frame stereo correspondence algorithms," *International Journal of
Computer Vision*, vol. 47, no. 1–3, pp. 7–42, 2002.

[4] K. Konolige, "Small vision systems: Hardware and implementation," in
*Robotics Research*, Springer, 1998, pp. 203–212.

[5] D. Eigen, C. Puhrsch, and R. Fergus, "Depth map prediction from a single
image using a multi-scale deep network," in *Advances in Neural Information
Processing Systems (NeurIPS)*, 2014, pp. 2366–2374.

[6] A. Geiger, P. Lenz, and R. Urtasun, "Are we ready for autonomous driving?
The KITTI vision benchmark suite," in *IEEE Conference on Computer Vision and
Pattern Recognition (CVPR)*, 2012, pp. 3354–3361.

[7] M. A. Fischler and R. C. Bolles, "Random sample consensus: A paradigm for
model fitting with applications to image analysis and automated cartography,"
*Communications of the ACM*, vol. 24, no. 6, pp. 381–395, 1981.

[8] E. Rublee, V. Rabaud, K. Konolige, and G. Bradski, "ORB: An efficient
alternative to SIFT or SURF," in *IEEE International Conference on Computer
Vision (ICCV)*, 2011, pp. 2564–2571.

[9] H. Hirschmüller, "Stereo processing by semiglobal matching and mutual
information," *IEEE Transactions on Pattern Analysis and Machine
Intelligence*, vol. 30, no. 2, pp. 328–341, 2008.

[10] J. Min, J. Lu, and M. N. Do, "Depth video enhancement based on weighted
mode filtering," *IEEE Transactions on Image Processing*, vol. 21, no. 3,
pp. 1176–1190, 2012.

[11] G. Bradski, "The OpenCV Library," *Dr. Dobb's Journal of Software
Tools*, vol. 25, no. 11, pp. 120–125, 2000.

[12] J.-Y. Bouguet, "Camera calibration toolbox for MATLAB," California
Institute of Technology, 2004.
