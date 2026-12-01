# DCE-MRI Preprocessing, Denoising, POD and PINN Data Preparation Pipeline

The main, reusable preprocessing pipeline. An agent follows it to take one or more subjects' **dynamic contrast-enhanced MRI (DCE)**, a **structural image** and, optionally, an **atlas/template**, and to return registered, motion-corrected, denoised data plus a proper-orthogonal-decomposition (POD) analysis that separates structured signal from random noise. On request it then filters voxels and prepares a concentration table for physics-informed neural networks (PINNs). It works for any species, scanner and contrast agent. **Scope:** preprocessing, denoising, POD and PINN data preparation only; no compartment, kinetic or transport modelling, and no PINN training.

**This document holds no facts about any dataset, species, scanner or computer.** Dataset facts come from the user (or a document they give) and are written to the study files (§1.3). Machine facts (Python, registration tools, cluster) are in `ENVIRONMENT.md`. Code: the agent writes its own in `code/`; `templates/` holds template code to read for ideas only (flat `.py` files, untested).

---

## 0. Rules

1. **Raw data is read-only.** Never edit, move or delete inputs. Write everything under `results/` (§11).
2. **Dataset facts come from the user, not from memory or an earlier study.** Ask once (§1.1); accept a document instead of answers; check every fact against the data (§1.2). Never reuse values from another dataset.
3. **Ask as little as possible.** One intake message; after that, ask only at the gates or when a check contradicts what the user said.
4. **Three gates.** Gate 1 after Report 1 (approve registration, mask and the denoising plan). Gate 2 after Report 2 (approve or change the POD rank; say whether PINN preparation is wanted and how to handle the ventricles). Gate 3 after Report 3 (approve the voxel filters, the concentration scaling and the output format). Nothing after a gate runs before the user answers.
5. **Log everything** with dates in `results/LOG.md`: facts and their sources, actions, defaults, detections, warnings, user decisions.
6. **One resampling of the time series.** Compose all transforms and interpolate each frame once.
7. **Analysis grid = the motion-corrected DCE grid.** Structural and atlas transforms bring masks and labels into the DCE grid; the time series is never upsampled to the structural grid (that correlates the noise and weakens the noise tests). Results can be exported to structural or atlas space on request.
8. **Masks come from the subject's own images.** An atlas mask is only a prior (§2.6). Regions to exclude for modelling (ventricles, injection site) come from a segmentation the user provides; an atlas-based region is used only with the user's approval (§5).
9. **No smoothing before POD.** Smoothing makes noise look structured and invalidates the randomness test (§4.3). POD truncation is the thermal-noise denoiser.
10. **Every detector is validated.** If it finds nothing, show it would have found the artifact (synthetic injection). If it finds something, rule out contrast arrival and motion first.
11. **Structured ≠ physiological.** A mode that is not random may still be an artifact (drift, motion, ghosting, analysis set-up). Say so where it applies (§4.3).
12. **Thresholds from another workflow are checked, not copied.** A threshold tuned on other data (smoothed, clipped, normalised differently) can act very differently here. Before applying one, report how many voxels it removes here and why (§7).
13. **Heavy compute** (registration, full-resolution FFT searches) goes to the cluster queue in `ENVIRONMENT.md`, not the login node.

---

## 1. Stage 0 — Intake

### 1.1 Ask the user (one message, at the start)
Ask for the facts below **or** a document that contains them (paper, protocol, scanner method/parameter files, README). Say that missing items will be inferred from the data where possible and flagged.

| Fact | Why it is needed | If the user cannot give it |
|---|---|---|
| Files: DCE 4D, structural 3D (and modality), atlas/template + its brain mask (optional), T1/B1 calibration scans (optional) | inputs | search the data folder and propose a list |
| Species (and approximate brain size) | mask sizes and plausibility checks scale with brain length | infer from image size; flag |
| **Frame interval or exact frame times** | every time axis, every frequency | infer from total scan duration ÷ frames, or phase-encoding steps × TR for 3D sequences; **flag as inferred** |
| Number of baseline (pre-injection) frames | S0, injection time | detect from the data (§1.2) |
| Injection: site, start time (frame), duration/rate, volume, contrast agent | time zero, infusion window on the curve | time zero = detected arrival; flag |
| DCE sequence type, TR, flip angle, field strength; contrast-agent relaxivity | signal → concentration (§3.1) | use the proxy tier (relative enhancement) |
| Acquisition axes: readout and phase-encoding directions (optional) | interpreting drift (readout) and ghosting (phase-encode) | infer from the data (drift and ghost directions) |
| Earlier processing of the same data (who, where, which files) | provenance; facts missing from the intake | none |
| Anything unusual (subjects scanned in a different position, known motion, changed reagents) | flags | none |

### 1.2 Check the facts against the data (automatic; conflicts are reported, not silently fixed)
- **Frame interval:** compare the user's value with the header and with total duration. A header "time" value is often the sequence TR, not the frame interval.
- **Baseline frames:** detect contrast arrival from the whole-brain mean signal (first frame above the early-frame mean by 2 %, stepped back to the start of the rise; minimum 2 baseline frames). If the detected count differs from the user's count (for example, the last stated baseline frame already rises), use the detected count and say so.
- **Orientation:** compare header axes with anatomy. Animals are often placed with axes swapped relative to the header, and individual subjects can be upside down relative to others. Handle this in registration initialisation (§2.2), never by editing raw files.
- **Grid sanity:** voxel sizes, the field of view covers the brain, frames per subject.

### 1.3 Study files
Write `study.yaml` (what the code reads) and `STUDY.md` (each fact with its source: user, document page, header or inference) in the study folder. Show the facts in Report 1 §1; there is no separate confirmation step unless §1.2 found a conflict.

---

## 2. Stage 1 — Registration, motion correction, mask, noise detection

### 2.1 Structural preprocessing
Align and average repeated structural volumes (rigid). N4 bias-field correction. Save `struct_n4`.

### 2.2 Structural → atlas (only if an atlas is given)
- Check that the atlas files (template, mask, labels) share one affine; a mismatch with equal shapes usually means a broken header. Fix a copy, never the original, and log it.
- Initialise: centre of mass, then an exhaustive translation search (± about one brain length, coarse steps) over **rotation candidates**. When the header orientation cannot be trusted, use all 24 axis-aligned proper rotations, not only 180° flips. Keep the best mutual information.
- Rigid → affine (mutual information, 3 resolution levels, fixed mask = atlas brain mask dilated by about 5 % of brain length). **Multi-start** the affine and keep the best metric.
- Non-linear step (for example SyN) only when voxel-wise group comparison is planned.
- Save forward and inverse transforms. When composing transforms, check the composition numerically on test points.

### 2.3 DCE motion correction (always)
- Reference: mean of the baseline frames; if the baseline is short or noisy, two passes (frames → one frame, average, frames → average).
- Each frame → reference, rigid, mutual information, metric weighted towards the head edge and skull and away from the CSF and brain interior (their brightness changes with the tracer).
- Save per-frame transforms, framewise displacement (FD, mm) and translation/rotation traces per axis.
- Interpretation: a smooth monotonic shift along one axis = scanner frequency drift (readout direction) or slow settling of the head; jumps = motion.

### 2.4 DCE reference → structural
Rigid (same session), from the motion-corrected baseline mean (not the time mean, which contains enhancement). Multi-start.

### 2.5 Compose and resample once
Frame → DCE reference (→ structural → atlas only for labels and export). Save `dce_mc_4d` on the DCE grid.

### 2.6 Brain mask
1. **Subject recipe on the N4 structural:** foreground threshold (Otsu on log intensity) → erode to cut bridges to non-brain tissue (radius scaled by brain length) → largest component → dilate back → close → fill holes.
2. **With an atlas:** map the atlas brain mask to the structural with the inverse transform and use it as a prior: restrict step 1 to the prior dilated by a margin (default 0.5 mm, scaled). Report the Dice with the prior; flag Dice < 0.8.
3. **DCE cue:** CSF around the brain enhances early and strongly, while eyes, muscle and fat follow a systemic or no enhancement. Use it to remove non-brain blobs and to define the intracranial mask (brain + connected bright CSF).
4. Optional second opinion if installed: a skull-stripping tool suitable for the species (for small animals, for example FSL BET with voxel sizes scaled up).
5. **On the DCE grid:** `brain_mask`, `intracranial_mask` (composed transform, nearest neighbour); `valid_mask` = brain minus voxels whose baseline signal S0 is below 5 % of the brain median; `brain_mask_eroded1` for the sensitivity check (§4.6).
6. Checks: volume within the species range, rough left–right symmetry, no voxels in eyes or muscle; review sheet (three planes) and a NIfTI bundle for the user's viewer (0- and 1-based coordinates).

### 2.7 Noise detection (detect only; actions wait for Gate 1)
Run on the motion-corrected series. Background = outside the head dilated by 3 voxels, away from the field-of-view border. N_t = F_t − (F_{t−1} + F_{t+1})/2 removes slow enhancement and isolates noise.

| Noise | Typical source | Temporal behaviour | Detector | Proposed action (shown at Gate 1) |
|---|---|---|---|---|
| Thermal / receiver | subject, coil, electronics | broadband, white | baseline-frame differences; background noise; later, the whiteness of discarded POD modes | **POD truncation** (§4); no smoothing |
| Magnitude-image (Rician / noncentral χ) | magnitude reconstruction | white, biased at low SNR | σ from the background (Rayleigh: σ = SD / 0.655); fraction of brain voxels with **baseline** SNR < 5 | bias correction where baseline SNR < 5 |
| Geometric drift and motion | B0 drift, settling, movement | very low frequency (drift); abrupt (motion) | FD and shift traces (§2.3); independent check: phase correlation of each frame with the baseline on the head-edge band | already corrected in §2.3; propose excluding frames whose FD stays above 0.5 voxel after correction |
| Intensity drift | receiver/transmit gain | very low frequency | median signal of head tissue outside the brain (brain mask dilated ~1 mm) and background mean vs time; linear trend after the early systemic phase | correct only if reference and background agree **and** it is not tracer reaching blood/muscle; default: report only |
| Respiration and cardiac | physiology | aliased to white when frames are slow; ghosting along phase-encoding axes | temporal-SD map of N_t: stripes along one axis that extend outside the head; repeatable noise-strength map | cannot be removed after reconstruction; flag regions; white part removed by POD truncation |
| RF spikes | hardware, environment | narrow high-frequency peak in k-space → herringbone in one frame | P_t = \|FFT₃(N_t)\|² **without a window**; flag k-points with P_t / median over frames > 100 **and** P_t / mean of 26 neighbours > 10, outside the low-k core (\|k\| ≤ 6). Validate by injecting synthetic spikes at 5 % and 10 % of the noise SD | replace the frame by its neighbours' average, or exclude it (user decides); a spike in a baseline frame can simply be left out of S0 |
| Zipper / interference | fixed-frequency interference | persistent in one plane | per frame and axis, background \|N_t\| averaged per plane; robust z > 8; persistent if flagged in ≥ 3 frames | isolated plane(s): flag, offer exclusion; a contiguous block of planes is more likely signal change outside the brain: flag only |

Notes: infusion frames and motion frames have large low-k power; they are not spikes. Compare baseline-frame noise with late-frame noise for repeatable patterns (signed spatial correlation ≈ 0 for random noise; the noise-strength map often repeats because of coil and ghosting patterns). Background σ can exceed the brain's; report brain-based estimates (baseline-frame differences, N_t) next to it.

### 2.8 Preview contrast curve
Whole-brain mean relative enhancement, (S − S0)/S0 with S0 = mean of the baseline frames, vs time in minutes from injection start, from the motion-corrected data. It is a preview; the final curve is recomputed after the Stage 2 actions.

---

## 3. Report 1 (HTML) and Gate 1

One self-contained HTML file (images embedded), `results/<subject>/REPORT1_registration.html`. Sections:
1. **Dataset facts** with sources (§1.3) and any conflicts found by §1.2.
2. **What was done:** steps, software and versions, defaults.
3. **Registration:** overlays and checkerboards (three planes); metrics: Dice (mask vs atlas prior), normalised cross-correlation, final mutual information; which initialisation won.
4. **Motion correction:** FD trace, shifts per axis before and after, flagged frames, drift vs motion interpretation.
5. **Contrast curve** (§2.8) with the baseline frames and the injection window marked.
6. **Three slices of the brain:** structural with the brain mask, DCE baseline, DCE at peak enhancement.
7. **Noise table** (§2.7) with two filled columns: *found* and *proposed action*.
8. **Next steps:** exclude voxels outside the brain mask and invalid voxels; exclude baseline frames from the POD (they still define S0); apply the approved noise actions; POD with the cutoff test (§4).
9. **Questions:** ask for approval, changes and comments. Record the answer in `approval_gate1.yaml` and `LOG.md`.

### 3.1 Signal → concentration tiers (reference; used in Stage 2)
Use the highest tier the inputs support:

| Tier | Needs | Mapping | Units |
|---|---|---|---|
| A. measured T1 | T1₀ map (VFA, inversion recovery, …; + B1 if available) and relaxivity r1 | invert the DCE signal equation (for spoiled gradient echo: S = M0·sin α·(1 − E1)/(1 − cos α·E1), E1 = exp(−TR/T1)); C = (1/T1(t) − 1/T1₀)/r1 | mM |
| B. assumed T1 | sequence type, TR, flip angle; literature T1₀ (tissue, CSF) and r1 | same inversion, nominal B1 | mM (approximate) |
| C. proxy | DCE only | relative enhancement (signal enhancement ratio, SER) (S − S0)/S0 × 100, assumed proportional to concentration | % (proxy) |

Tier C is close to linear only at low enhancement (in the literature, up to about 200 % for T1-weighted gradient-echo protocols); report the fraction of voxel-frames above 200 % and where they are. Baseline frames alone cannot give mM: S0 mixes proton density and T1₀.

---

## 4. Stage 2 — Apply denoising, convert, POD (after Gate 1)

### 4.1 Apply the approved actions in this order
1. Frame exclusions and spike/zipper repairs (on the signal).
2. Rician bias correction for voxels whose **baseline** SNR is < 5 (decide on the baseline mean, not the whole-series mean): S_corr = sqrt(max(S² − 2σ², 0)).
3. Intensity-drift correction (only if approved).
4. Signal → concentration (§3.1) with S0 = mean of the baseline frames; drop a baseline frame from S0 only if it was flagged.
For each action that changed anything: the detection metric over time with its threshold, three slices before / after / difference, and a one-line verdict. Actions that changed nothing are listed in one table, not plotted.

### 4.2 Decomposition
X = valid brain voxels × post-baseline frames of the concentration series; subtract each voxel's temporal mean; economy SVD (via the frames × frames Gram matrix). Energy of mode k = σ_k² / Σσ². Keep U (spatial modes), σ, V (temporal coefficients).
**Low-SNR voxels:** after Rician correction S0 can approach 0, so relative enhancement explodes in those voxels (often partial-volume voxels at the mask edge). Report their share of the variance vs their share of voxels and their depth from the mask edge. If they dominate the variance or the erosion check fails (§4.6), propose leaving them out of X (they stay in the concentration map) and ask at Gate 2.

### 4.3 Where do the temporal coefficients become random?
A whiteness test over the whole series is **not** enough: the coefficients are non-stationary (an injection-locked burst, then a slow wave) and the test calls structured modes white.
For modes k = 1 … min(30, n_frames − 1):
1. **Late-window whiteness:** Ljung–Box (lags 1–8) on frames after the fast transient (default: from the frame where the whole-brain curve has passed its steepest rise plus 20 min). Null: random unit vectors orthogonal to the constant and to modes 1…k−1; p = fraction of the null ≥ observed.
2. **Reproducibility of the time course:**
   - ≥ 3 subjects with the same protocol: align frames at injection start; R_k = mean over the other subjects of the best |r| with their modes k−2…k+2.
   - One subject: POD of the left and of the right hemisphere separately (hemispheres from atlas left/right labels when available, midline labels excluded; otherwise split along the left–right axis found from the anatomy, not the header); R_k = best |r| between the halves' modes k−2…k+2.
   - Null: as in step 1.
3. **Cutoff** = the first random mode, from a two-level step (changepoint) fit to R_k vs k with the first level higher than the second. Default rank = cutoff − 1. If R_k never reaches its null level, say that the cutoff marks the sharpest drop, not the start of noise.
4. Verdict per mode: *structured* (both tests), *borderline* (one), *random* (neither).
5. **Possible-artifact flag** for a structured mode when its time course correlates with the FD or shift traces or jumps at a flagged frame, its spatial map resembles the image edge gradient along the drift axis, or its reproducibility is low while its neighbours' is high.

### 4.4 Reconstruction error
- Relative L2 error ‖X − X_r‖_F / ‖X‖_F, against the full data (mean added back) and against the mean-removed data; error vs rank with the cutoff marked; values at the default rank and at ranks 3 and 4, with the energy each captures.
- **Noise budget:** the energy white noise of the measured σ would put into the mean-removed X (per voxel, in concentration units), compared with the energy left after the default rank, for each σ estimate. Also the residual energy per frame divided by the expected noise energy per frame: peaks mark frames (often the infusion window) where the rank misses structure.
- Per-frame error at the default rank and at any low rank the user names: the worst frame, with three slices of original, reconstruction and error (diverging colour map; planes through the voxel of largest error).
- The discarded part: RMS over time, spatial map (should look structureless), power spectrum with a white-noise band. Frequency axis in mHz and cycles/hour, with the Nyquist limit = 1 / (2 × frame interval).

### 4.5 Mode visualisation
Energy spectrum (log) with cumulative energy and the cutoff; temporal coefficients of modes 1 … cutoff + 3 coloured by verdict (time in minutes from injection start); three slices of the same spatial modes (diverging, symmetric limits). On request: slices of the original and of two ranks with their residuals at several times (including the infusion window), example voxel curves, and the probability density of all values (log y) for the original and the reconstruction.

### 4.6 Sensitivity (short table)
Brain mask eroded by one voxel: cutoff and mode time courses should not change. Baseline frames included vs excluded: modes 1–2 should not change; list the higher modes that do.

---

## 5. Report 2 (HTML) and Gate 2

`results/<subject>/REPORT2_denoise_pod.html`: Gate 1 decisions; the denoising actions (§4.1); POD results (§4.2–4.6) with possible-artifact flags; what will be saved by default (rank = cutoff − 1). Questions:
1. Keep this rank or choose another (for example 3–4 modes, with the error that costs)?
2. Any deviation from the Gate 1 plan found in Stage 2 (for example low-SNR voxels left out of X): accept or not?
3. Save the residual?
4. **Is PINN data preparation (Stage 4) wanted?** If yes:
   - **Ventricles:** does the user plan to exclude the ventricles (and the injection site, when it is in or next to a ventricle)? If yes, the user provides a segmentation mask (NIfTI on the DCE or structural grid, or in atlas space with its registration). If the user has none, offer an atlas-based mask (ventricle labels mapped to the DCE grid) and use it only if the user approves. If no, ventricles stay in.
Record the answers in `approval_gate2.yaml` and `LOG.md`.

---

## 6. Stage 3 — Save (after Gate 2)
- `recon_rank<r>_4d.nii.gz`: reconstruction on the DCE grid in concentration units, temporal mean added back, baseline frames restored (≈ 0); voxels outside the POD mask 0.
- `pod_mask.nii.gz`: the voxels in X.
- `pod_rank<r>.npz`: U (first 30 modes), σ, V, energy, verdicts, cutoff, rank, voxel index map, time axis (min), temporal mean.
- Optional `residual_rank<r>_4d.nii.gz`.
- Other ranks on request, each with its own file names; never overwrite an earlier rank.
- Check: reload the saved reconstruction and compare it with the one in memory.

---

## 7. Stage 4 — Voxel-wise filtering and concentration for PINNs (only if wanted at Gate 2)

Prepares a dimensional concentration table for a PINN. Filters remove **whole voxels**; no value is clipped. Each filter is computed, shown and counted separately, so the user can keep or drop it at Gate 3.

### 7.1 Input
Default: the rank-r reconstruction from Stage 3 (denoised), post-baseline frames, in the units of §3.1. Filters that need the baseline frames (F2) use the Stage 2 concentration series. On request: the Stage 2 series instead of the reconstruction.

### 7.2 Filters (in this order; report sequential counts and each filter alone)
| Filter | Removes | Rule and defaults | Checks before trusting it |
|---|---|---|---|
| F0 | voxels outside the POD mask | from Stage 2–3 | — |
| F1 ventricles / source | ventricles and injection site, if approved at Gate 2 | the user's segmentation mapped to the DCE grid (nearest neighbour); atlas-based only with approval. Dilate by one DCE voxel for partial volume unless the user's mask already includes the walls (ask) | overlay on the structural and DCE baseline; volume |
| F2 not reached by tracer | voxels whose total change is not above baseline variation | range over all frames < 3 × range over the baseline frames. With fewer clean baseline frames than planned, rescale the baseline range to the planned count with the expected range of Gaussian samples (2 → 1.128 σ, 3 → 1.693 σ, 4 → 2.059 σ) and say so | excluded voxels should not enhance late (compare their mean late enhancement with kept voxels) and should form regions, not scattered single voxels (compare with random scatter of the same count). If they fail, flag the rule as noise-driven and offer a noise-based version (range < k × the voxel's noise SD) |
| F3 minimum floor | voxels whose minimum over time is below a threshold | off by default; on only if the user asks, with their threshold in concentration units | a fixed floor removes far more voxels in unsmoothed, unclipped data, because noise and real early dips go below it. Report how many voxels it would remove, and check whether the data the threshold came from was smoothed or clipped (a pile-up of identical values at the low end) |
| F4 temporal-variability band | voxels with too little variation (no detectable change) or too much (near the source, artifacts) | band on the temporal SD **in concentration units**. A band defined on min-max-normalised values depends on one extreme voxel; convert it with the normalisation range of the data it came from. With no band given, show the SD histogram and propose bounds at the tails | which regions each bound removes (filter map) |

### 7.3 Concentration
- Default: c = value / max(value over kept voxels and post-baseline frames), dimensionless; on request × 100 (percent of maximum) or division by a robust percentile instead of the single maximum. With tier A/B, c may stay in mM.
- Negative values are kept by default (noise around zero and real early dips); on request set them to NaN or drop those rows. Report the fraction and the minimum.
- No non-dimensionalisation of time or space here; the PINN code does that.

### 7.4 Coordinates and time
- x, y, z in mm = 0-based voxel index × voxel size along the DCE voxel axes; state which anatomical direction each axis is (from the orientation check, not the header). Save the voxel → scanner affine too.
- t in s from injection start (first post-baseline frame = 0, or the injection time the user gave).

---

## 8. Report 3 (HTML) and Gate 3

`results/<subject>/REPORT3_pinn_prep.html`:
1. Input and Gate 2 decisions (rank, ventricle handling).
2. Filter table: sequential counts, each filter alone, rules and sources of thresholds; the checks of §7.2 with numbers; observations in plain words.
3. **Filter map:** three planes, each excluded voxel coloured by the first filter that removed it, on the DCE baseline.
4. **Three slices of the prepared concentration** at several times (include the infusion window, the peak and late frames), excluded voxels black, one colour scale.
5. Temporal-SD histogram with the bounds; probability density of c (log y); mean curves of kept and excluded voxels.
6. Proposed output format (§9) with headers and units.
7. **Questions:** input (reconstruction or Stage 2 series); which filters and thresholds; ventricle dilation; negative values (keep, NaN, drop); scaling; output format, time origin, coordinate convention; a CSV copy. Record the answers in `approval_gate3.yaml` and `LOG.md`.

---

## 9. Stage 5 — Save the PINN table (after Gate 3)
- `results/<subject>/pinn/xyztc_rank<r>.mat`:
  - `data`: rows × 5, single precision, one row per kept voxel and frame, columns in this order;
  - `headers` = {'t[s]', 'x[mm]', 'y[mm]', 'z[mm]', 'c[-]'} (or 'c[mM]' / 'c[%]' as approved); in MATLAB `T = array2table(data, 'VariableNames', headers)`;
  - metadata: scaling factor of c, voxel size, affine, axis directions, time origin, filter settings and counts, source (reconstruction rank or Stage 2 series), date.
- Optional CSV copy with the same headers.
- Never overwrite: a new filter set or rank gets a new file name.
- Check: reload the file, compare row count, ranges and a few random rows with the arrays in memory.

---

## 10. Checks (written to `results/<subject>/CHECKS.md`; a failure is shown at the next gate)
| Item | Pass if |
|---|---|
| Frame interval | user value, header and duration agree, or the conflict is resolved and logged |
| Registration | Dice ≥ 0.8 with the atlas prior (when present); overlays aligned within about one voxel |
| Motion | after correction, edge-band shift < 0.5 voxel in every frame, or the frame is flagged |
| Mask | volume within the species range; no eyes or muscle |
| Concentration | baseline mean ≈ 0 within noise |
| Detectors | synthetic spike detected; no flags in infusion or motion frames counted as spikes |
| POD | cutoff stable within ±1 mode under the sensitivity checks |
| PINN filters | every filter's count reported; F2's excluded voxels do not enhance like kept ones, or the flag is shown |
| PINN table | reload matches; headers and units present; no NaN unless approved |

## 11. Output layout
```
results/
  LOG.md
  <subject>/
    REPORT1_registration.html, REPORT2_denoise_pod.html, REPORT3_pinn_prep.html, CHECKS.md
    approval_gate1.yaml, approval_gate2.yaml, approval_gate3.yaml
    xfm/        per-frame, DCE→structural, structural→atlas (+ inverses)
    masks/      brain, intracranial, valid, eroded1 (DCE grid), user or approved ventricle mask + review bundle
    dce_mc_4d.nii.gz, conc_4d.nii.gz, time_min.csv
    noise/      detector outputs and figures
    pod/        npz, reconstructions and residuals per rank, POD mask, figures
    pinn/       xyztc_rank<r>.mat (+ CSV), filter settings
study/          study.yaml, STUDY.md (study_template.yaml = all keys with defaults)
code/           the agent's own code
templates/      template code (ideas only; flat .py files)
```

## 12. Units
Time in minutes from injection start (seconds in the PINN table); frequency in mHz and cycles/hour; length mm; concentration mM (tiers A/B) or % (tier C, labelled "proxy"), or dimensionless c[-] after PINN scaling; errors as % of the stated reference norm; voxel coordinates 0-based and 1-based.
