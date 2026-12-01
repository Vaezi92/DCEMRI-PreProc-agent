"""dcepre: TEMPLATE toolkit for DCE-MRI preprocessing, denoising and POD. Follows PREPROCESS.md (project root).

READ FOR IDEAS ONLY. These modules show one way to implement PREPROCESS.md. They were revised from earlier work and
made general, but have NOT been run end to end on any dataset. For every dataset the agent writes and runs its OWN code
in code/: do not import from templates/, do not add templates/ to sys.path, do not copy whole modules. Borrowing a
formula or a few lines is fine once you have checked them against PREPROCESS.md and the current data.

Module         What it shows                                                       Revised from
config         study.yaml loading, paths, dated log, brain-length scaling          earlier project code/common.py
io             NIfTI I/O, time axis from frame interval / frame times              code/common.py, step01b_concentration.py
intake         intake questions, inventory, frame-interval and baseline checks     step00_inventory.py, Gd-DTPA timing error
registration   N4, ANTs rigid (Mortensen et al. settings), rotation-candidate      step01_preprocess.py, register_t2route.py,
               search + multi-start affine, mask mapping                           refine_rat.py
motion         two-pass motion correction, FD and traces, edge-band drift check    author dce_mri_motion_correction.py,
                                                                                   step01_preprocess.py, drift_spike.py
mask           brain / intracranial / valid / eroded masks scaled by brain length  earlier subject-only mask recipe
noise          thermal/Rician, frame noise, outlier recurrence, ghosting,          baseline_noise.py, drift_spike.py,
               intensity drift, validated spike search, zipper                     spike_isolated.py
denoise        frame repair/exclusion, Rician correction, drift correction         new
concentration  tiers A/B/C, SPGR inversion, VFA T1, double-angle B1, validity      author dce_mri_calc_*.py, step01b_concentration.py
pod            decomposition, late-window + reproducibility cutoff, changepoint,   robust_tests.py, erosion_test.py,
               errors, residual spectrum, artifact flags                           recon_error.py, noise_spectrum.py,
                                                                                   lowrank_maxframe.py, baseline_test.py
figures        affine-aware three-plane views, overlays, curves, mode panels       earlier_preprocessing/viewer.py
report         self-contained HTML (embedded images, light/dark)                   an earlier HTML report builder

Also in templates/: run_stage1.py (Stage 0-1 + Report 1 wiring), run_stage2.py (Stage 2, Report 2 and save; outline).

templates/examples/ holds the original scripts: author_mortensen2025/ (author Python), earlier_preprocessing/
(inventory, motion correction, T1/B1, concentration, viewer), gddtpa_pod_exploration/ (registration and POD/noise
analyses of the first dataset; only the scripts these modules were revised from are kept). They have hard-coded paths of
that study and import a common.py that is not included. The first study's frame interval and voxel sizes were removed
(FRAME_INTERVAL_S = None, VOX = None): never reuse that study's values. One-off, figure-only and rule-7-violating scripts
were moved on 2026-12-01 to ../DCEMRI-PreProc-agent_archive/templates_removed_2026-12-01/.

Lessons from the first dataset (Gd-DTPA rats, Nov-Dec 2026; method pitfalls, not values to reuse):
- whole-series Ljung-Box called modes 6-13 white although they repeated across rats -> use late window + reproducibility;
- the cutoff was stable (+-1 mode) under 1-3 voxel mask erosion and baseline in/out; modes 3-6 changed with baseline in/out;
- a Hann window hid synthetic spikes from the isolation test -> no window; infusion and motion frames look like spikes
  at low k;
- slow drift of up to 0.4 mm along one axis and two motion events were present without frame-wise correction.
"""
