"""Stage 2 + Report 2 + save (PREPROCESS §4-6) - OUTLINE ONLY, no code.

TEMPLATE: read for ideas. The agent writes its own Stage 2 code in code/ for each dataset; do not run or import this.

How the template modules fit together after Gate 1 (PREPROCESS §4–6). Write your own code; these are the steps and the
functions that show one way to do each.

1. **Read Gate 1** (`results/<subject>/approval_gate1.yaml`), e.g.
   `{approved: true, exclude_frames: [], repair_frames: [22], rician: false, intensity_drift: false, s0_frames: [0,1,2], notes: "..."}`.
2. **Apply actions on the motion-corrected signal**, in order (`denoise.py`): frame repair/exclusion → Rician correction
   (σ from `noise.thermal`) → intensity-drift correction (only if approved). For each action that changed something,
   save three slices before / after / difference (`figures.three_planes`) and the detector metric over time.
3. **Concentration** (`concentration.py`): tier A (VFA T1 + B1 + r1, `spgr_concentration`), B (`assumed_t1_map`) or C
   (`relative_enhancement`). Validity mask (`concentration.validity`) ∩ `masks/valid_dce`.
4. **Snapshot matrix**: valid brain voxels × post-baseline frames. `pod.decompose`.
5. **Cutoff** (`pod.cutoff_analysis`):
   - partners = other subjects' temporal coefficients aligned at injection start (≥ 3 subjects), or
   - partners = the other hemisphere (`pod.hemisphere_split`, decompose each half; untested default — log a comparison
     with the cross-subject result when one exists).
   - late window = frames after (steepest rise + 20 min) unless `pod.late_window_start_min` is set.
   - default rank = cutoff − 1. Possible-artifact flags: `pod.artifact_flags` with FD, edge-shift traces, flagged frames.
6. **Errors** (`pod.error_curve`, `pod.frame_errors` at the default rank and ranks 3, 4; worst frame three slices of
   original / reconstruction / error), **discarded part** (`pod.residual_spectrum`, residual RMS over time and its map).
7. **Figures**: `figures.spectrum_panel`, `figures.modes_panel`, three slices of spatial modes (`pod.spatial_modes`
   mapped back into the volume).
8. **Sensitivity**: rerun steps 4–5 with `masks/brain_eroded1_dce` and with baseline frames included; report cutoff and
   |r| of modes 1–5.
9. **Report 2** (`report.Report`) → Gate 2 → **save** (`pod.reconstruct` at the chosen rank → `recon_rank<r>_4d.nii.gz`,
   `pod_rank<r>.npz`; never overwrite another rank).

Lessons from the first dataset (method pitfalls): see the docstring of `templates/dcepre/__init__.py`.
"""
