# Computing environment (this machine; not part of the method)

`PREPROCESS.md` is machine-independent. This file says how to run it here (BlueHive, University of Rochester).
Machine facts checked 2026-11-20; re-check before relying on them.

- **Python:** `/gpfs/fs2/scratch/mvaezi/jax-pytorch/bin/python` (3.10) only. Has numpy, scipy, nibabel, SimpleITK 2.4.0,
  scikit-image 0.24, pandas, statsmodels, matplotlib, PyYAML. ANTsPy and nipype are **not** installed. Do not create
  other environments; check before installing anything and install only into this environment.
- **ANTs 2.3.5:** `/software/ants/220104/bin` (`antsRegistration`, `antsApplyTransforms`, `N4BiasFieldCorrection`). Not on
  PATH; call by full path or prepend it. Templates read it from `DCEPRE_ANTS_BIN`.
- **FSL:** `module load fsl/6.0.7.19` (e.g. BET as a second-opinion skull strip).
- **Scratch:** temporary files in `/gpfs/fs2/scratch/mvaezi/tmp` (templates: `DCEPRE_TMP`). The home directory has a
  small quota: never put environments, caches or data there.
- **Compute:** the login node (`bluehive3`) is shared; run registration and other heavy jobs through SLURM:
  `bash -lc 'module swap slurm slurm/24.05.0.b1; sbatch -p glymph -A dkell12_lab …'`. glymph nodes: `bhd0079` (40 CPUs,
  180 GB) and `bhg0045` (52 CPUs, 2× V100S). For working sessions hold one allocation
  (`salloc --no-shell -c 32 -t 24:00:00`) and run commands with `srun --jobid=<id> --overlap -n 1 -c 32 bash -lc "…"`.
- **Review:** the user opens HTML/PNG in Cursor and NIfTI bundles in a local ITK-SNAP (1-based coordinates).
- Record the versions actually used in `results/config_used.yaml`.
