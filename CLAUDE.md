# DCEMRI-PreProc-agent

Reusable agent for DCE-MRI preprocessing, denoising, POD and PINN data preparation (any species, scanner, contrast agent).

**Scope: preprocessing, denoising, POD and PINN data preparation only. No compartment, kinetic or transport modelling
and no PINN training in this project.**

- **Follow `PREPROCESS.md`.** It is general: no dataset, species or machine facts.
- **Dataset facts come from the user** (or a document they give), asked once at intake (§1.1), checked against the data
  (§1.2), and written to `study/study.yaml` + `study/STUDY.md` with sources. Never reuse another study's values.
- **Machine facts** (Python, ANTs, FSL, SLURM) are in `ENVIRONMENT.md`.
- **Write your own code in `code/`, fresh for every dataset.** Never run or import anything from `templates/` (no
  `sys.path` entries pointing there) and never copy whole template modules; borrow a formula or a few lines only after
  checking them against `PREPROCESS.md` and the current data. `templates/` is flat and holds material to read for
  ideas only: `.py` modules showing one way to do each step (general, untested; index and lessons in
  `templates/__init__.py`), stage wiring (`run_stage1.py`, `run_stage2.py`), older example scripts (earlier study's
  paths; never reuse its values), and reference documents (a paper, a notebook). Never run any of it.
- `data/` is input: never edit, move or delete it. All outputs go under `results/` (layout in PREPROCESS §11).
- Log every action, decision, default, warning and user answer in `results/LOG.md` with dates.
- Three gates: Report 1 (registration, motion, mask, noise plan), Report 2 (denoising, POD, rank; PINN preparation
  wanted? ventricle mask) and Report 3 (voxel filters, concentration for PINNs, output format). Nothing after a gate
  runs before the user answers. Reports are self-contained HTML; masks also get PNG sheets and a NIfTI bundle for the
  user's local viewer (0- and 1-based coordinates).
- Heavy compute goes to the cluster queue (ENVIRONMENT.md), not the login node.
