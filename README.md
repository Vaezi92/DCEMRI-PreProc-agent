# DCEMRI-PreProc-agent

An AI agent (run in **Claude Code**) that preprocesses brain **DCE-MRI**, denoises it with **POD**, and, if you want,
prepares a **concentration table for PINNs**. You talk to it in plain language; it asks for what it needs, writes and
runs its own code, and stops three times for your review. This page explains how to use it.

---

## 1. Before you start

**You need**
- Claude Code installed, opened in this folder.
- Your images in `data/`:
  - a **4D DCE series** (NIfTI),
  - a **3D structural image** of the same subject (NIfTI; T1-, T2- or CISS-weighted),
  - optional: an **atlas/template** with brain mask and labels (the agent can download one if you ask),
  - optional: T1-map or B1 scans (only needed for concentration in mM).
- `ENVIRONMENT.md` edited for your machine: which Python to use, where ANTs/FSL are, and the cluster queue/account.
  The agent reads it and never creates new environments.

**Good to have at hand** (or a protocol, paper or scanner parameter file that contains them)
- time between frames (e.g. 1 min),
- number of baseline (pre-contrast) frames,
- injection site, start, duration/rate, volume and contrast agent,
- DCE sequence, TR, flip angle, field strength (only for mM).

If you don't know an item, say so: the agent infers it from the data where possible and flags it.

---

### Atlas download
The DSURQE 40 µm mouse atlas used so far is attached to the release `data-v1` (too large for the git history; input
data are not distributed). Download it into place with the GitHub CLI:

```bash
gh release download data-v1 -p 'DSURQE_*' -p 'dsurqe_labels.csv' -p 'RELEASE_SHA256SUMS' -D atlas/DSURQE_40micron
(cd atlas/DSURQE_40micron && sha256sum -c RELEASE_SHA256SUMS)
```

The images are gzip-compressed copies of the downloaded `.nii` files (voxel-identical).
`DSURQE_40micron_mask_fixedaffine.nii.gz` is the mask with the template's affine: the mask as distributed has its x and
z axes swapped in the header. The agent can also download an atlas itself if you ask.

---

## 2. Start a run

Open Claude Code in this folder and describe the data, for example:

> I have DCE-MRI of one mouse in data/ and want to preprocess it.

The agent replies with **one intake message** listing the facts it needs. Answer in one reply, e.g.

> Interval 1 min, 3 baseline scans, intraventricular injection of gadobutrol over 10 min. No atlas, you can download one.

It then checks your answers against the data (frame timing, baseline frames, orientation) and tells you about any
conflict instead of silently changing anything. Everything it does is logged with dates in `results/LOG.md`.

---

## 3. The three gates (what you review and what to answer)

The agent writes a self-contained HTML report at each gate and waits. Open it in a browser (it has three-plane slices,
curves and tables), then answer in the chat. Short answers are fine; "approve" accepts all proposals.

| Gate | Report | You decide |
|---|---|---|
| **1** | `results/<subject>/REPORT1_registration.html` | Is the registration and brain mask right (check the slice sheets, or load the NIfTI bundle in `masks/review_bundle/` in your viewer)? Which noise actions to apply (e.g. drop a spike frame from the baseline, Rician correction, drift correction yes/no)? |
| **2** | `results/<subject>/REPORT2_denoise_pod.html` | Which POD rank to keep (the default is where the modes stop being reproducible; the report shows the error of lower ranks)? Accept any deviation the agent found? Save the residual? **Do you want PINN preparation, and should the ventricles be excluded?** If yes, give a ventricle segmentation mask (NIfTI); without one the agent can offer an atlas-based mask, used only if you approve. |
| **3** | `results/<subject>/REPORT3_pinn_prep.html` (only if PINN preparation was requested) | Which voxel filters to keep, how to scale concentration (default: divide by the maximum), what to do with negative values, and the output format. |

Between gates you can ask questions ("why is this mode random?", "show me slices of rank 5 vs rank 7", "how was SNR
computed?"). The agent answers with numbers and figures, and does not move past a gate until you answer it.

---

## 4. What you get

| File (under `results/<subject>/`) | Content |
|---|---|
| `dce_mc_4d.nii.gz` | motion-corrected DCE on its own grid |
| `conc_4d.nii.gz` | concentration (mM) or relative enhancement (%) |
| `masks/` | brain, valid and eroded masks on the DCE grid, atlas labels, review bundle |
| `pod/…/recon_rank<r>_4d.nii.gz`, `pod_rank<r>.npz` | denoised reconstruction and the POD (modes, singular values, time axis) |
| `pinn/xyztc_rank<r>.mat` | PINN table: columns `t[s] x[mm] y[mm] z[mm] c[-]` with headers and metadata (in MATLAB: `array2table(data,'VariableNames',headers)`) |
| `REPORT1/2/3_*.html`, `CHECKS.md` | the reports and the pass/fail checks |
| `results/LOG.md` | every fact, action, default, warning and your answers, with dates |

Nothing is overwritten: another rank or filter set gets new file names.

---

## 5. Tips

- **Give a document if you have one.** A protocol or paper answers most intake questions at once.
- **Check the masks yourself** at Gate 1; registration problems are cheapest to fix there.
- **Ask for comparisons before choosing a rank**, e.g. slices and voxel curves of two ranks, or the PDF of the data
  before and after POD.
- **Several subjects** with the same protocol: say so at intake; POD reproducibility is then tested across subjects.
- **Start over**: move `results/`, `code/` and `study/study.yaml` + `STUDY.md` out of the folder; keep `data/` and
  `atlas/`.
- **Heavy steps run on the cluster** described in `ENVIRONMENT.md`; the agent submits them itself.

## 6. What it will not do
- edit, move or delete anything in `data/`;
- reuse facts or thresholds from another study without checking them;
- run kinetic, compartment or transport models, or train PINNs.

---

## Repository layout

| Path | Content |
|---|---|
| `PREPROCESS.md` | the method the agent follows (stages, tests, reports, gates, outputs) |
| `CLAUDE.md` | the agent's rules for this folder |
| `ENVIRONMENT.md` | machine facts (edit for your cluster) |
| `study/study_template.yaml` | every dataset key with its default |
| `templates/` | Python modules the agent reads for ideas (never run) |

`data/` and `atlas/` are in the repository only as empty folders (put your images and atlas there; their contents are
not tracked).
Created during a run and not tracked: `code/`, `study/study.yaml`, `study/STUDY.md`, `results/`.
