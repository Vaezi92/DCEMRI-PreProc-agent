"""Step 1 (part B): Gd concentration from motion-corrected DCE (PIPELINE §4 Step 1, §9 D9–D11).

Usage: python step01b_concentration.py rat-02          # compute concentration (no mask needed)
       python step01b_concentration.py rat-02 --qc     # QC curves; needs the Step M1 brain mask

Method: author_code/python/dce_mri_calc_concentration.py (ER + T1₀ + B1, no M0), with
  - ER = (I − B)/B × 100, B = mean of baseline frames 0–2           (D10: no phantom normalization)
  - r1 from common.r1_for(subj)                                       (D11)
  - frame times from common.frame_times_min                           (D9)
Writes results/<subj>/: gd_conc_4d.nii.gz (mM), er_4d.nii.gz (%), time_min.csv,
qc/gd_conc_curves.png, qc/gd_conc_summary.json
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from common import (CSF_THRESHOLD, DCE_FA_DEG, INFUSION_DURATION_MIN, DCE_FRAME_DT_MIN, DCE_TR_MS, N_BASELINE_FRAMES, frame_times_min,
                    log, out_dir, r1_for)


def concentration(er_pct, t1_ms, b1, r1, tr_ms=DCE_TR_MS, fa_deg=DCE_FA_DEG):
    """Same arithmetic as author calc_concentration(), applied to all frames at once."""
    eps = 1e-10
    fa = np.radians(fa_deg)
    tr = tr_ms * 1e-3
    T1t = (t1_ms * 1e-3)[..., None]
    b = b1[..., None]
    ckr = er_pct / 100.0 + 1
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        e = np.exp(tr / T1t)
        ck1 = ckr * e * (e - 1)
        ck2 = e * (e - np.cos(b * fa))
        ck3 = ckr * np.cos(b * fa) * (e - 1)
        ck4 = e - np.cos(b * fa)
        ck5 = (ck1 - ck2 + eps) / (ck3 - ck4 + eps)
        t1c = -tr / np.log(ck5)
        conc = (1 / t1c) / r1
    return conc


def compute(subj):
    od = out_dir(subj)
    img = nib.load(od / "dce_signal_mc_4d.nii.gz")
    dce = img.get_fdata(dtype=np.float32)
    t1 = nib.load(od / "t1_baseline.nii.gz").get_fdata(dtype=np.float32)
    b1 = nib.load(od / "b1.nii.gz").get_fdata(dtype=np.float32)
    n = dce.shape[-1]
    r1 = r1_for(subj)

    base = dce[..., :N_BASELINE_FRAMES].mean(-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        er = (dce - base) / base * 100.0
    conc = concentration(er, t1, b1, r1)
    valid = np.isfinite(conc).all(-1)
    conc = np.where(np.isfinite(conc), conc, 0).astype(np.float32)
    er = np.where(np.isfinite(er), er, 0).astype(np.float32)

    for arr, name in [(conc, "gd_conc_4d"), (er, "er_4d")]:
        o = nib.Nifti1Image(arr, img.affine)
        o.header.set_xyzt_units("mm", "sec")
        o.to_filename(od / f"{name}.nii.gz")

    t = frame_times_min(n)
    with open(od / "time_min.csv", "w") as f:
        f.write("frame,t_start_min,t_mid_min,t_end_min,is_baseline\n")
        for i, tm in enumerate(t):
            f.write(f"{i},{tm - DCE_FRAME_DT_MIN/2:.4f},{tm:.4f},{tm + DCE_FRAME_DT_MIN/2:.4f},{int(i < N_BASELINE_FRAMES)}\n")

    log(f"step01b_concentration {subj}: r1 {r1}, no phantom normalization (D10), baseline frames 0–2 (D9); "
        f"non-finite voxels {float(1 - valid.mean()):.4f} of the DCE grid.")


def qc(subj):
    """QC curves inside the Step M1 brain mask; CSF/tissue split from Step 2 if it exists."""
    od = out_dir(subj)
    conc = nib.load(od / "gd_conc_4d.nii.gz").get_fdata(dtype=np.float32)
    t1 = nib.load(od / "t1_baseline.nii.gz").get_fdata(dtype=np.float32)
    b1 = nib.load(od / "b1.nii.gz").get_fdata(dtype=np.float32)
    brain = nib.load(od / "brain_mask_dce.nii.gz").get_fdata() > 0
    valid = np.abs(conc).sum(-1) > 0
    n = conc.shape[-1]
    r1 = r1_for(subj)
    t = frame_times_min(n)
    m_brain = brain & valid
    curves = {"brain (all)": conc[m_brain].mean(0)}
    fpath = od / "csf_fraction_dcespace.nii.gz"
    if fpath.exists():
        frac = nib.load(fpath).get_fdata(dtype=np.float32)
        for m, name in [(m_brain & (frac < CSF_THRESHOLD), "parenchyma"), (m_brain & (frac >= CSF_THRESHOLD), "CSF")]:
            if m.any():
                curves[name] = conc[m].mean(0)
    base_vals = conc[m_brain][:, :N_BASELINE_FRAMES]
    t1_brain = float(np.median(t1[brain]))
    one_pct = float(np.nanmedian(concentration(np.full((1,), 1.0), np.array([t1_brain]), np.array([float(np.median(b1[brain]))]), r1)))
    p99 = np.percentile(conc[m_brain].max(1), 99)
    summary = dict(
        subj=subj, r1_per_s_per_mM=r1, n_frames=n, n_baseline=N_BASELINE_FRAMES,
        invalid_fraction_in_brain=float(1 - (brain & valid).sum() / brain.sum()),
        baseline_conc_brain_mean_mM=float(base_vals.mean()),
        baseline_conc_brain_voxel_sd_mM=float(base_vals.std()),
        baseline_conc_brain_mean_per_frame_mM=[float(v) for v in base_vals.mean(0)],
        median_T1_brain_ms=t1_brain,
        conc_equiv_of_1pct_drift_mM=one_pct,
        peak_mean_conc_mM={k: float(v.max()) for k, v in curves.items()},
        time_of_peak_min={k: float(t[int(np.argmax(v))]) for k, v in curves.items()},
        voxel_peak_conc_p99_mM=float(p99),
    )
    (od / "qc").mkdir(exist_ok=True)
    with open(od / "qc" / "gd_conc_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for k, v in curves.items():
        ax[0].plot(t, v, "o-", ms=2, label=k)
    ax[0].axvspan(0, INFUSION_DURATION_MIN, color="0.9", label=f"infusion 0–{INFUSION_DURATION_MIN:g} min")
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_xlabel("time since infusion start (min)"); ax[0].set_ylabel("mean [Gd] (mM)")
    ax[0].legend(fontsize=7); ax[0].set_title(f"{subj}: mean Gd concentration (r1 = {r1})")
    peak = conc[..., :].max(-1)
    s = int(np.argwhere(brain).mean(0)[2])
    ax[1].imshow(np.rot90(np.where(brain[..., s], peak[..., s], 0)), cmap="magma", vmin=0, vmax=p99)
    ax[1].set_title(f"peak [Gd] (mM), axis-2 slice {s}; colour max = p99 {p99:.2f}"); ax[1].axis("off")
    fig.tight_layout(); fig.savefig(od / "qc" / "gd_conc_curves.png", dpi=110); plt.close(fig)

    log(f"step01b_concentration QC {subj}: "
        f"Baseline brain mean {summary['baseline_conc_brain_mean_mM']:.4f} mM (voxel SD {summary['baseline_conc_brain_voxel_sd_mM']:.3f}); "
        f"1 % ER drift ≈ {one_pct:.4f} mM; invalid voxels in brain {summary['invalid_fraction_in_brain']:.4f}; "
        f"peak mean brain {summary['peak_mean_conc_mM']['brain (all)']:.3f} mM at {summary['time_of_peak_min']['brain (all)']:.0f} min.")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    if "--qc" in sys.argv:
        qc(sys.argv[1])
    else:
        compute(sys.argv[1])
