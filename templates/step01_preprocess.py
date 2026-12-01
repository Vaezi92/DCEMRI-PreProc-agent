"""Step 1 (part A) + registrations for one Gd-DTPA rat. Decision-independent parts only.

Usage: python step01_preprocess.py rat-02 [--threads 16]

Writes results/<subj>/:
  dce_signal_mc_4d.nii.gz        DCE after two-pass rigid motion correction (author settings, ANTs)
  dce_mc_ref.nii.gz              mean of pass-1 registered frames (= motion-correction reference)
  xfm/dce_mc_####.mat            per-frame rigid transforms
  qc/framewise_displacement.csv  per-frame motion
  b1.nii.gz                      B1 scale map on the DCE grid (author formula, σ = 0.3 mm smoothing)
  t1_scans_reg.nii.gz            VFA scans rigidly aligned to the DCE reference
  t1_baseline.nii.gz             T1₀ map in ms (author linearized VFA fit, clipped to 0–10 s)
  t2_avg.nii.gz, t2_avg_n4.nii.gz  averaged T2 (rigid), N4-corrected (for registration only)
  xfm/dce2t2_0GenericAffine.mat  DCE → T2 rigid
  qc/dce_on_t2.png               overlay
No template and no masks are used (mask-free mode, PIPELINE §0.2 / D15); masks come from Step M.
Receiver gains are unknown; they cancel in both the B1 ratio and the VFA slope if equal per series,
which is assumed and logged.
"""
import argparse
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.io import loadmat

from common import (ANTS_BIN, B1_FA_DEG, VFA_FA_DEG, DCE_TR_MS, log, out_dir, subj_dir)

ANTS = str(ANTS_BIN)


def run(cmd, threads=1):
    env = dict(os.environ, ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=str(threads))
    r = subprocess.run([str(c) for c in cmd], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(map(str, cmd))}\n{r.stderr[-3000:]}")
    return r.stdout


def save_like(arr, ref_img, path, dtype=np.float32):
    img = nib.Nifti1Image(arr.astype(dtype), ref_img.affine)
    img.header.set_xyzt_units("mm", "sec")
    img.to_filename(path)
    return path


def rigid_cmd(fixed, moving, prefix, warped, interp="BSpline"):
    # settings copied from author_code/python/dce_mri_motion_correction.py
    return [f"{ANTS}/antsRegistration", "-d", "3", "--float", "1",
            "-m", f"MI[{fixed},{moving},1,32,Regular,0.25]",
            "-t", "Rigid[0.1]", "-c", "[100x100x100x100,1e-7,10]",
            "-f", "8x4x2x1", "-s", "3x2x1x0vox", "-w", "[0.005,0.995]",
            "-u", "0", "--interpolation", interp,
            "-o", f"[{prefix},{warped}]"]


# ---------------------------------------------------------------- DCE motion correction
def motion_correct(dce_path, od, tmp, n_par):
    img = nib.load(dce_path)
    frames = nib.funcs.four_to_three(img)
    n = len(frames)
    paths = []
    for i, f in enumerate(frames):
        p = tmp / f"frame{i:04d}.nii.gz"
        f.to_filename(p)
        paths.append(p)
    ref0 = paths[n // 2]

    def reg(i, fixed, tag):
        pre = tmp / f"{tag}{i:04d}_"
        out = tmp / f"{tag}{i:04d}_warped.nii.gz"
        run(rigid_cmd(fixed, paths[i], pre, out), threads=2)
        return out, Path(f"{pre}0GenericAffine.mat")

    with ThreadPoolExecutor(n_par) as ex:
        pass1 = list(ex.map(lambda i: reg(i, ref0, "p1_"), range(n)))
    mean_ref = np.mean([np.asarray(nib.load(p).dataobj, np.float32) for p, _ in pass1], axis=0)
    ref_path = save_like(mean_ref, frames[0], od / "dce_mc_ref.nii.gz")
    with ThreadPoolExecutor(n_par) as ex:
        pass2 = list(ex.map(lambda i: reg(i, ref_path, "p2_"), range(n)))

    data = np.stack([np.asarray(nib.load(p).dataobj, np.float32) for p, _ in pass2], -1)
    out = nib.Nifti1Image(data, img.affine)
    out.header.set_xyzt_units("mm", "sec")
    out.to_filename(od / "dce_signal_mc_4d.nii.gz")
    (od / "xfm").mkdir(exist_ok=True)
    fd_rows, prev = [], None
    for i, (_, m) in enumerate(pass2):
        dst = od / "xfm" / f"dce_mc_{i:04d}.mat"
        dst.write_bytes(m.read_bytes())
        mat = loadmat(m)
        p = mat[[k for k in mat if k.startswith("AffineTransform")][0]].ravel()
        A, t = p[:9].reshape(3, 3), p[9:]
        # displacement of points on a 5 mm sphere (rat brain scale): mean |A x + t − x|
        pts = 5 * np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]])
        disp = (pts @ A.T + t) - pts
        cur = disp
        fd = 0.0 if prev is None else float(np.linalg.norm(cur - prev, axis=1).mean())
        fd_rows.append((i, float(np.linalg.norm(disp, axis=1).mean()), fd))
        prev = cur
    np.savetxt(od / "qc" / "framewise_displacement.csv", np.array(fd_rows), delimiter=",",
               header="frame,mean_disp_from_ref_mm,framewise_disp_mm", comments="")
    return ref_path, np.array(fd_rows)


# ---------------------------------------------------------------- B1 and T1 maps
def resample_to(src_img, ref_img, order=1):
    """Resample src onto ref grid using the (shared) scanner world frame."""
    M = np.linalg.inv(src_img.affine) @ ref_img.affine
    src = np.asarray(src_img.dataobj, np.float32)
    return ndi.affine_transform(src, M[:3, :3], M[:3, 3], output_shape=ref_img.shape[:3],
                                order=order, mode="constant", cval=0.0)


def b1_map(b1_path):
    """author_code/python/dce_mri_calc_B1.py, with get_fdata and equal receiver gains."""
    nii = nib.load(b1_path)
    d = nii.get_fdata(dtype=np.float32)
    fa1, fa2 = d[..., 0], d[..., 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        theta = np.degrees(np.arccos(fa2 / (fa1 + 1e-6) / 2))
    b1 = np.abs(theta) / (B1_FA_DEG[1] - B1_FA_DEG[0])
    b1[np.isnan(b1)] = 0
    b1 = ndi.gaussian_filter(b1, 0.3 / np.array(nii.header.get_zooms()[:3]))
    return nib.Nifti1Image(b1.astype(np.float32), nii.affine)


def t1_map(vfa, b1, tr_ms=DCE_TR_MS, fas_deg=VFA_FA_DEG):
    """Vectorized form of author_code/python/dce_mri_calc_T1.py (identical least-squares fit).
    Returns T1 in ms, clipped to [0, 10000]."""
    tr = tr_ms / 1000
    fa = np.radians(np.array(fas_deg))[None, None, None, :] * b1[..., None]
    with np.errstate(invalid="ignore", divide="ignore"):
        y = vfa / np.sin(fa)
        x = vfa / np.tan(fa)
        xm, ym = x.mean(-1, keepdims=True), y.mean(-1, keepdims=True)
        slope = ((x - xm) * (y - ym)).sum(-1) / ((x - xm) ** 2).sum(-1)
        t1 = -tr / np.log(slope)
    t1 = np.nan_to_num(t1, nan=0.0, posinf=10.0, neginf=0.0)
    return np.clip(t1, 0, 10) * 1000


def check_t1_against_author(vfa, b1, t1_ms, n=200, seed=0):
    """Re-run the author's per-voxel pinv loop on random head voxels; return max abs diff (ms)."""
    rng = np.random.default_rng(seed)
    idx = np.argwhere(b1 > 0.5)
    idx = idx[rng.choice(len(idx), min(n, len(idx)), replace=False)]
    tr, fas = DCE_TR_MS / 1000, np.radians(np.array(VFA_FA_DEG))
    diffs = []
    for i, j, k in idx:
        flip = fas * b1[i, j, k]
        s = vfa[i, j, k, :]
        Y1, X1 = s / np.sin(flip), np.vstack((s / np.tan(flip), np.ones_like(s)))
        fit = np.dot(np.linalg.pinv(X1).T, Y1.T)
        ref = -tr / np.log(fit[0]) if fit[0] > 0 else np.nan
        ref = np.clip(ref, 0, 10) * 1000 if np.isfinite(ref) else 0.0
        diffs.append(abs(ref - t1_ms[i, j, k]))
    return float(np.nanmax(diffs))


# ---------------------------------------------------------------- QC plots
def overlay_png(bg_path, label_path, out, title, n=5):
    bg = nib.load(bg_path).get_fdata(dtype=np.float32)
    lb = nib.load(label_path).get_fdata(dtype=np.float32)
    fig, axs = plt.subplots(3, n, figsize=(3 * n, 9))
    for ax_i in range(3):
        idxs = np.linspace(0.25, 0.75, n) * bg.shape[ax_i]
        for c, s in enumerate(idxs.astype(int)):
            a = axs[ax_i, c]
            a.imshow(np.rot90(np.take(bg, s, ax_i)), cmap="gray", vmax=np.percentile(bg, 99.5))
            l = np.rot90(np.take(lb, s, ax_i))
            a.imshow(np.ma.masked_where(l == 0, l), cmap="autumn", alpha=0.45, vmin=0, vmax=max(lb.max(), 1))
            a.set_title(f"axis {ax_i}, slice {s}", fontsize=7)
            a.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subj")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    subj, sd, od = a.subj, subj_dir(a.subj), out_dir(a.subj)
    (od / "qc").mkdir(exist_ok=True)
    (od / "xfm").mkdir(exist_ok=True)
    n_par = max(1, a.threads // 2)
    summary = {}
    tmp = Path(tempfile.mkdtemp(prefix=f"{subj}_", dir=os.environ.get("TMPDIR", "/gpfs/fs2/scratch/mvaezi/tmp")))

    # 1. DCE motion correction
    ref_path, fd = motion_correct(sd / "dce.nii.gz", od, tmp, n_par)
    summary["dce_max_disp_mm"] = float(fd[:, 1].max())
    summary["dce_max_framewise_disp_mm"] = float(fd[:, 2].max())
    print("motion correction done", summary)

    # 2. VFA scans → DCE reference (rigid), B1 and T1 maps on the DCE grid
    ref_img = nib.load(ref_path)
    vfa_frames = nib.funcs.four_to_three(nib.load(sd / "T1_scans.nii.gz"))
    reg_vfa = []
    for i, f in enumerate(vfa_frames):
        p = tmp / f"vfa{i}.nii.gz"
        f.to_filename(p)
        w = tmp / f"vfa{i}_w.nii.gz"
        run(rigid_cmd(ref_path, p, tmp / f"vfa{i}_", w), threads=a.threads)
        reg_vfa.append(nib.load(w).get_fdata(dtype=np.float32))
    vfa = np.stack(reg_vfa, -1)
    save_like(vfa, ref_img, od / "t1_scans_reg.nii.gz")
    b1_native = b1_map(sd / "B1_scans.nii.gz")
    b1 = resample_to(b1_native, ref_img, order=1)
    save_like(b1, ref_img, od / "b1.nii.gz")
    t1 = t1_map(vfa, b1)
    save_like(t1, ref_img, od / "t1_baseline.nii.gz")
    summary["t1_check_max_abs_diff_ms"] = check_t1_against_author(vfa, b1, t1)
    print("B1/T1 done", summary)

    # 3. T2: rigid-average the frames, N4 (registration only)
    t2_img = nib.load(sd / "T2_scans.nii.gz")
    if t2_img.ndim == 4 and t2_img.shape[3] > 1:
        fr = nib.funcs.four_to_three(t2_img)
        fr[0].to_filename(tmp / "t2_0.nii.gz")
        acc = [fr[0].get_fdata(dtype=np.float32)]
        for i, f in enumerate(fr[1:], 1):
            f.to_filename(tmp / f"t2_{i}.nii.gz")
            run(rigid_cmd(tmp / "t2_0.nii.gz", tmp / f"t2_{i}.nii.gz", tmp / f"t2r{i}_", tmp / f"t2r{i}_w.nii.gz"),
                threads=a.threads)
            acc.append(nib.load(tmp / f"t2r{i}_w.nii.gz").get_fdata(dtype=np.float32))
        t2 = np.mean(acc, 0)
        aff = fr[0].affine
    else:
        t2 = np.squeeze(t2_img.get_fdata(dtype=np.float32))
        aff = t2_img.affine
    t2_path = od / "t2_avg.nii.gz"
    nib.Nifti1Image(t2.astype(np.float32), aff).to_filename(t2_path)
    t2n4 = od / "t2_avg_n4.nii.gz"
    run([f"{ANTS}/N4BiasFieldCorrection", "-d", "3", "-i", t2_path, "-o", t2n4, "-s", "2",
         "-c", "[50x50x50x50,0]", "-b", "[10]"], threads=a.threads)

    # 5. DCE → T2 rigid (same session; header initialisation)
    run(rigid_cmd(t2n4, ref_path, od / "xfm" / "dce2t2_", od / "xfm" / "dce2t2_warped.nii.gz", interp="Linear"),
        threads=a.threads)
    dce2t2 = str(od / "xfm" / "dce2t2_0GenericAffine.mat")

    overlay_png(t2n4, od / "xfm" / "dce2t2_warped.nii.gz", od / "qc" / "dce_on_t2.png", f"{subj}: DCE reference → T2 (overlay)")

    with open(od / "step01_preprocess_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log(f"step01_preprocess {subj}: done (mask-free, no template; D15). {json.dumps(summary)}. Receiver gains assumed equal "
        f"within the B1 and VFA series (they cancel). T1 vectorized fit vs author loop: max diff "
        f"{summary['t1_check_max_abs_diff_ms']:.3g} ms.")
    subprocess.run(["rm", "-rf", str(tmp)])
    print("ALL DONE", json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
