"""DCE motion correction and drift/motion measurement (PREPROCESS §2.3).

Two-pass rigid registration (frames -> middle frame, average, frames -> average) with the Mortensen et al. settings,
revised from templates/examples/earlier_preprocessing/step01_preprocess.py: optional fixed-image mask, FD on a sphere scaled by
brain length, translation/rotation traces. The independent check (edge-band phase correlation) is from the Gd-DTPA
drift study (templates/examples/gddtpa_pod_exploration/drift_spike.py).
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.io import loadmat
from skimage.registration import phase_cross_correlation

from .registration import rigid_cmd, run


def read_ants_rigid(mat_path):
    m = loadmat(str(mat_path))
    p = m[[k for k in m if k.startswith("AffineTransform")][0]].ravel()
    return p[:9].reshape(3, 3), p[9:]


def rotation_angles_deg(A):
    """Euler angles (x, y, z) in degrees from a rotation matrix."""
    sy = np.hypot(A[0, 0], A[1, 0])
    return np.degrees([np.arctan2(A[2, 1], A[2, 2]), np.arctan2(-A[2, 0], sy), np.arctan2(A[1, 0], A[0, 0])])


def motion_correct(dce_path, out_dir, tmp, brain_length_mm=None, n_par=8, mask=None, frames_ref=None):
    """Returns dict with paths and traces. Writes dce_mc_4d.nii.gz, dce_mc_ref.nii.gz, xfm/mc_####.mat,
    motion_traces.csv. `mask` (optional) restricts the metric on the fixed image (head mask or head-edge band).
    `frames_ref`: frame indices averaged for the final reference (default: all pass-1 frames)."""
    out_dir, tmp = Path(out_dir), Path(tmp)
    img = nib.load(str(dce_path))
    frames = nib.funcs.four_to_three(img)
    n = len(frames)
    paths = []
    for i, f in enumerate(frames):
        p = tmp / f"frame{i:04d}.nii.gz"; f.to_filename(str(p)); paths.append(p)

    def reg(i, fixed, tag):
        pre, out = tmp / f"{tag}{i:04d}_", tmp / f"{tag}{i:04d}_w.nii.gz"
        run(rigid_cmd(fixed, paths[i], pre, out, mask=mask), threads=2)
        return out, Path(f"{pre}0GenericAffine.mat")

    with ThreadPoolExecutor(n_par) as ex:
        p1 = list(ex.map(lambda i: reg(i, paths[n // 2], "p1_"), range(n)))
    sel = range(n) if frames_ref is None else frames_ref
    ref = np.mean([np.asarray(nib.load(str(p1[i][0])).dataobj, np.float32) for i in sel], 0)
    ref_path = out_dir / "dce_mc_ref.nii.gz"
    nib.Nifti1Image(ref, img.affine).to_filename(str(ref_path))
    with ThreadPoolExecutor(n_par) as ex:
        p2 = list(ex.map(lambda i: reg(i, ref_path, "p2_"), range(n)))
    data = np.stack([np.asarray(nib.load(str(p)).dataobj, np.float32) for p, _ in p2], -1)
    o = nib.Nifti1Image(data, img.affine); o.header.set_xyzt_units("mm", "sec")
    o.to_filename(str(out_dir / "dce_mc_4d.nii.gz"))
    (out_dir / "xfm").mkdir(exist_ok=True)
    r = (brain_length_mm or 10.0) / 2
    pts = r * np.vstack([np.eye(3), -np.eye(3)])
    rows, prev = [], None
    for i, (_, m) in enumerate(p2):
        (out_dir / "xfm" / f"mc_{i:04d}.mat").write_bytes(m.read_bytes())
        A, t = read_ants_rigid(m)
        disp = pts @ A.T + t - pts
        fd = 0.0 if prev is None else float(np.linalg.norm(disp - prev, axis=1).mean())
        rows.append([i, *t, *rotation_angles_deg(A), float(np.linalg.norm(disp, axis=1).mean()), fd])
        prev = disp
    rows = np.array(rows)
    np.savetxt(out_dir / "motion_traces.csv", rows, delimiter=",", comments="",
               header="frame,tx_mm,ty_mm,tz_mm,rx_deg,ry_deg,rz_deg,disp_from_ref_mm,framewise_disp_mm")
    return dict(dce_mc=out_dir / "dce_mc_4d.nii.gz", ref=ref_path, traces=rows)


def head_mask(vol):
    """Otsu on log intensity, largest component, closed and filled (no anatomy assumptions)."""
    from skimage.filters import threshold_otsu
    lg = np.log(np.maximum(vol, 0) + 1)
    h = lg > threshold_otsu(lg)
    lab, k = ndi.label(h)
    if k == 0:
        return h
    h = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return ndi.binary_fill_holes(ndi.binary_closing(h, iterations=2))


def edge_band(head, width_vox=4):
    return ndi.binary_dilation(head, iterations=width_vox) & ~ndi.binary_erosion(head, iterations=width_vox)


def edge_band_shifts(F, ref, zooms_mm, band, upsample=20):
    """Independent drift/motion check: sub-voxel shift (mm) of each frame vs `ref` from phase correlation of gradient
    magnitude on the head-edge band (little enhancement there). Smooth monotonic drift along one axis = scanner
    frequency drift or settling; jumps = motion."""
    def edge(v):
        return ndi.gaussian_gradient_magnitude(v.astype(np.float64), 1.0) * band
    E0 = edge(ref)
    sh = [phase_cross_correlation(E0, edge(F[..., k]), upsample_factor=upsample, normalization=None)[0]
          for k in range(F.shape[-1])]
    return np.array(sh) * np.asarray(zooms_mm)[None, :]


def frame_change_index(F, mask):
    """RMS of consecutive-frame differences inside `mask`, normalised to its median (jumps = motion or artifacts)."""
    d = np.array([np.sqrt(np.mean((F[..., k + 1] - F[..., k])[mask] ** 2)) for k in range(F.shape[-1] - 1)])
    return d / np.median(d)
