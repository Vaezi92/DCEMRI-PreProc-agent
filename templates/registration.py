"""Registration (PREPROCESS §2.1, 2.2, 2.4, 2.5).

- N4 and ANTs commands: ANTs CLI (machine path in config.ANTS_BIN).
- Structural -> atlas and DCE reference -> structural: SimpleITK, with a rotation-candidate exhaustive translation search
  and a multi-start affine (revised from the Gd-DTPA POD study: register_t2route.py / refine_rat.py, now general).
- Mapping masks/labels into the DCE grid: SimpleITK resampling with the composed inverse transforms.
The time series itself is resampled once, by motion correction (motion.py); nothing here resamples it again.
"""
import itertools
import os
import subprocess

import numpy as np
import SimpleITK as sitk

from . import config


def run(cmd, threads=1):
    env = dict(os.environ, ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=str(threads))
    r = subprocess.run([str(c) for c in cmd], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(map(str, cmd))}\n{r.stderr[-3000:]}")
    return r.stdout


def n4(in_path, out_path, threads=4, mask=None):
    cmd = [config.ANTS_BIN / "N4BiasFieldCorrection", "-d", "3", "-i", in_path, "-o", out_path, "-s", "2",
           "-c", "[50x50x50x50,0]", "-b", "[10]"]
    if mask is not None:
        cmd += ["-x", mask]
    run(cmd, threads)
    return out_path


def average_repeats(img4d_path, out_path, tmp, threads=4):
    """Rigidly align repeated structural volumes to the first and average them (§2.1)."""
    import nibabel as nib
    img = nib.load(str(img4d_path))
    if img.ndim == 3 or img.shape[3] == 1:
        nib.Nifti1Image(np.squeeze(np.asarray(img.dataobj, np.float32)), img.affine).to_filename(str(out_path))
        return out_path
    fr = nib.funcs.four_to_three(img)
    fr[0].to_filename(str(tmp / "s0.nii.gz"))
    acc = [np.asarray(fr[0].dataobj, np.float32)]
    for i, f in enumerate(fr[1:], 1):
        f.to_filename(str(tmp / f"s{i}.nii.gz"))
        run(rigid_cmd(tmp / "s0.nii.gz", tmp / f"s{i}.nii.gz", tmp / f"s{i}_", tmp / f"s{i}_w.nii.gz"), threads)
        acc.append(np.asarray(nib.load(str(tmp / f"s{i}_w.nii.gz")).dataobj, np.float32))
    nib.Nifti1Image(np.mean(acc, 0), fr[0].affine).to_filename(str(out_path))
    return out_path


def rigid_cmd(fixed, moving, prefix, warped, interp="BSpline", mask=None):
    """Rigid MI registration with the settings of the Mortensen et al. motion-correction code
    (templates/examples/author_mortensen2025/dce_mri_motion_correction.py)."""
    cmd = [config.ANTS_BIN / "antsRegistration", "-d", "3", "--float", "1",
           "-m", f"MI[{fixed},{moving},1,32,Regular,0.25]", "-t", "Rigid[0.1]",
           "-c", "[100x100x100x100,1e-7,10]", "-f", "8x4x2x1", "-s", "3x2x1x0vox",
           "-w", "[0.005,0.995]", "-u", "0", "--interpolation", interp, "-o", f"[{prefix},{warped}]"]
    if mask is not None:
        cmd += ["-x", f"[{mask},NULL]"]
    return cmd


# ---------------------------------------------------------------- SimpleITK registration with robust initialisation
def _method(tx, shrink, smooth, iters, lr, mask=None, pct=0.3, bins=32):
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(bins)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(pct, seed=1)
    if mask is not None:
        R.SetMetricFixedMask(mask)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(lr, 1e-4, iters, relaxationFactor=0.6)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel(shrink)
    R.SetSmoothingSigmasPerLevel(smooth)
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    R.SetInitialTransform(tx, inPlace=True)
    return R


def rotation_candidates(swap_axes=None):
    """Identity, 180 deg about each axis, and (optionally) 90 deg axis swaps. The orientation check (§1.2) decides which
    to include; the default set covers subjects scanned upside down or reversed."""
    I = np.eye(3)
    rots = [I]
    for ax in range(3):
        R = -np.eye(3); R[ax, ax] = 1          # 180 deg about axis `ax`
        rots.append(R)
    if swap_axes:
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            for s in (1, -1):
                R = np.eye(3); R[[a, b]] = R[[b, a]]; R[a] *= s
                if np.linalg.det(R) < 0:
                    R[b] *= -1
                rots.append(R)
    return rots


def metric_value(fixed, moving, tx, mask=None, bins=32):
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(bins)
    if mask is not None:
        R.SetMetricFixedMask(mask)
    R.SetMetricSamplingStrategy(R.NONE)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetInitialTransform(tx, inPlace=False)
    return R.MetricEvaluate(fixed, moving)


def register_robust(fixed, moving, fixed_mask=None, search_mm=6.0, step_mm=1.0, rotations=None, affine=True,
                    multistart=True, scale_limits=(0.85, 1.18)):
    """Rotation candidates x exhaustive translation search -> rigid -> affine, then a multi-start affine around the
    solution. Returns (transform, info). `fixed`/`moving` are SimpleITK float images."""
    rotations = rotations or rotation_candidates()
    if fixed_mask is not None:
        cen = fixed.TransformContinuousIndexToPhysicalPoint(np.argwhere(sitk.GetArrayFromImage(fixed_mask).T > 0).mean(0).tolist())
    else:
        cen = fixed.TransformContinuousIndexToPhysicalPoint((np.array(fixed.GetSize()) / 2).tolist())
    mc = moving.TransformContinuousIndexToPhysicalPoint((np.array(moving.GetSize()) / 2).tolist())
    best = None
    nstep = int(round(search_mm / step_mm))
    for ri, Rm in enumerate(rotations):
        init = sitk.Euler3DTransform(); init.SetCenter(cen); init.SetMatrix(Rm.ravel().tolist())
        init.SetTranslation((np.array(mc) - np.array(cen)).tolist())
        R = sitk.ImageRegistrationMethod(); R.SetMetricAsMattesMutualInformation(24)
        R.SetMetricSamplingStrategy(R.NONE); R.SetInterpolator(sitk.sitkLinear)
        if fixed_mask is not None:
            R.SetMetricFixedMask(fixed_mask)
        R.SetOptimizerAsExhaustive([0, 0, 0, nstep, nstep, nstep], stepLength=step_mm); R.SetOptimizerScales([1] * 6)
        R.SetShrinkFactorsPerLevel([4]); R.SetSmoothingSigmasPerLevel([2 * step_mm / 4]); R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        vals = []
        R.AddCommand(sitk.sitkIterationEvent, lambda: vals.append((R.GetMetricValue(), tuple(R.GetOptimizerPosition()))))
        R.SetInitialTransform(sitk.Euler3DTransform(init), inPlace=True)
        R.Execute(fixed, moving)
        vals.sort(key=lambda v: v[0])
        for c in [v[1] for v in vals[:3]]:
            tx = sitk.Euler3DTransform(init); tx.SetParameters(c)
            _method(tx, [4, 2], [step_mm / 2, step_mm / 4], 200, 1.0, mask=fixed_mask).Execute(fixed, moving)
            v = metric_value(fixed, moving, tx, fixed_mask)
            if best is None or v < best[0]:
                best = (v, sitk.Euler3DTransform(tx), ri)
    rig = best[1]
    _method(rig, [4, 2, 1], [step_mm * .4, step_mm * .2, 0], 300, 0.5, mask=fixed_mask).Execute(fixed, moving)
    info = dict(rotation_index=best[2], rigid_metric=float(metric_value(fixed, moving, rig, fixed_mask)))
    if not affine:
        return rig, info
    aff = sitk.AffineTransform(3); aff.SetMatrix(rig.GetMatrix()); aff.SetTranslation(rig.GetTranslation()); aff.SetCenter(rig.GetCenter())
    _method(aff, [2, 1], [step_mm * .2, 0], 300, 0.3, mask=fixed_mask).Execute(fixed, moving)
    cands = [(metric_value(fixed, moving, aff, fixed_mask), sitk.AffineTransform(aff))]
    if multistart:
        for d in itertools.product([-0.08, 0, 0.08], repeat=3):
            if sum(x != 0 for x in d) != 1:
                continue
            e = sitk.Euler3DTransform(); e.SetCenter(aff.GetCenter()); e.SetRotation(*d)
            a = sitk.AffineTransform(aff)
            a.SetMatrix((np.array(a.GetMatrix()).reshape(3, 3) @ np.array(e.GetMatrix()).reshape(3, 3)).ravel().tolist())
            _method(a, [2, 1], [step_mm * .2, 0], 300, 0.08, mask=fixed_mask, pct=0.5).Execute(fixed, moving)
            cands.append((metric_value(fixed, moving, a, fixed_mask), a))
    ok = []
    for v, a in cands:
        sv = np.linalg.svd(np.array(a.GetMatrix()).reshape(3, 3), compute_uv=False)
        if scale_limits[0] < sv.min() and sv.max() < scale_limits[1]:
            ok.append((v, a, sv))
    if not ok:
        info.update(affine_fallback_rigid=True)
        return rig, info
    v, a, sv = min(ok, key=lambda x: x[0])
    info.update(affine_metric=float(v), affine_scales=sv.tolist(), n_starts=len(cands), affine_fallback_rigid=False)
    return a, info


def register_rigid_same_session(fixed, moving, fixed_mask=None):
    """DCE reference -> structural (same session): rigid, multi-start over the rotation candidates of small angles."""
    return register_robust(fixed, moving, fixed_mask=fixed_mask, search_mm=2.0, step_mm=0.5,
                           rotations=[np.eye(3)], affine=False)


def resample_to(moving, reference, transform, interp=sitk.sitkLinear, default=0.0):
    return sitk.Resample(moving, reference, transform, interp, default)


def map_mask(mask_img, reference, transform, threshold=0.5):
    """Map a binary mask with `transform` (reference points -> mask points); linear then > threshold."""
    m = sitk.Resample(sitk.Cast(mask_img, sitk.sitkFloat32), reference, transform, sitk.sitkLinear, 0.0)
    return sitk.Cast(m > threshold, sitk.sitkUInt8)


def dice(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))


def to_sitk(path):
    return sitk.ReadImage(str(path), sitk.sitkFloat32)


def arr(img):
    """SimpleITK -> numpy in (x, y, z) index order (same as nibabel)."""
    return np.transpose(sitk.GetArrayFromImage(img), (2, 1, 0))
