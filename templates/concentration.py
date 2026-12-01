"""Signal -> concentration (PREPROCESS §3.1). Vectorized forms of the Mortensen et al. author code
(templates/examples/author_mortensen2025/dce_mri_calc_{B1,T1,concentration}.py), as revised in templates/examples/earlier_preprocessing/
step01_preprocess.py / step01b_concentration.py. All parameters come from study.yaml."""
import numpy as np
from scipy import ndimage as ndi


def relative_enhancement(F, nb, baseline_frames=None):
    """(S - S0)/S0 x 100 with S0 = mean of the baseline frames (or of `baseline_frames`)."""
    idx = list(range(nb)) if baseline_frames is None else list(baseline_frames)
    S0 = F[..., idx].mean(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        er = (F - S0[..., None]) / S0[..., None] * 100.0
    return np.where(np.isfinite(er), er, 0).astype(np.float32), S0


def b1_double_angle(fa1_img, fa2_img, theta_deg, zooms, smooth_mm=0.3):
    """cos(alpha) = S(2 theta) / (2 S(theta)); B1 = alpha / theta (author formula)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.degrees(np.arccos(fa2_img / (fa1_img + 1e-6) / 2))
    b1 = np.nan_to_num(np.abs(a) / theta_deg)
    return ndi.gaussian_filter(b1, smooth_mm / np.asarray(zooms)).astype(np.float32)


def t1_vfa(vfa, b1, tr_ms, flips_deg):
    """Linearised SPGR fit (author method), T1 in ms clipped to [0, 10000]."""
    tr = tr_ms / 1000
    fa = np.radians(np.asarray(flips_deg))[None, None, None, :] * b1[..., None]
    with np.errstate(invalid="ignore", divide="ignore"):
        y, x = vfa / np.sin(fa), vfa / np.tan(fa)
        xm, ym = x.mean(-1, keepdims=True), y.mean(-1, keepdims=True)
        slope = ((x - xm) * (y - ym)).sum(-1) / ((x - xm) ** 2).sum(-1)
        t1 = -tr / np.log(slope)
    return np.clip(np.nan_to_num(t1, nan=0.0, posinf=10.0, neginf=0.0), 0, 10) * 1000


def spgr_concentration(er_pct, t1_ms, b1, r1_per_s_per_mM, tr_ms, flip_deg):
    """Invert the SPGR enhancement ratio to concentration in mM (author formula, all frames at once)."""
    eps = 1e-10
    fa, tr = np.radians(flip_deg), tr_ms * 1e-3
    T1t, b = (t1_ms * 1e-3)[..., None], b1[..., None]
    ckr = er_pct / 100.0 + 1
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        e = np.exp(tr / T1t)
        ck5 = (ckr * e * (e - 1) - e * (e - np.cos(b * fa)) + eps) / (ckr * np.cos(b * fa) * (e - 1) - (e - np.cos(b * fa)) + eps)
        return (1 / (-tr / np.log(ck5))) / r1_per_s_per_mM


def assumed_t1_map(csf_fraction, t1_tissue_ms, t1_csf_ms):
    """Tier B: 1/T1 = f/T1_csf + (1 - f)/T1_tissue."""
    return 1.0 / (csf_fraction / t1_csf_ms + (1 - csf_fraction) / t1_tissue_ms)


def validity(conc, infusate_mM=None, floor=-0.05, tier="C", ser_max_pct=None, ser_floor_pct=None):
    """Voxel valid if finite at every frame and inside the physical bounds (tier A/B) or the linear SER range (C)."""
    ok = np.isfinite(conc).all(-1)
    if tier in ("A", "B"):
        if infusate_mM:
            ok &= np.nanmax(conc, -1) <= infusate_mM
        ok &= np.nanmin(conc, -1) >= floor
    else:
        if ser_max_pct:
            ok &= np.nanmax(conc, -1) <= ser_max_pct
        if ser_floor_pct is not None:
            ok &= np.nanmin(conc, -1) >= ser_floor_pct
    return ok
