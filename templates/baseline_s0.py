"""Baseline frames, S0, Rician correction and relative enhancement (PREPROCESS §1.2, §4.1). TEMPLATE: read for ideas.

Lessons behind this module:
- decide low-SNR voxels on the BASELINE signal, not the whole-series mean (enhancement would hide low-SNR voxels);
- a corrupted baseline frame (e.g. an RF spike) can simply be left out of S0 instead of being repaired;
- after Rician correction S0 can approach 0 in low-SNR voxels, so (S - S0)/S0 explodes. Those few voxels can carry a
  large share of the variance and dominate POD modes beyond the first two; low_snr_variance_share() measures this and
  edge_depth() shows whether they are partial-volume voxels at the mask edge. Keep them in the enhancement map but
  consider leaving them out of the POD matrix (and say so at the gate).
"""
import numpy as np
from scipy import ndimage as ndi


def detect_baseline(curve, min_base=2, rise_pct=2.0):
    """Number of baseline frames from a brain-mean curve: first frame above the early mean by rise_pct %, stepped back
    to the start of the rise. Compare with the user's value; disagreement is a question, not an override."""
    c = np.asarray(curve, float)
    n0 = max(min_base, 3)
    base = c[:n0].mean()
    above = np.where(c > base * (1 + rise_pct / 100))[0]
    above = above[above >= min_base]
    if len(above) == 0:
        return n0
    k = int(above[0])
    while k - 1 >= min_base and c[k - 1] > c[k - 2]:
        k -= 1
    return max(k, min_base)


def s0_frames(n_baseline, flagged_frames=()):
    """Baseline frames used for S0, minus flagged ones. Raise if none remain."""
    keep = [k for k in range(n_baseline) if k not in set(flagged_frames)]
    if not keep:
        raise ValueError("all baseline frames flagged; S0 needs a decision at the gate")
    return keep


def rician_correct_baseline(F, sigma, mask, n_baseline, snr_thr=5.0):
    """S_corr = sqrt(max(S^2 - 2 sigma^2, 0)) in mask voxels whose BASELINE mean / sigma < snr_thr.
    Returns corrected copy, the low-SNR mask and a record."""
    F = F.copy()
    snr = F[..., :n_baseline].mean(-1) / sigma
    low = mask & (snr < snr_thr)
    before = F[low]
    F[low] = np.sqrt(np.maximum(before ** 2 - 2 * sigma ** 2, 0))
    rec = dict(n_voxels=int(low.sum()), frac_of_mask=float(low.sum() / max(mask.sum(), 1)), sigma=float(sigma),
               snr_median_mask=float(np.median(snr[mask])), n_zeroed=int((F[low] == 0).sum()))
    return F, low, rec


def relative_enhancement(F, frames_s0, valid):
    """Tier C proxy: 100 (S - S0)/S0 with S0 = mean of frames_s0; 0 outside `valid` or where S0 <= 0."""
    S0 = F[..., frames_s0].mean(-1)
    ok = valid & (S0 > 0)
    E = np.zeros(F.shape, np.float32)
    E[ok] = 100 * (F[ok] - S0[ok, None]) / S0[ok, None]
    return E, S0


def low_snr_variance_share(X, low):
    """X: voxels x frames (POD matrix rows), low: boolean per row. Share of mean-removed variance carried by the
    low-SNR rows vs their share of rows. A ratio >> 1 means they will drive POD modes."""
    Xc = X - X.mean(1, keepdims=True)
    e = (Xc ** 2).sum(1)
    var_share = float(e[low].sum() / e.sum())
    row_share = float(low.mean())
    return dict(row_share=row_share, variance_share=var_share, ratio=var_share / max(row_share, 1e-12),
                max_abs_in_low=float(np.abs(X[low]).max()) if low.any() else 0.0)


def edge_depth(mask, sub):
    """Histogram of the depth (in voxels, 1 = outermost layer) of `sub` voxels inside `mask`, and the fraction of `sub`
    vs all of `mask` in the outer two layers. Mostly outer-layer -> partial-volume edge voxels."""
    d = ndi.distance_transform_edt(mask)
    h = np.bincount(np.minimum(d[sub].astype(int), 6), minlength=7)
    return dict(depth_hist_1_to_6plus=h[1:].tolist(), frac_sub_outer2=float((d[sub] <= 2).mean()),
                frac_mask_outer2=float((d[mask] <= 2).mean()))
