"""Denoising actions (PREPROCESS §4.1), applied only when approved at Gate 1. Each returns the new array and a
record of what changed (for the before/after figures and the log)."""
import numpy as np


def repair_frames(F, frames, mode="neighbour_mean"):
    """Replace flagged frames by the mean of their nearest unflagged neighbours (or mark for exclusion)."""
    F = F.copy(); bad = set(frames); done = []
    n = F.shape[-1]
    for k in sorted(bad):
        lo = next((j for j in range(k - 1, -1, -1) if j not in bad), None)
        hi = next((j for j in range(k + 1, n) if j not in bad), None)
        nb = [j for j in (lo, hi) if j is not None]
        if mode == "neighbour_mean" and nb:
            F[..., k] = np.mean([F[..., j] for j in nb], 0); done.append(k)
    return F, dict(repaired=done)


def exclude_frames(F, frames):
    keep = [k for k in range(F.shape[-1]) if k not in set(frames)]
    return F[..., keep], dict(kept=keep, excluded=sorted(set(frames)))


def rician_correct(F, sigma, mask, snr_thr=5.0):
    """S_corr = sqrt(max(S^2 - 2 sigma^2, 0)) in voxels of `mask` whose baseline SNR < snr_thr."""
    F = F.copy()
    low = mask & (F.mean(-1) / sigma < snr_thr)
    F[low] = np.sqrt(np.maximum(F[low] ** 2 - 2 * sigma ** 2, 0))
    return F, dict(n_voxels=int(low.sum()), sigma=float(sigma))


def intensity_drift_correct(F, t_min, rel_trend):
    """Divide each frame by the fitted relative trend (1 at baseline)."""
    return F / np.asarray(rel_trend)[None, None, None, :], dict(min=float(np.min(rel_trend)), max=float(np.max(rel_trend)))
