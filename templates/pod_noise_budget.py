"""How much of the POD residual is noise, and where/when the rest is (PREPROCESS §4.4–4.6). TEMPLATE: read for ideas.

Lessons behind this module:
- "the tail is flat, so it is noise" is a claim; expected_noise_energy() turns it into a number: the energy white noise
  of the measured sigma would put into the mean-removed matrix, compared with the energy left after rank r;
- a background-air sigma can exceed the brain's (it gave more expected noise than the whole residual); prefer brain
  estimates (baseline-frame differences, second-difference N_t) and report the range;
- global energy and late-window whiteness can both miss short, local structure (e.g. fast tracer arrival near an
  injection site during infusion). residual_excess_by_frame() compares the residual per frame with the noise expected
  per frame, so such windows show up; then look at residual maps of those frames;
- reproducibility (R_k) may never reach its null level; the changepoint then marks the sharpest drop, not the start of
  noise. Say so in the report.
"""
import numpy as np


def changepoint_high_low(y, min_seg=1):
    """Best two-level step fit with the first segment HIGHER than the second; returns the 1-based index of the first
    low value (the first 'random' mode when y = R_k)."""
    y = np.asarray(y, float); best = None
    for c in range(min_seg, len(y) - min_seg + 1):
        a, b = y[:c], y[c:]
        if len(b) == 0 or a.mean() <= b.mean():
            continue
        sse = ((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, c)
    return None if best is None else best[1] + 1


def second_diff_sigma(X, frames=None):
    """Per-row noise SD from N_t = x_t - (x_{t-1} + x_{t+1})/2 (var = 1.5 sigma^2 for white noise). X: rows x frames.
    Restrict `frames` to a slow part of the curve: curvature of real signal inflates it."""
    N = X[:, 1:-1] - 0.5 * (X[:, :-2] + X[:, 2:])
    if frames is not None:
        N = N[:, frames]
    return np.sqrt((N ** 2).mean(1) / 1.5)


def expected_noise_energy(X, sigma_rows):
    """Expected energy of white noise with per-row SD sigma_rows in the time-mean-removed X (rows x T), as a fraction of
    that matrix's energy. For relative enhancement in %, sigma_rows = 100 * sigma_signal / S0 per voxel."""
    T = X.shape[1]
    Xc = X - X.mean(1, keepdims=True)
    return float(((np.asarray(sigma_rows) ** 2) * (T - 1)).sum() / (Xc ** 2).sum())


def residual_energy_fraction(s, r):
    """Fraction of mean-removed energy left after rank r, from singular values s."""
    e = np.asarray(s, float) ** 2
    return float(e[r:].sum() / e.sum())


def noise_budget(X, s, r, sigma_estimates):
    """Table: for each named sigma estimate (per-row array or scalar broadcast), expected noise share vs the residual
    share at rank r. Noise in the residual is ~ (T-1-r)/(T-1) of the expected share."""
    T = X.shape[1]; res = residual_energy_fraction(s, r)
    rows = []
    for name, sig in sigma_estimates.items():
        sig = np.broadcast_to(np.asarray(sig, float), (X.shape[0],))
        exp = expected_noise_energy(X, sig)
        rows.append(dict(estimate=name, expected_noise_share=exp, expected_in_residual=exp * (T - 1 - r) / (T - 1),
                         residual_share=res, ratio_residual_to_noise=res / max(exp * (T - 1 - r) / (T - 1), 1e-12)))
    return rows


def residual_excess_by_frame(X, Xr, sigma_rows):
    """Per frame: residual energy / expected noise energy (≈ 1 where the residual is noise). Peaks mark frames where
    the rank-r reconstruction misses structure; inspect residual maps there."""
    R = X - Xr
    e = (R ** 2).sum(0)
    n = (np.asarray(sigma_rows) ** 2).sum()
    return e / max(n, 1e-12)
