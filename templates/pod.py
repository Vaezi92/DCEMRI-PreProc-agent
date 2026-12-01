"""POD and the noise cutoff (PREPROCESS §4.2–4.6).

Ported from the Gd-DTPA exploration (templates/examples/gddtpa_pod_exploration/: robust_tests.py, erosion_test.py,
recon_error.py, lowrank_maxframe.py, noise_spectrum.py, baseline_test.py). Key lesson: a whole-series whiteness test
calls structured (non-stationary) modes white, so the cutoff uses late-window whiteness + reproducibility + changepoint.
"""
import numpy as np


# ---------------------------------------------------------------- decomposition
def decompose(C):
    """C: voxels x frames. Returns dict(mu, X, lam, W, energy). Temporal coefficients = W[:, k] (unit norm)."""
    C = np.asarray(C, np.float64)
    mu = C.mean(1, keepdims=True)
    X = C - mu
    lam, W = np.linalg.eigh(X.T @ X)
    o = np.argsort(lam)[::-1]
    lam, W = np.clip(lam[o], 0, None), W[:, o]
    for k in range(W.shape[1]):                     # deterministic sign: largest |entry| positive
        if W[np.argmax(np.abs(W[:, k])), k] < 0:
            W[:, k] *= -1
    return dict(mu=mu, X=X, lam=lam, W=W, energy=lam / lam.sum())


def spatial_modes(d, k):
    return d["X"] @ d["W"][:, :k] / np.sqrt(np.maximum(d["lam"][:k], 1e-12))


def reconstruct(d, r):
    W = d["W"][:, :r]
    return d["mu"] + (d["X"] @ W) @ W.T


# ---------------------------------------------------------------- statistics
def zn(X):
    X = X - X.mean(-1, keepdims=True)
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def ljung_box(X, L):
    X = np.atleast_2d(X); X = X - X.mean(1, keepdims=True); n = X.shape[1]; d = (X * X).sum(1)
    r = np.stack([(X[:, :-h] * X[:, h:]).sum(1) / d for h in range(1, L + 1)], 1)
    return n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, L + 1)), 1)


def null_vectors(n, earlier, n_null, rng):
    """Random unit vectors orthogonal to the constant and to `earlier` (n x k, orthonormal columns)."""
    B = np.hstack([np.ones((n, 1)) / np.sqrt(n), earlier])
    Z = rng.standard_normal((n_null, n)); Z -= (Z @ B) @ B.T
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)


def changepoint(y):
    """First index (1-based mode number) of the low level of the best two-level step fit."""
    y = np.asarray(y, float); best = (np.inf, None)
    for c in range(2, len(y) - 2):
        sse = ((y[:c] - y[:c].mean()) ** 2).sum() + ((y[c:] - y[c:].mean()) ** 2).sum()
        if sse < best[0]:
            best = (sse, c)
    return best[1] + 1


def best_match(Va_rows, partner_W, k, window):
    """mean over partners of max_{m in k-2..k+2} |corr(Va_row, partner mode m)| on aligned frames.
    Va_rows: (m, T) candidates; partner_W: list of (frames x modes) arrays already on the same aligned frames."""
    A = zn(Va_rows); vals = []
    for Wb in partner_W:
        Cb = zn(Wb[:, max(0, k - window): k + window + 1].T)
        vals.append(np.abs(A @ Cb.T).max(1))
    return np.mean(vals, 0)


# ---------------------------------------------------------------- cutoff analysis
def cutoff_analysis(W, partners, late, n_modes=30, lags=8, n_null=2000, window=2, align=slice(None), seed=0):
    """W: frames x modes (this subject). partners: list of frames x modes arrays of OTHER subjects or the other
    hemisphere, already cut to the aligned frames `align` of this subject. late: slice of frames for the whiteness test.
    Returns (rows, cutoff)."""
    rng = np.random.default_rng(seed)
    n = W.shape[0]; K = min(n_modes, n - 1); rows = []
    for k in range(K):
        Z = null_vectors(n, W[:, :k], n_null, rng)
        qo, qn = ljung_box(W[late, k], lags)[0], ljung_box(Z[:, late], lags)
        ro = best_match(W[align, k][None], partners, k, window)[0]
        rn = best_match(Z[:, align], partners, k, window)
        p_late = float((qn >= qo).mean() + 1 / n_null); p_rep = float((rn >= ro).mean() + 1 / n_null)
        verdict = "structured" if (p_late < 0.05 and p_rep < 0.01) else ("borderline" if (p_late < 0.05 or p_rep < 0.01) else "random")
        rows.append(dict(mode=k + 1, p_late=p_late, repro=float(ro), repro_null95=float(np.percentile(rn, 95)),
                         p_repro=p_rep, verdict=verdict))
    cut = changepoint([r["repro"] for r in rows]) if len(rows) >= 6 else None
    return rows, cut


def hemisphere_split(coords_vox, affine, mask_coords_center=None):
    """Boolean (left) for voxel coordinates, split at the brain's centre of mass along the voxel axis closest to world x.
    Flag: assumes the brain is roughly centred and symmetric (check the review sheet)."""
    ax = int(np.argmax(np.abs(affine[:3, :3])[0]))
    c = coords_vox[:, ax].mean() if mask_coords_center is None else mask_coords_center
    return coords_vox[:, ax] < c, ax, float(c)


# ---------------------------------------------------------------- errors and spectra
def error_curve(d, C_full):
    """Relative L2 error vs rank, against the full data and against the mean-removed data."""
    lam = d["lam"]; tail = np.sqrt(np.clip(lam.sum() - np.cumsum(lam), 0, None))
    return dict(vs_data=(tail / np.linalg.norm(C_full)).tolist(), vs_fluct=(tail / np.linalg.norm(d["X"])).tolist())


def frame_errors(d, C_full, r):
    E = C_full - reconstruct(d, r)
    fe = np.linalg.norm(E, axis=0)
    return dict(abs=fe.tolist(), rel=(fe / np.maximum(np.linalg.norm(C_full, axis=0), 1e-12)).tolist(),
                worst_frame=int(np.argmax(fe))), E


def residual_spectrum(d, r, dt_s, frames=slice(None), n_null=3000, seed=3):
    """Energy-weighted power spectrum of the discarded modes (Hann window) with a white-noise 95 % band."""
    rng = np.random.default_rng(seed)
    lam, W = d["lam"], d["W"]; n = W.shape[0]; m = n - 1 - r
    def spec(Y):
        nn = Y.shape[1]; w = np.hanning(nn)
        P = np.abs(np.fft.rfft((Y - Y.mean(1, keepdims=True)) * w, axis=1)) ** 2
        return np.fft.rfftfreq(nn, dt_s)[1:], P[:, 1:]
    f, P = spec(W[:, r:n - 1].T[:, frames]); Pw = (lam[r:n - 1, None] * P).sum(0); Pw /= Pw.mean()
    Z = null_vectors(n, W[:, :r], n_null, rng)
    _, Pz = spec(Z[:, frames]); Pz /= Pz.mean()
    idx = rng.integers(0, n_null, (300, m))
    Pn = (lam[r:n - 1][None, :, None] * Pz[idx]).sum(1); Pn /= Pn.mean(1, keepdims=True)
    lo, hi = np.percentile(Pn, [2.5, 97.5], axis=0)
    k = int(np.argmax(Pw))
    return dict(freq_mHz=(f * 1e3).tolist(), power=Pw.tolist(), null_lo=lo.tolist(), null_hi=hi.tolist(),
                nyquist_mHz=float(1e3 / (2 * dt_s)), peak_mHz=float(f[k] * 1e3), peak_above_null=bool(Pw[k] > hi[k]))


def artifact_flags(W, rows, fd=None, shift=None, flagged_frames=(), thr=0.5):
    """Possible-artifact flags for structured modes (PREPROCESS §4.3 step 5). fd/shift: per-frame traces on the
    same frames as W."""
    out = []
    for r in rows:
        k = r["mode"] - 1; why = []
        v = W[:, k]
        for name, tr in (("FD", fd), ("shift", shift)):
            if tr is not None:
                tr = np.atleast_2d(np.asarray(tr, float).T) if np.ndim(tr) > 1 else np.atleast_2d(tr)
                for row in tr:
                    if np.std(row) > 0 and abs(np.corrcoef(v, row)[0, 1]) > thr:
                        why.append(f"correlates with {name} (|r|>{thr})"); break
        for f in flagged_frames:
            if 0 < f < len(v) - 1 and abs(v[f] - 0.5 * (v[f - 1] + v[f + 1])) > 4 * np.std(np.diff(v)):
                why.append(f"jump at flagged frame {f}")
        if r["verdict"] != "random" and why:
            out.append(dict(mode=r["mode"], reasons=why))
    return out
