"""Noise detectors (PREPROCESS §2.7). Detect only; actions are applied after Gate 1 (denoise.py).

Revised from the Gd-DTPA exploration (templates/examples/gddtpa_pod_exploration/: baseline_noise.py, drift_spike.py,
spike_isolated.py). Lessons kept: second differences remove slow enhancement; spike search uses NO window and an
isolation test outside the low-k core; infusion/motion frames are not spikes; detectors are validated by injection.
"""
import numpy as np
from scipy import ndimage as ndi

RAYLEIGH_SD = np.sqrt(2 - np.pi / 2)        # SD of a Rayleigh variable = 0.655 sigma
RAYLEIGH_MEAN = np.sqrt(np.pi / 2)          # mean = 1.2533 sigma


def rsd(x):
    x = np.asarray(x)
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def second_diff(F, k):
    return F[..., k] - 0.5 * (F[..., k - 1] + F[..., k + 1])


def local_rms(x, sigma_vox=3):
    return np.sqrt(ndi.gaussian_filter(x * x, sigma_vox) + 1e-12)


def background_mask(head, border=2, gap=3):
    b = np.zeros(head.shape, bool)
    b[border:-border, border:-border, border:-border] = True
    return ~ndi.binary_dilation(head, iterations=gap) & b


# ---------------------------------------------------------------- thermal / Rician
def thermal(F, nb, head, bg, brain=None):
    """Noise from baseline-frame differences (head) and from background magnitude (Rayleigh)."""
    D = [F[..., j + 1] - F[..., j] for j in range(nb - 1)]
    out = dict(head_sd_from_baseline_diffs=[float(rsd(d[head]) / np.sqrt(2)) for d in D])
    base = F[..., :nb].mean(-1)
    out["sigma_from_background_mean"] = float(F[..., 0][bg].mean() / RAYLEIGH_MEAN)
    out["sigma_from_background_sd"] = float(F[..., 0][bg].std() / RAYLEIGH_SD)
    sig = out["sigma_from_background_mean"]
    m = brain if brain is not None else head
    snr = base[m] / sig
    out.update(snr_median=float(np.median(snr)), frac_snr_below_5=float((snr < 5).mean()))
    return out


# ---------------------------------------------------------------- frame-level noise and outlier frames
def frame_noise(F, head, bg, k_mad=5.0):
    ks = list(range(1, F.shape[-1] - 1))
    h = np.array([rsd(second_diff(F, k)[head]) / np.sqrt(1.5) for k in ks])
    b = np.array([rsd(second_diff(F, k)[bg]) / np.sqrt(1.5) for k in ks])
    flag = lambda x: [int(ks[i]) for i in np.where(x > np.median(x) + k_mad * rsd(x))[0]]
    return dict(frames=ks, head_sd=h.tolist(), bg_sd=b.tolist(), outlier_frames_head=flag(h), outlier_frames_bg=flag(b),
                bg_mean=[float(F[..., k][bg].mean()) for k in range(F.shape[-1])])


# ---------------------------------------------------------------- outlier voxels: do baseline outliers recur?
def outlier_recurrence(F, nb, late_frames, head, z=5.0):
    zD = [d / local_rms(d) for d in (F[..., j + 1] - F[..., j] for j in range(nb - 1))]
    Ob = np.zeros(head.shape, bool)
    for zz in zD:
        Ob |= (np.abs(zz) > z) & head
    cnt = np.zeros(head.shape, int); allc = 0
    for k in late_frames:
        N = second_diff(F, k); o = (np.abs(N / local_rms(N)) > z) & head
        cnt += o; allc += o.sum()
    nl = max(len(late_frames), 1)
    p_all = allc / (head.sum() * nl)
    p_b = cnt[Ob].mean() / nl if Ob.any() else 0.0
    return dict(n_baseline_outliers=int(Ob.sum()), frac_baseline_outliers=float(Ob.sum() / head.sum()),
                gaussian_expectation=float(5.7e-7 * len(zD)), recurrence_rate_baseline_outliers=float(p_b),
                recurrence_rate_all=float(p_all), enrichment=float(p_b / p_all) if p_all > 0 else None,
                recurring_voxels=[[int(v) for v in i] + [int(cnt[tuple(i)])] for i in np.argwhere((cnt > 0) & Ob)])


# ---------------------------------------------------------------- ghosting / repeatable noise-strength pattern
def ghost_map(F, late_frames, bg):
    """Temporal SD of second differences over late frames, and a per-axis stripe score in the background
    (max plane mean / median plane mean). Stripes along one axis that leave the head suggest phase-encode ghosting."""
    N = np.stack([second_diff(F, k) for k in late_frames], -1)
    sd = N.std(-1)
    score = []
    for ax in range(3):
        o = tuple(a for a in range(3) if a != ax)
        num = (sd * bg).sum(o); den = bg.sum(o); ok = den > 50
        p = num[ok] / den[ok]
        score.append(float(p.max() / np.median(p)) if ok.any() else None)
    return sd, dict(stripe_score_per_axis=score)


def noise_map_repeatability(F, nb, late_frames, mask):
    """corr of log local-noise maps, baseline differences vs late second differences (inside `mask`)."""
    D = np.mean([(F[..., j + 1] - F[..., j]) ** 2 / 2 for j in range(nb - 1)], 0)
    L = np.mean([second_diff(F, k) ** 2 / 1.5 for k in late_frames], 0)
    a, b = np.log(ndi.gaussian_filter(D, 3) + 1e-9)[mask], np.log(ndi.gaussian_filter(L, 3) + 1e-9)[mask]
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------- intensity drift
def intensity_drift(F, t_min, nonbrain, bg, nb, fit_after_min=60.0):
    base_nb = F[..., :nb].mean(-1)
    ref = np.array([np.median(F[..., k][nonbrain]) for k in range(F.shape[-1])]) / np.median(base_nb[nonbrain])
    bgm = np.array([F[..., k][bg].mean() for k in range(F.shape[-1])]); bgm /= bgm[:nb].mean()
    late = np.asarray(t_min) >= fit_after_min
    slope = lambda y: float(np.polyfit(np.asarray(t_min)[late], y[late], 1)[0] * 60 * 100) if late.sum() > 3 else None
    return dict(nonbrain_rel=ref.tolist(), bg_mean_rel=bgm.tolist(), nonbrain_slope_pct_per_h=slope(ref),
                bg_slope_pct_per_h=slope(bgm), fit_after_min=fit_after_min)


# ---------------------------------------------------------------- RF spikes (validated) and zipper planes
def _spike_scores(P, core, ratio_thr, iso_thr):
    med = np.median(P, 0) + 1e-6
    ker = np.ones((3, 3, 3), np.float32); ker[1, 1, 1] = 0; ker /= 26
    best, hits = [], []
    for i in range(P.shape[0]):
        q = P[i] / med; q[core] = 0
        iso = P[i] / (ndi.convolve(P[i], ker, mode="wrap") + 1e-6)
        s = np.where(iso > iso_thr, q, 0); j = int(np.argmax(s)); best.append(float(s.flat[j]))
        if s.flat[j] > ratio_thr:
            hits.append(dict(index=i, ratio=float(q.flat[j]), isolation=float(iso.flat[j]),
                             k=[int(v) for v in np.unravel_index(j, q.shape)]))
    return best, hits


def spikes(F, ratio_thr=100.0, iso_thr=10.0, core_k=6, validate=True, rng_seed=0):
    """Isolated k-space points in |FFT3(second difference)|^2 (no window). Returns per-frame scores, hits and, if
    `validate`, the scores of synthetic plane-wave spikes at 5 % and 10 % of the noise SD injected into one frame."""
    ks = list(range(1, F.shape[-1] - 1))
    NN = [second_diff(F, k) for k in ks]
    synth = []
    if validate:
        i0 = len(NN) * 3 // 4; sd = rsd(NN[i0]); x = np.indices(F.shape[:3]); rng = np.random.default_rng(rng_seed)
        for amp in (0.10, 0.05):
            kv = [int(rng.integers(core_k + 4, s // 2 - 2)) for s in F.shape[:3]]
            NN.append(NN[i0] + amp * sd * 2 * np.cos(2 * np.pi * sum(kv[a] * x[a] / F.shape[a] for a in range(3))))
            synth.append(dict(amp_of_noise_sd=amp, k=kv))
        del x
    P = np.stack([np.abs(np.fft.fftn(v)).astype(np.float32) ** 2 for v in NN]); del NN
    kk = [np.minimum(np.arange(s), s - np.arange(s)) for s in F.shape[:3]]
    core = (kk[0][:, None, None] <= core_k) & (kk[1][None, :, None] <= core_k) & (kk[2][None, None, :] <= core_k)
    best, hits = _spike_scores(P, core, ratio_thr, iso_thr)
    nreal = len(ks)
    for s, sc in zip(synth, best[nreal:]):
        s["score"] = sc
    real_hits = [dict(h, frame=ks[h["index"]]) for h in hits if h["index"] < nreal]
    return dict(frames=ks, score_per_frame=best[:nreal], spikes=real_hits, synthetic=synth, threshold=ratio_thr,
                detector_valid=bool(all(s["score"] > ratio_thr for s in synth)) if synth else None)


def zipper(F, bg, z_thr=8.0, persist=3):
    flags = {0: {}, 1: {}, 2: {}}
    for k in range(1, F.shape[-1] - 1):
        A = np.abs(second_diff(F, k)) * bg
        for ax in range(3):
            o = tuple(a for a in range(3) if a != ax)
            num, den = A.sum(o), bg.sum(o); ok = den > 200
            p = np.full(num.shape, np.nan); p[ok] = num[ok] / den[ok]
            z = (p - np.nanmedian(p)) / (rsd(p[ok]) + 1e-9)
            for pl in np.where(np.abs(np.nan_to_num(z)) > z_thr)[0]:
                flags[ax].setdefault(int(pl), []).append(k)
    persistent = {ax: {pl: fr for pl, fr in d.items() if len(fr) >= persist} for ax, d in flags.items()}
    return dict(any=flags, persistent=persistent)
