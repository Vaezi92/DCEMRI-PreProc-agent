# ORIGINAL SCRIPT FROM AN EARLIER STUDY - read for ideas, do not run. Paths are that study's; its frame interval and
# voxel sizes were removed (set to None): take them from study/study.yaml and the NIfTI header of the current data.
"""Power spectrum of the discarded (noise) part: residual E = RE - rank-r reconstruction, r = first random mode - 1.
Voxel-averaged periodogram = sum_{k>r} s_k^2 |FFT(w * v_k)|^2 (Hann window w). Whole series and post-infusion (>=25 min).
Sampling: dt = frame interval -> Nyquist = 1/(2 dt). Compared with the white-noise expectation (flat) via a null of
random vectors in the same orthogonal complement."""
import json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
FRAME_INTERVAL_S = None  # was the earlier study's value; use dce.frame_interval_s from study/study.yaml
POD = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/POD_analysis'
OUT = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/tmp/pod_temporal_randomness'
RATS = [f'rat-{i:02d}' for i in range(1, 9)]; DT = FRAME_INTERVAL_S; rng = np.random.default_rng(3)
CUT = {r: v['cut'] for r, v in json.load(open(f'{OUT}/results_erosion.json'))['0'].items()}
def spec(Y):            # Y: (m, n) rows -> mean power over rows, Hann window, freqs excl. 0
    n = Y.shape[1]; w = np.hanning(n); P = np.abs(np.fft.rfft((Y - Y.mean(1, keepdims=True)) * w, axis=1)) ** 2
    return np.fft.rfftfreq(n, DT)[1:], P[:, 1:]
res = {}; fig, axs = plt.subplots(2, 4, figsize=(17, 7.5), sharex=True); axs = axs.ravel()
for i, r in enumerate(RATS):
    d = np.load(f'{POD}/hypotheses/idea_spectrum_decay/cache/gd_rat-{r[-2:]}_relenh.npz')
    RE = d['RE'][d['valid']].astype(np.float64); nb = int(d['nbase']); X = RE - RE.mean(1, keepdims=True)
    lam, W = np.linalg.eigh(X.T @ X); o = np.argsort(lam)[::-1]; lam, W = np.clip(lam[o], 0, None), W[:, o]; n = len(lam)
    rk = CUT[r] - 1; out = {}
    for name, sl in [('whole series', slice(0, n)), ('after 25 min', slice(nb + int(np.ceil(25 * 60 / DT)), n))]:
        Vn = W[:, rk:n - 1].T[:, sl]                              # noise temporal coefficients (rows), segment
        f, P = spec(Vn); Pw = (lam[rk:n - 1, None] * P).sum(0); Pw /= Pw.mean()
        B = np.hstack([np.ones((n, 1)) / np.sqrt(n), W[:, :rk]]); Z = rng.standard_normal((3000, n)); Z -= Z @ B @ B.T
        Z /= np.linalg.norm(Z, axis=1, keepdims=True); _, Pz = spec(Z[:, sl]); Pz /= Pz.mean()
        # null for the energy-weighted sum: average of (n-1-rk) random rows weighted by lam
        m = n - 1 - rk; idx = rng.integers(0, 3000, (500, m)); Pnull = (lam[rk:n - 1][None, :, None] * Pz[idx]).sum(1); Pnull /= Pnull.mean(1, keepdims=True)
        lo, hi = np.percentile(Pnull, [2.5, 97.5], axis=0)
        k = int(np.argmax(Pw)); out[name] = dict(freq_mHz=(f * 1e3).tolist(), power=Pw.tolist(), null_lo=lo.tolist(), null_hi=hi.tolist(),
                                              peak_mHz=float(f[k] * 1e3), peak_cph=float(f[k] * 3600), peak_period_min=float(1 / f[k] / 60),
                                              peak_ratio=float(Pw[k] / np.median(Pw)), peak_above_null=bool(Pw[k] > hi[k]))
        ax = axs[i]; c = 'k' if name == 'whole series' else '#c0392b'
        ax.plot(f * 1e3, Pw, '-o', ms=2.5, color=c, label=f'{name}: peak {f[k]*1e3:.2f} mHz')
        if name == 'after 25 min': ax.fill_between(f * 1e3, lo, hi, color='#f5b7b1', alpha=.5, label='white-noise 95% band (after 25 min)')
    res[r] = {k2: {kk: vv for kk, vv in v.items() if kk not in ('freq_mHz', 'power', 'null_lo', 'null_hi')} for k2, v in out.items()}
    ax.set_title(f'{r} (noise = modes ≥{CUT[r]})'); ax.legend(fontsize=6.5); ax.set_ylabel('normalised power (1 = flat)')
    if i >= 4: ax.set_xlabel('frequency (mHz)')
    print(r, {k2: (round(v['peak_mHz'], 3), round(v['peak_period_min'], 1), round(v['peak_ratio'], 2), v['peak_above_null']) for k2, v in res[r].items()})
for ax in axs:
    sec = ax.secondary_xaxis('top', functions=(lambda x: x * 3.6, lambda x: x / 3.6)); sec.set_xlabel('cycles / hour', fontsize=7); sec.tick_params(labelsize=7)
fig.suptitle('Power spectrum of the discarded POD part (noise modes), Gd-DTPA. Nyquist = 1/(2 × frame interval)', fontsize=11)
fig.tight_layout(); fig.savefig(f'{OUT}/fig9_noise_spectrum.png', dpi=120)
json.dump(res, open(f'{OUT}/results_noise_spectrum.json', 'w'), indent=1)
