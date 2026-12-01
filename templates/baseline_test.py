# ORIGINAL SCRIPT FROM AN EARLIER STUDY - read for ideas, do not run. Paths are that study's; its frame interval and
# voxel sizes were removed (set to None): take them from study/study.yaml and the NIfTI header of the current data.
"""Does dropping the pre-injection baseline frames change the POD? A = all frames (as before); B = frames >= nbase only
(S0 for RE still = mean of the baseline frames). Compare: energy, spatial modes 1-6 (|r| of U, best match among 1-8),
temporal coefficients on the shared frames, noise cutoff (late-window Ljung-Box + cross-rat R + changepoint, as before),
reconstruction error on the shared post-baseline frames at rank 3, 4, cutoff."""
import json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
FRAME_INTERVAL_S = None  # was the earlier study's value; use dce.frame_interval_s from study/study.yaml
POD = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/POD_analysis'
OUT = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/tmp/pod_temporal_randomness'
RATS = [f'rat-{i:02d}' for i in range(1, 9)]; DT = FRAME_INTERVAL_S / 60; NM = 30; NN = 2000; L = 8; rng = np.random.default_rng(5)
def lb(X, L):
    X = np.atleast_2d(X); X = X - X.mean(1, keepdims=True); n = X.shape[1]; d = (X * X).sum(1)
    rr = np.stack([(X[:, :-h] * X[:, h:]).sum(1) / d for h in range(1, L + 1)], 1)
    return n * (n + 2) * np.sum(rr ** 2 / (n - np.arange(1, L + 1)), 1)
def zn(X): X = X - X.mean(-1, keepdims=True); return X / np.linalg.norm(X, axis=-1, keepdims=True)
def changepoint(y):
    y = np.asarray(y); best = (np.inf, None)
    for c in range(2, len(y) - 2):
        sse = ((y[:c] - y[:c].mean())**2).sum() + ((y[c:] - y[c:].mean())**2).sum()
        if sse < best[0]: best = (sse, c)
    return best[1] + 1
D = {}
for r in RATS:
    d = np.load(f'{POD}/hypotheses/idea_spectrum_decay/cache/gd_rat-{r[-2:]}_relenh.npz')
    D[r] = dict(RE=d['RE'][d['valid']].astype(np.float64), nb=int(d['nbase']))
def pod(RE):
    mu = RE.mean(1, keepdims=True); X = RE - mu; lam, W = np.linalg.eigh(X.T @ X); o = np.argsort(lam)[::-1]
    lam, W = np.clip(lam[o], 0, None), W[:, o]; return mu, X, lam, W
P = {}
for r in RATS:
    RE, nb = D[r]['RE'], D[r]['nb']
    P[(r, 'A')] = pod(RE) + (0,); P[(r, 'B')] = pod(RE[:, nb:]) + (nb,)
# cutoff test per variant
def cutoffs(var):
    V = {r: P[(r, var)][3].T for r in RATS}; off = {r: P[(r, var)][4] for r in RATS}
    a0 = {r: D[r]['nb'] - off[r] for r in RATS}                   # index of arrival in this variant
    pre = min(a0.values()); post = min(V[r].shape[1] - a0[r] for r in RATS)
    common = lambda r, X: X[..., a0[r] - pre: a0[r] + post]; out = {}
    for a in RATS:
        n = V[a].shape[0]; late = slice(a0[a] + int(np.ceil(40 / DT)), n); rows = []
        for k in range(NM):
            B = np.vstack([np.ones(n) / np.sqrt(n), V[a][:k]]).T; Z = rng.standard_normal((NN, n)); Z -= (Z @ B) @ B.T; Z = zn(Z)
            rep = lambda Xa: np.mean([np.abs(zn(common(a, Xa)) @ zn(common(b, V[b][max(0, k - 2): k + 3])).T).max(1) for b in RATS if b != a], 0)
            qo, qn = lb(V[a][k, late], L)[0], lb(Z[:, late], L); ro, rn = rep(V[a][k:k + 1])[0], rep(Z)
            rows.append(dict(p_late=float((qn >= qo).mean() + 1 / NN), repro=float(ro), p_repro=float((rn >= ro).mean() + 1 / NN)))
        out[a] = dict(cut=changepoint([x['repro'] for x in rows]), modes=rows)
    return out
CUTS = {v: cutoffs(v) for v in 'AB'}
res = {}
for r in RATS:
    RE, nb = D[r]['RE'], D[r]['nb']; muA, XA, lA, WA, _ = P[(r, 'A')]; muB, XB, lB, WB, _ = P[(r, 'B')]
    UA = XA @ WA[:, :8] / np.sqrt(lA[:8]); UB = XB @ WB[:, :8] / np.sqrt(lB[:8])
    C = np.abs(zn(UA.T) @ zn(UB.T).T)                                  # 8x8 |r| spatial
    Ct = np.abs(zn(WA[nb:, :8].T) @ zn(WB[:, :8].T).T)                 # temporal on shared frames
    REp = RE[:, nb:]; err = {}
    for k in [3, 4, CUTS['A'][r]['cut'] - 1]:
        RA = (muA + XA @ WA[:, :k] @ WA[:, :k].T)[:, nb:]; RB = muB + XB @ WB[:, :k] @ WB[:, :k].T
        err[k] = (float(np.linalg.norm(REp - RA) / np.linalg.norm(REp)), float(np.linalg.norm(REp - RB) / np.linalg.norm(REp)))
    res[r] = dict(nbase=nb, energyA=(lA[:6] / lA.sum()).tolist(), energyB=(lB[:6] / lB.sum()).tolist(),
                  spatial_r_same_index=[float(C[k, k]) for k in range(6)], spatial_best_match=[int(np.argmax(C[k])) + 1 for k in range(6)],
                  spatial_r_best=[float(C[k].max()) for k in range(6)], temporal_r_same_index=[float(Ct[k, k]) for k in range(6)],
                  cutA=CUTS['A'][r]['cut'], cutB=CUTS['B'][r]['cut'], err_postbaseline=err,
                  reproA=[x['repro'] for x in CUTS['A'][r]['modes']], reproB=[x['repro'] for x in CUTS['B'][r]['modes']])
    print(f"{r} nb={nb} | energy% A {np.round(100*lA[:4]/lA.sum(),1)} B {np.round(100*lB[:4]/lB.sum(),1)} | spatial |r| modes1-6 "
          f"{np.round(res[r]['spatial_r_same_index'],2)} | cut A {res[r]['cutA']} B {res[r]['cutB']} | err(A,B) " +
          ' '.join(f'r{k}:{100*a:.2f}/{100*b:.2f}' for k, (a, b) in err.items()))
json.dump(res, open(f'{OUT}/results_baseline_test.json', 'w'), indent=1)
# figure
plt.rcParams.update({'font.size': 9}); fig, axs = plt.subplots(2, 3, figsize=(17, 9.5), gridspec_kw=dict(hspace=.4, wspace=.28))
ax = axs[0, 0]; S = np.array([res[r]['spatial_r_same_index'] for r in RATS]); im = ax.imshow(S, vmin=0, vmax=1, cmap='viridis')
for i in range(8):
    for j in range(6): ax.text(j, i, f'{S[i, j]:.2f}', ha='center', va='center', fontsize=8, color='w' if S[i, j] < .7 else 'k')
ax.set_yticks(range(8)); ax.set_yticklabels(RATS); ax.set_xticks(range(6)); ax.set_xticklabels(range(1, 7)); ax.set_xlabel('mode')
ax.set_title('Spatial mode |r|: all frames vs baseline removed'); plt.colorbar(im, ax=ax, fraction=.04)
ax = axs[0, 1]; T = np.array([res[r]['temporal_r_same_index'] for r in RATS]); im = ax.imshow(T, vmin=0, vmax=1, cmap='viridis')
for i in range(8):
    for j in range(6): ax.text(j, i, f'{T[i, j]:.2f}', ha='center', va='center', fontsize=8, color='w' if T[i, j] < .7 else 'k')
ax.set_yticks(range(8)); ax.set_yticklabels(RATS); ax.set_xticks(range(6)); ax.set_xticklabels(range(1, 7)); ax.set_xlabel('mode')
ax.set_title('Temporal coefficient |r| on the shared frames')
ax = axs[0, 2]; x = np.arange(8)
for j, (v, c) in enumerate([('energyA', 'k'), ('energyB', '#c0392b')]):
    ax.bar(x + (j - .5) * .38, [100 * res[r][v][0] for r in RATS], .38, color=c, alpha=.85, label=('all frames' if j == 0 else 'baseline removed') + ' — mode 1')
    ax.bar(x + (j - .5) * .38, [100 * res[r][v][1] for r in RATS], .38, bottom=[100 * res[r][v][0] for r in RATS], color=c, alpha=.4, label=('all frames' if j == 0 else 'baseline removed') + ' — mode 2')
ax.set_xticks(x); ax.set_xticklabels(RATS, fontsize=8); ax.set_ylabel('energy (%)'); ax.legend(fontsize=7, loc='lower right'); ax.set_title('Energy of modes 1 and 2')
ax = axs[1, 0]
for i, r in enumerate(RATS):
    ax.plot(range(1, NM + 1), res[r]['reproA'], '-', color=plt.cm.tab10(i), lw=.8); ax.plot(range(1, NM + 1), res[r]['reproB'], '--', color=plt.cm.tab10(i), lw=.8)
ax.plot([], [], 'k-', label='all frames'); ax.plot([], [], 'k--', label='baseline removed'); ax.legend(fontsize=7); ax.set_ylim(0, 1)
ax.set_xlabel('mode'); ax.set_ylabel('cross-rat R'); ax.set_title('Cross-rat reproducibility (noise cutoff test)')
ax = axs[1, 1]; ax.plot(x, [res[r]['cutA'] for r in RATS], 'ko-', label='all frames'); ax.plot(x, [res[r]['cutB'] for r in RATS], 's--', color='#c0392b', label='baseline removed')
ax.set_xticks(x); ax.set_xticklabels(RATS, fontsize=8); ax.set_ylabel('first random mode'); ax.legend(fontsize=7); ax.set_title('Noise cutoff'); ax.set_ylim(8, 16)
ax = axs[1, 2]
for j, (k, c) in enumerate([(3, '#999'), (4, '#555')]):
    ax.plot(x, [100 * res[r]['err_postbaseline'][k][0] for r in RATS], 'o-', color=c, label=f'rank {k}, all frames')
    ax.plot(x, [100 * res[r]['err_postbaseline'][k][1] for r in RATS], 's--', color=c, label=f'rank {k}, baseline removed')
ax.plot(x, [100 * list(res[r]['err_postbaseline'].values())[2][0] for r in RATS], 'o-', color='#c0392b', label='rank = cutoff−1, all frames')
ax.plot(x, [100 * list(res[r]['err_postbaseline'].values())[2][1] for r in RATS], 's--', color='#c0392b', label='rank = cutoff−1, baseline removed')
ax.set_xticks(x); ax.set_xticklabels(RATS, fontsize=8); ax.set_ylabel('relative L2 error on post-baseline frames (%)'); ax.legend(fontsize=6.5); ax.set_title('Reconstruction error, same frames')
fig.suptitle('POD with vs without the pre-injection baseline frames (Gd-DTPA, 8 rats; 2–3 baseline frames per rat)', fontsize=12)
fig.savefig(f'{OUT}/fig10_baseline_frames_test.png', dpi=120, bbox_inches='tight')
