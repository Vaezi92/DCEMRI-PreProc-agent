# ORIGINAL SCRIPT FROM AN EARLIER STUDY - read for ideas, do not run. Paths are that study's; its frame interval and
# voxel sizes were removed (set to None): take them from study/study.yaml and the NIfTI header of the current data.
"""L2 error of the POD reconstruction that keeps only the structured modes (rank r = first random mode - 1, from
results_erosion.json, original mask), plus fixed r = 13 and the full error-vs-rank curve. Data = relative enhancement
RE (voxels x frames, original brain mask, valid voxels), the concentration proxy used for the POD.
X = RE - voxel temporal mean;  X_r = X V_r V_r^T;  residual E = X - X_r = RE - (mean + X_r).
Reported: ||E||_F / ||RE||_F (vs the original data) and ||E||_F / ||X||_F (vs the time-varying part)."""
import json, numpy as np, nibabel as nib
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
FRAME_INTERVAL_S = None  # was the earlier study's value; use dce.frame_interval_s from study/study.yaml
POD = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/POD_analysis'
OUT = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/tmp/pod_temporal_randomness'
RATS = [f'rat-{i:02d}' for i in range(1, 9)]; DT = FRAME_INTERVAL_S / 60
CUT = {r: v['cut'] for r, v in json.load(open(f'{OUT}/results_erosion.json'))['0'].items()}
mask = nib.load(f'{POD}/GdDTPA/cache/grid_brain_mask.nii.gz').get_fdata() > 0
res = {}; curves = {}; frame = {}; keep = {}
for r in RATS:
    d = np.load(f'{POD}/hypotheses/idea_spectrum_decay/cache/gd_rat-{r[-2:]}_relenh.npz')
    v = d['valid']; RE = d['RE'][v].astype(np.float64); nb = int(d['nbase']); n = RE.shape[1]
    mu = RE.mean(1, keepdims=True); X = RE - mu
    lam, W = np.linalg.eigh(X.T @ X); o = np.argsort(lam)[::-1]; lam, W = np.clip(lam[o], 0, None), W[:, o]
    nRE, nX = np.linalg.norm(RE), np.linalg.norm(X)
    tail = np.sqrt(np.clip(lam.sum() - np.cumsum(lam), 0, None))              # ||E|| for r = 1..n
    curves[r] = dict(vsRE=tail / nRE, vsX=tail / nX)
    rk = CUT[r] - 1; Vr = W[:, :rk]; E = X - (X @ Vr) @ Vr.T
    t = (np.arange(n) - nb) * DT
    frame[r] = dict(t=t, rms_E=np.sqrt((E ** 2).mean(0)), rms_RE=np.sqrt((RE ** 2).mean(0)))
    res[r] = dict(rank=rk, err_vs_RE=float(np.linalg.norm(E) / nRE), err_vs_X=float(np.linalg.norm(E) / nX),
                  err_r13_vs_RE=float(tail[12] / nRE), err_r13_vs_X=float(tail[12] / nX),
                  err_r5_vs_RE=float(tail[4] / nRE), err_r3_vs_RE=float(tail[2] / nRE),
                  rmse_RE_units=float(np.sqrt((E ** 2).mean())), rms_RE=float(np.sqrt((RE ** 2).mean())),
                  post_infusion_err_vs_RE=float(np.linalg.norm(E[:, t >= 0]) / np.linalg.norm(RE[:, t >= 0])),
                  max_voxel_rel_err=float(np.percentile(np.linalg.norm(E, axis=1) / np.maximum(np.linalg.norm(RE, axis=1), 1e-9), 99)))
    if r == 'rat-01':
        keep = dict(v=v, RE=RE, R=mu + X @ Vr @ Vr.T, E=E, t=t, R5=mu + X @ W[:, :5] @ W[:, :5].T)
    print(f"{r}: rank {rk:2d} | rel L2 vs RE {100*res[r]['err_vs_RE']:.2f}% | vs fluctuation {100*res[r]['err_vs_X']:.2f}% | "
          f"post-infusion {100*res[r]['post_infusion_err_vs_RE']:.2f}% | RMSE {res[r]['rmse_RE_units']:.4f} (RE RMS {res[r]['rms_RE']:.3f}) | "
          f"r=13 {100*res[r]['err_r13_vs_RE']:.2f}% | r=5 {100*res[r]['err_r5_vs_RE']:.2f}% | r=3 {100*res[r]['err_r3_vs_RE']:.2f}%")
json.dump(res, open(f'{OUT}/results_recon_error.json', 'w'), indent=1)

# ---------------- figure ----------------
plt.rcParams.update({'font.size': 9}); C = {r: plt.cm.tab10(i) for i, r in enumerate(RATS)}
fig = plt.figure(figsize=(17, 14)); gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.05], hspace=.45, wspace=.3)
ax = fig.add_subplot(gs[0, :2])
for r in RATS:
    y = 100 * curves[r]['vsRE'][:30]; ax.semilogy(range(1, 31), y, '-', lw=1, color=C[r], label=r)
    ax.semilogy(res[r]['rank'], 100 * res[r]['err_vs_RE'], 'o', ms=7, mfc='none', mec=C[r], mew=1.8)
ax.set_xlabel('number of modes kept (rank r)'); ax.set_ylabel('relative L2 error vs original RE (%)'); ax.grid(alpha=.3, which='both')
ax.set_title('Reconstruction error vs rank (circle = structured modes only)'); ax.legend(ncol=2, fontsize=7)
ax = fig.add_subplot(gs[0, 2:]); x = np.arange(8); w = .27
for j, (key, lab, c) in enumerate([('err_r3_vs_RE', 'r = 3', '#bbb'), ('err_r5_vs_RE', 'r = 5', '#888'), ('err_vs_RE', 'r = structured (11–13)', '#c0392b')]):
    b = ax.bar(x + (j - 1) * w, [100 * res[r][key] for r in RATS], w, color=c, label=lab)
    if key == 'err_vs_RE': ax.bar_label(b, fmt='%.2f', fontsize=7)
ax.set_xticks(x); ax.set_xticklabels([f'{r}\nr={res[r]["rank"]}' for r in RATS], fontsize=8)
ax.set_ylabel('relative L2 error vs original RE (%)'); ax.legend(fontsize=7); ax.set_title('Error per rat')
ax = fig.add_subplot(gs[1, :2])
for r in RATS:
    ax.plot(frame[r]['t'], frame[r]['rms_E'], '-', lw=1, color=C[r], label=r)
ax.set_xlabel('min from infusion start'); ax.set_ylabel('RMS residual over brain (RE units)'); ax.axvline(0, color='k', ls=':', lw=.7)
ax.set_title('Discarded part (modes > cutoff) over time'); ax.legend(ncol=2, fontsize=7)
ax = fig.add_subplot(gs[1, 2:])
for r in RATS:
    m = frame[r]['t'] >= 0; ax.plot(frame[r]['t'][m], 100 * frame[r]['rms_E'][m] / frame[r]['rms_RE'][m], '-', lw=1, color=C[r])
ax.set_xlabel('min from infusion start'); ax.set_ylabel('frame relative error (%)'); ax.axhline(0, color='k', lw=.4)
ax.set_title('Per-frame relative error ||E(t)|| / ||RE(t)|| (after infusion start)')
# rat-01 voxel curves and residual map
k = keep; peak = k['RE'].max(1); order = np.argsort(peak)
picks = [order[-1], order[int(.99 * len(order))], order[int(.75 * len(order))], order[int(.5 * len(order))], order[int(.1 * len(order))]]
names = ['highest peak', '99th pct peak', '75th pct peak', 'median peak', '10th pct peak']
sub = gs[2, :3].subgridspec(1, 5, wspace=.3)
for i, (p, nm) in enumerate(zip(picks, names)):
    ax = fig.add_subplot(sub[0, i]); ax.plot(k['t'], k['RE'][p], 'o', ms=2.5, color='k', label='original')
    ax.plot(k['t'], k['R'][p], '-', color='#c0392b', lw=1.3, label=f'{res["rat-01"]["rank"]} modes')
    ax.plot(k['t'], k['R5'][p], '--', color='#2e86c1', lw=1, label='5 modes')
    e = np.linalg.norm(k['RE'][p] - k['R'][p]) / np.linalg.norm(k['RE'][p])
    ax.set_title(f'rat-01 voxel: {nm}\nerror {100*e:.1f}%', fontsize=8); ax.set_xlabel('min', fontsize=7); ax.tick_params(labelsize=7)
    if i == 0: ax.legend(fontsize=6.5); ax.set_ylabel('relative enhancement')
ax = fig.add_subplot(gs[2, 3]); vol = np.full(mask.shape, np.nan); tmp = np.zeros(mask.sum()); tmp[k['v']] = np.sqrt((k['E'] ** 2).mean(1)); vol[mask] = tmp
z = int(np.round(np.mean(np.where(mask.any((0, 1)))[0]))); im = ax.imshow(np.rot90(vol[:, :, z]), cmap='magma', vmax=np.nanpercentile(vol, 99.5))
ax.axis('off'); plt.colorbar(im, ax=ax, fraction=.04, label='RMS residual (RE units)'); ax.set_title('rat-01: where the discarded part lives\n(axial mid slice)', fontsize=9)
fig.suptitle('Error from dropping the modes judged random (Gd-DTPA, 8 rats; data = relative enhancement, the concentration proxy)', fontsize=12, y=.94)
fig.savefig(f'{OUT}/fig6_reconstruction_error.png', dpi=120, bbox_inches='tight')
