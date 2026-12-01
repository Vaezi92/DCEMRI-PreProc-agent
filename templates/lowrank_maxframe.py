# ORIGINAL SCRIPT FROM AN EARLIER STUDY - read for ideas, do not run. Paths are that study's; its frame interval and
# voxel sizes were removed (set to None): take them from study/study.yaml and the NIfTI header of the current data.
"""Rank-3/4 POD reconstruction: which frame has the largest error, and what does it look like?
Per-frame error = ||RE(:,t) - R(:,t)||_2 over brain voxels (absolute; also relative). Slices: three orthogonal planes
through the voxel with the largest |error| (after 1-voxel Gaussian smoothing) in the worst frame."""
import json, numpy as np, nibabel as nib
from scipy import ndimage as ndi
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
FRAME_INTERVAL_S = None  # was the earlier study's value; use dce.frame_interval_s from study/study.yaml
POD = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/POD_analysis'
OUT = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/tmp/pod_temporal_randomness'
RATS = [f'rat-{i:02d}' for i in range(1, 9)]; DT = FRAME_INTERVAL_S / 60; RANKS = [3, 4]
mask = nib.load(f'{POD}/GdDTPA/cache/grid_brain_mask.nii.gz').get_fdata() > 0
def load(r):
    d = np.load(f'{POD}/hypotheses/idea_spectrum_decay/cache/gd_rat-{r[-2:]}_relenh.npz')
    v = d['valid']; RE = d['RE'][v].astype(np.float64); mu = RE.mean(1, keepdims=True); X = RE - mu
    lam, W = np.linalg.eigh(X.T @ X); W = W[:, np.argsort(lam)[::-1]]
    return v, RE, mu, X, W, int(d['nbase'])
summary = {}; curves = {}; detail = {}
for r in RATS:
    v, RE, mu, X, W, nb = load(r); t = (np.arange(RE.shape[1]) - nb) * DT; summary[r] = {}
    for k in RANKS:
        Rk = mu + X @ W[:, :k] @ W[:, :k].T; E = RE - Rk
        fe = np.linalg.norm(E, axis=0); rel = fe / np.linalg.norm(RE, axis=0); f = int(np.argmax(fe))
        curves[(r, k)] = (t, fe, rel)
        summary[r][k] = dict(frame=f, t_min=float(t[f]), abs_err=float(fe[f]), rel_err=float(rel[f]),
                             total_rel_err=float(np.linalg.norm(E) / np.linalg.norm(RE)))
        if r == 'rat-01': detail[k] = (v, RE[:, f], Rk[:, f], E[:, f], f, t[f], rel[f])
    print(r, ' | '.join(f'r={k}: worst frame {summary[r][k]["frame"]} (t={summary[r][k]["t_min"]:.1f} min), '
                        f'frame error {100*summary[r][k]["rel_err"]:.1f}%, total {100*summary[r][k]["total_rel_err"]:.1f}%' for k in RANKS))
json.dump(summary, open(f'{OUT}/results_lowrank_maxframe.json', 'w'), indent=1)

def tovol(v, x):
    tmp = np.zeros(mask.sum()); tmp[v] = x; vol = np.full(mask.shape, np.nan); vol[mask] = tmp; return vol
plt.rcParams.update({'font.size': 9})
for k in RANKS:
    v, o, rc, e, f, tf, rl = detail[k]
    O, Rv, Ev = tovol(v, o), tovol(v, rc), tovol(v, e)
    sm = ndi.gaussian_filter(np.nan_to_num(np.abs(Ev)), 1) * mask; cx, cy, cz = np.unravel_index(np.argmax(sm), sm.shape)
    vmax = np.nanpercentile(O, 99.5); vmin = min(0, np.nanpercentile(O, .5)); em = np.nanpercentile(np.abs(Ev), 99.5)
    planes = [('axial', lambda V: np.rot90(V[:, :, cz]), (cx, V_ := None)),
              ('coronal', lambda V: np.rot90(V[:, cy, :]), None),
              ('sagittal', lambda V: np.rot90(V[cx, :, :]), None)]
    fig = plt.figure(figsize=(15, 12)); gs = fig.add_gridspec(4, 3, height_ratios=[.8, 1, 1, 1], hspace=.3, wspace=.12)
    ax = fig.add_subplot(gs[0, :]); t, fe, rel = curves[('rat-01', k)]
    ax.plot(t, fe, 'k-o', ms=3, label='‖error(t)‖ over brain'); ax.plot(tf, fe[f], 'o', ms=11, mfc='none', mec='#c0392b', mew=2)
    ax2 = ax.twinx(); m = t >= 5; ax2.plot(t[m], 100 * rel[m], '-', color='#2e86c1', lw=1, alpha=.8); ax2.set_ylabel('relative frame error (%)', color='#2e86c1')
    ax.axvline(0, color='k', ls=':', lw=.7); ax.axvspan(0, 20, color='0.92', zorder=0, label='infusion (0–20 min)')
    ax.set_xlabel('min from infusion start'); ax.set_ylabel('absolute error (RE units, L2 over voxels)'); ax.legend(loc='upper right', fontsize=8)
    ax.set_title(f'Per-frame error, rank-{k} reconstruction: worst frame = {f} (t = {tf:.1f} min), relative error in that frame {100*rl:.1f}%')
    for j, (nm, sl, _) in enumerate(planes):
        for i, (V, cmap, lo, hi, lab) in enumerate([(O, 'viridis', vmin, vmax, 'original'), (Rv, 'viridis', vmin, vmax, f'reconstructed ({k} modes)'),
                                                    (Ev, 'RdBu_r', -em, em, 'error = original − reconstructed')]):
            ax = fig.add_subplot(gs[1 + i, j]); im = ax.imshow(sl(V), cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest'); ax.axis('off')
            ax.set_title(f'{lab} — {nm}', fontsize=9)
            if j == 2: plt.colorbar(im, ax=ax, fraction=.035, label='relative enhancement' if i < 2 else 'error (RE units)')
    fig.suptitle(f'Gd-DTPA rat-01, rank-{k} POD reconstruction at its worst frame. Planes cross the voxel of largest error (grid voxel {cx},{cy},{cz}); '
                 f'colour of original/reconstructed clipped at the 99.5th percentile ({vmax:.2f})', fontsize=10, y=.93)
    fig.savefig(f'{OUT}/fig7_rat-01_rank{k}_worst_frame.png', dpi=115, bbox_inches='tight'); plt.close(fig)
# overview: per-frame error curves, all rats
fig, axs = plt.subplots(1, 2, figsize=(14, 4.2))
for a, k in zip(axs, RANKS):
    for i, r in enumerate(RATS):
        t, fe, _ = curves[(r, k)]; a.plot(t, fe, '-', lw=1, color=plt.cm.tab10(i), label=r); f = summary[r][k]['frame']; a.plot(t[f], fe[f], 'o', color=plt.cm.tab10(i))
    a.axvspan(0, 20, color='0.92', zorder=0); a.set_xlabel('min from infusion start'); a.set_ylabel('‖error(t)‖ (RE units)'); a.set_title(f'rank {k}: per-frame error, dot = worst frame')
axs[0].legend(ncol=2, fontsize=7)
fig.savefig(f'{OUT}/fig8_all_rats_lowrank_frame_error.png', dpi=120, bbox_inches='tight')
