# ORIGINAL SCRIPT FROM AN EARLIER STUDY - read for ideas, do not run. Paths are that study's; its frame interval and
# voxel sizes were removed (set to None): take them from study/study.yaml and the NIfTI header of the current data.
"""Does the 'random from mode k' cutoff depend on brain-edge voxels? Erode the template brain mask by 0-3 voxels
(0.2 mm grid), redo POD (voxel-mean-removed relative enhancement, SVD via the frames x frames Gram matrix),
then the same robust tests as robust_tests.py (late-window Ljung-Box, cross-rat reproducibility, changepoint).
RE source: POD_analysis/hypotheses/idea_spectrum_decay/cache/gd_rat-XX_relenh.npz (full-rank regeneration of the saved POD)."""
import json, numpy as np, nibabel as nib
from scipy import ndimage as ndi
FRAME_INTERVAL_S = None  # was the earlier study's value; use dce.frame_interval_s from study/study.yaml
POD = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/POD_analysis'
OUT = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/tmp/pod_temporal_randomness'
RATS = [f'rat-{i:02d}' for i in range(1, 9)]; DT = FRAME_INTERVAL_S / 60; NM = 30; NN = 2000; LATE_MIN = 40; L = 8; EROS = [0, 1, 2, 3]
mask = nib.load(f'{POD}/GdDTPA/cache/grid_brain_mask.nii.gz').get_fdata() > 0
st = ndi.generate_binary_structure(3, 1)
keep = {e: (ndi.binary_erosion(mask, st, iterations=e) if e else mask)[mask] for e in EROS}   # boolean over brain-mask voxels
RE = {}; NB = {}; VAL = {}
for r in RATS:
    d = np.load(f'{POD}/hypotheses/idea_spectrum_decay/cache/gd_rat-{r[-2:]}_relenh.npz')
    RE[r] = d['RE'].astype(np.float32); NB[r] = int(d['nbase']); VAL[r] = d['valid']
def pod(r, e):
    X = RE[r][keep[e] & VAL[r]]; X = X - X.mean(1, keepdims=True)
    G = (X.T @ X).astype(np.float64); lam, W = np.linalg.eigh(G); o = np.argsort(lam)[::-1]
    lam, W = np.clip(lam[o], 0, None), W[:, o]
    for k in range(W.shape[1]):                      # deterministic sign
        if W[np.argmax(np.abs(W[:, k])), k] < 0: W[:, k] *= -1
    return W.T, lam / lam.sum()                      # Vt rows, energy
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
pre = min(NB.values()); post = min(RE[r].shape[1] - NB[r] for r in RATS)
rng = np.random.default_rng(1); res = {}
# check vs saved POD (erosion 0)
d0 = np.load(f'{POD}/GdDTPA/cache/rat-01_pod.npz'); V0, _ = pod('rat-01', 0)
print('check erosion-0 vs saved Vt (|r| modes 1-5):', [round(abs(np.corrcoef(V0[k], d0['Vt'][k])[0, 1]), 4) for k in range(5)])
for e in EROS:
    V = {}; EN = {}
    for r in RATS: V[r], EN[r] = pod(r, e)
    common = lambda r, X: X[..., NB[r] - pre: NB[r] + post]
    out = {}
    for a in RATS:
        n = V[a].shape[0]; late = slice(NB[a] + int(np.ceil(LATE_MIN / DT)), n); rows = []
        for k in range(NM):
            B = np.vstack([np.ones(n) / np.sqrt(n), V[a][:k]]).T
            Z = rng.standard_normal((NN, n)); Z -= (Z @ B) @ B.T; Z = zn(Z)
            def repro(Xa):
                Xa = zn(common(a, Xa)); return np.mean([np.abs(Xa @ zn(common(b, V[b][max(0, k - 2): k + 3])).T).max(1) for b in RATS if b != a], 0)
            qo, qn = lb(V[a][k, late], L)[0], lb(Z[:, late], L); ro, rn = repro(V[a][k:k + 1])[0], repro(Z)
            rows.append(dict(mode=k + 1, energy=float(EN[a][k]), p_late=float((qn >= qo).mean() + 1 / NN), repro=float(ro),
                             repro_null95=float(np.percentile(rn, 95)), p_repro=float((rn >= ro).mean() + 1 / NN)))
        cut = changepoint([m['repro'] for m in rows])
        out[a] = dict(n_vox=int((keep[e] & VAL[a]).sum()), cut=cut, energy_structured=float(EN[a][:cut - 1].sum()), modes=rows,
                      Vt=V[a][:20].tolist())
    res[e] = out
    print(f'erosion {e} ({0.2*e:.1f} mm), voxels ~{out["rat-01"]["n_vox"]}: cut =', [out[r]['cut'] for r in RATS],
          '| mode-1 energy % =', [round(100 * out[r]['modes'][0]['energy'], 1) for r in RATS])
json.dump(res, open(f'{OUT}/results_erosion.json', 'w'))
