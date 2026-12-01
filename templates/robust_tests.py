# ORIGINAL SCRIPT FROM AN EARLIER STUDY - read for ideas, do not run. Paths are that study's; its frame interval and
# voxel sizes were removed (set to None): take them from study/study.yaml and the NIfTI header of the current data.
"""Stationarity-free randomness tests for POD temporal coefficients (Gd-DTPA, 8 rats).
(A) late-window whiteness: Ljung-Box (lags 1-8) on frames >= 40 min after infusion start only.
(B) cross-rat reproducibility: frames aligned at infusion start (all rats share dt). For rat a, mode k:
    R = mean over other rats b of max_{m in k-2..k+2} |corr(v_k^a, v_m^b)| on the common frames.
Null for both: random unit vectors in the orthogonal complement of {1, v_1..v_{k-1}} of rat a (same statistic)."""
import json, numpy as np
FRAME_INTERVAL_S = None  # was the earlier study's value; use dce.frame_interval_s from study/study.yaml
C = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/POD_analysis/GdDTPA/cache'
OUT = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/tmp/pod_temporal_randomness'
RATS = [f'rat-{i:02d}' for i in range(1, 9)]; DT = FRAME_INTERVAL_S / 60; NM = 30; NN = 2000; LATE_MIN = 40; L = 8
rng = np.random.default_rng(1)
D = {r: np.load(f'{C}/{r}_pod.npz') for r in RATS}
V = {r: D[r]['Vt'].astype(float) for r in RATS}; nb = {r: int(D[r]['nbase']) for r in RATS}
pre = min(nb.values()); post = min(V[r].shape[1] - nb[r] for r in RATS)
def common(r, X): return X[..., nb[r] - pre: nb[r] + post]          # aligned frames
def lb(X, L):
    X = np.atleast_2d(X); X = X - X.mean(1, keepdims=True); n = X.shape[1]; d = (X * X).sum(1)
    r = np.stack([(X[:, :-h] * X[:, h:]).sum(1) / d for h in range(1, L + 1)], 1)
    return n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, L + 1)), 1)
def zn(X): X = X - X.mean(-1, keepdims=True); return X / np.linalg.norm(X, axis=-1, keepdims=True)
def repro(Xa, a, k):          # Xa: (m, T_common) candidates for rat a's mode k
    Xa = zn(Xa); vals = []
    for b in RATS:
        if b == a: continue
        Cb = zn(common(b, V[b][max(0, k - 2): k + 3]))
        vals.append(np.abs(Xa @ Cb.T).max(1))
    return np.mean(vals, 0)
res = {}
for a in RATS:
    Va = V[a]; n = Va.shape[0]; late = slice(nb[a] + int(np.ceil(LATE_MIN / DT)), n); rows = []
    for k in range(NM):
        B = np.vstack([np.ones(n) / np.sqrt(n), Va[:k]]).T
        Z = rng.standard_normal((NN, n)); Z -= (Z @ B) @ B.T; Z = zn(Z)
        qo, qn = lb(Va[k, late], L)[0], lb(Z[:, late], L)
        ro, rn = repro(common(a, Va[k:k + 1]), a, k)[0], repro(common(a, Z), a, k)
        rows.append(dict(mode=k + 1, p_late=float((qn >= qo).mean() + 1 / NN), Q_late=float(qo),
                         repro=float(ro), repro_null95=float(np.percentile(rn, 95)), p_repro=float((rn >= ro).mean() + 1 / NN)))
    res[a] = rows
    print(a, 'p_late :', ' '.join(f'{x["p_late"]:.2f}' for x in rows[:20]))
    print(a, 'p_repro:', ' '.join(f'{x["p_repro"]:.2f}' for x in rows[:20]))
    print(a, 'R      :', ' '.join(f'{x["repro"]:.2f}' for x in rows[:20]), ' null95~', f'{rows[10]["repro_null95"]:.2f}')
json.dump(res, open(f'{OUT}/results_robust.json', 'w'), indent=1)
