# ORIGINAL SCRIPT FROM AN EARLIER STUDY - read for ideas, do not run. Paths are that study's; its frame interval and
# voxel sizes were removed (set to None): take them from study/study.yaml and the NIfTI header of the current data.
"""Stricter RF-spike search: a spike is an ISOLATED k-space point. For each frame's 2nd difference N_t, P = |FFT3|^2;
ratio to the across-frame median at each k; isolation = P(k) / mean of its 26 neighbours. No window (a window would smear a spike over its
neighbours). Flag if ratio > 100 AND isolation > 10, outside the low-k core (|k| <= 6 on every axis), which anatomy/enhancement changes dominate.
Also saves a native brain-mask overlay for rat-01 to verify the mask mapping used for the drift check."""
import json, numpy as np, nibabel as nib, SimpleITK as sitk
from scipy import ndimage as ndi
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
FRAME_INTERVAL_S = None  # was the earlier study's value; use dce.frame_interval_s from study/study.yaml
DATA = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/data/Gd-DTPA'
C = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/POD_analysis/GdDTPA/cache'
OUT = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/tmp/pod_temporal_randomness'
RATS = [f'rat-{i:02d}' for i in range(1, 9)]; res = {}
for r in RATS:
    F = np.asarray(nib.load(f'{DATA}/{r}/dce.nii.gz').dataobj, dtype=np.float32); n = F.shape[-1]; nb = int(np.load(f'{C}/{r}_pod.npz')['nbase'])
    if r == 'rat-01':
        ref = sitk.ReadImage(f'{C}/{r}_dce_mean_native.nii.gz'); gm = sitk.ReadImage(f'{C}/grid_brain_mask.nii.gz')
        inv = sitk.ReadTransform(f'{C}/{r}_t2route_template_to_dce.tfm').GetInverse()
        bm = sitk.GetArrayFromImage(sitk.Resample(gm, ref, inv, sitk.sitkNearestNeighbor, 0)).transpose(2, 1, 0) > 0
        base = F[..., :nb].mean(-1); c = [int(np.round(np.mean(a))) for a in np.where(bm)]
        fig, ax = plt.subplots(1, 3, figsize=(13, 4.5))
        for j, (im, m) in enumerate([(base[c[0]], bm[c[0]]), (base[:, c[1]], bm[:, c[1]]), (base[:, :, c[2]], bm[:, :, c[2]])]):
            ax[j].imshow(np.rot90(im), cmap='gray', vmax=np.percentile(base, 99.5)); ax[j].contour(np.rot90(m.astype(float)), [.5], colors='r', linewidths=.8); ax[j].axis('off')
        fig.suptitle(f'rat-01: template brain mask mapped to native DCE (red) — check for the non-brain drift reference ({bm.sum()} voxels)')
        fig.savefig(f'{OUT}/check_native_brainmask_rat-01.png', dpi=100, bbox_inches='tight'); plt.close(fig)
    NN = [F[..., k] - .5 * (F[..., k - 1] + F[..., k + 1]) for k in range(1, n - 1)]
    if r == 'rat-01':      # validation: inject a weak synthetic spike (plane wave) into one late frame's 2nd difference
        sd = 1.4826 * np.median(np.abs(NN[30])); x = np.indices((128, 128, 128))
        for amp, kv in [(0.10, (40, 17, 9)), (0.05, (23, 50, 31))]:
            NN.append(NN[30] + amp * sd * 2 * np.cos(2 * np.pi * (kv[0] * x[0] + kv[1] * x[1] + kv[2] * x[2]) / 128))
        del x
    P = np.stack([np.abs(np.fft.fftn(v)).astype(np.float32) ** 2 for v in NN]); del NN
    med = np.median(P, 0) + 1e-6
    kk = [np.minimum(np.arange(128), 128 - np.arange(128))] * 3
    core = (kk[0][:, None, None] <= 6) & (kk[1][None, :, None] <= 6) & (kk[2][None, None, :] <= 6)
    ker = np.ones((3, 3, 3), np.float32); ker[1, 1, 1] = 0; ker /= 26
    flagged = []; best = []
    for i in range(P.shape[0]):
        q = P[i] / med; q[core] = 0
        iso = P[i] / (ndi.convolve(P[i], ker, mode='wrap') + 1e-6)
        score = np.where(iso > 10, q, 0); j = int(np.argmax(score)); best.append(float(score.flat[j]))
        if score.flat[j] > 100: flagged.append(dict(frame0=i + 1 if i < n - 2 else f'SYNTHETIC-{i - (n - 3)}', t_min=round((i + 1 - nb) * FRAME_INTERVAL_S / 60, 1) if i < n - 2 else None, ratio=float(q.flat[j]), isolation=float(iso.flat[j]),
                                                    k=[int(v) for v in np.unravel_index(j, q.shape)]))
    res[r] = dict(isolated_spikes=flagged, max_isolated_score_per_frame=best)
    print(r, 'isolated spikes:', flagged if flagged else 'none', '| max isolated score', round(max(best), 1), flush=True)
    del F, P
json.dump(res, open(f'{OUT}/results_spike_isolated.json', 'w'), indent=1)
