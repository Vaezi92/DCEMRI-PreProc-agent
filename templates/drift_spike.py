# ORIGINAL SCRIPT FROM AN EARLIER STUDY - read for ideas, do not run. Paths are that study's; its frame interval and
# voxel sizes were removed (set to None): take them from study/study.yaml and the NIfTI header of the current data.
"""Drift and RF-spike/zipper checks on native Gd-DTPA DCE (data/ read-only).
DRIFT. (a) geometric: sub-voxel shift of each frame vs baseline mean (phase correlation, upsample 20) on the gradient
magnitude of the head-edge band (±4 voxels around the head outline: scalp/skull/background edge, little enhancement).
Slow monotonic shift along one axis = B0 frequency drift (readout); jumps = motion.
(b) intensity: median signal of non-brain head tissue (head minus brain mask dilated 4 voxels; brain mask = template grid
mask mapped to native space with the inverse of the saved template->DCE transform) and background mean/SD, per frame,
relative to baseline. Linear trend fitted after 60 min (tracer still enters blood earlier).
SPIKES. N_t = F_t - (F_{t-1}+F_{t+1})/2; P_t = |FFT3(N_t * window)|^2. Ratio R_t(k) = P_t(k) / median_s P_s(k). For exponential
power the max over 2M k is ~25; flag frames with max R > 100 (isolated k-space point = herringbone spike).
ZIPPER. Per frame, background |N_t| averaged over each plane along each axis; robust z of each plane vs the other planes;
flag |z| > 8, and planes flagged in >= 3 frames (persistent interference)."""
import json, numpy as np, nibabel as nib, SimpleITK as sitk
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.registration import phase_cross_correlation
FRAME_INTERVAL_S = None  # was the earlier study's value; use dce.frame_interval_s from study/study.yaml
DATA = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/data/Gd-DTPA'
C = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/POD_analysis/GdDTPA/cache'
OUT = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/tmp/pod_temporal_randomness'
RATS = [f'rat-{i:02d}' for i in range(1, 9)]; DT = FRAME_INTERVAL_S / 60; VOX = None  # earlier study's voxel size; use the current header zooms
def rsd(x): return 1.4826 * np.median(np.abs(x - np.median(x)))
res = {}
for r in RATS:
    img = nib.load(f'{DATA}/{r}/dce.nii.gz'); F = np.asarray(img.dataobj, dtype=np.float32); n = F.shape[-1]
    nb = int(np.load(f'{C}/{r}_pod.npz')['nbase']); t = (np.arange(n) - nb) * DT
    base = F[..., :nb].mean(-1); lg = np.log(base + 1); head = lg > threshold_otsu(lg)
    lab, _ = ndi.label(head); head = ndi.binary_fill_holes(ndi.binary_closing(lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1), iterations=2))
    band = ndi.binary_dilation(head, iterations=4) & ~ndi.binary_erosion(head, iterations=4)
    border = np.zeros_like(head); border[2:-2, 2:-2, 2:-2] = True; bg = ~ndi.binary_dilation(head, iterations=3) & border
    # native brain mask
    ref = sitk.ReadImage(f'{C}/{r}_dce_mean_native.nii.gz'); gm = sitk.ReadImage(f'{C}/grid_brain_mask.nii.gz')
    tf = sitk.ReadTransform(f'{C}/{r}_t2route_template_to_dce.tfm'); inv = tf.GetInverse()
    bm = sitk.GetArrayFromImage(sitk.Resample(gm, ref, inv, sitk.sitkNearestNeighbor, 0)).transpose(2, 1, 0) > 0
    if bm.shape != head.shape: bm = bm.transpose(2, 1, 0)
    nonbrain = head & ~ndi.binary_dilation(bm, iterations=4) & ~band
    # (a) geometric shift
    def edge(V): return ndi.gaussian_gradient_magnitude(V, 1.0) * band
    E0 = edge(base); sh = np.array([phase_cross_correlation(E0, edge(F[..., k]), upsample_factor=20, normalization=None)[0] for k in range(n)]) * VOX
    # (b) intensity
    b0 = np.median(base[nonbrain]); nbS = np.array([np.median(F[..., k][nonbrain]) for k in range(n)]) / b0
    brS = np.array([np.median(F[..., k][bm]) for k in range(n)]) / np.median(base[bm])
    bgM = np.array([F[..., k][bg].mean() for k in range(n)]); bgM /= bgM[:nb].mean()
    late = t >= 60
    def slope(y): return float(np.polyfit(t[late], y[late], 1)[0] * 60)          # per hour
    # spikes
    w = np.outer(np.hanning(F.shape[0]), np.hanning(F.shape[1]))[..., None] * np.hanning(F.shape[2])[None, None, :]
    P = np.stack([np.abs(np.fft.fftn((F[..., k] - .5 * (F[..., k - 1] + F[..., k + 1])) * w)).astype(np.float32) ** 2 for k in range(1, n - 1)])
    med = np.median(P, 0) + 1e-6; Rmax = []; Rloc = []
    for i in range(P.shape[0]):
        q = P[i] / med; j = int(np.argmax(q)); Rmax.append(float(q.flat[j])); Rloc.append([int(v) for v in np.unravel_index(j, q.shape)])
    del P
    spikes = [dict(frame0=i + 1, ratio=Rmax[i], k=Rloc[i]) for i in range(len(Rmax)) if Rmax[i] > 100]
    # zipper planes
    zip_flags = {0: {}, 1: {}, 2: {}}; prof = {}
    for k in range(1, n - 1):
        A = np.abs(F[..., k] - .5 * (F[..., k - 1] + F[..., k + 1])) * bg
        for ax in range(3):
            o = tuple(a for a in range(3) if a != ax); num = A.sum(o); den = bg.sum(o); ok = den > 200
            p = np.full(num.shape, np.nan); p[ok] = num[ok] / den[ok]; z = (p - np.nanmedian(p)) / (rsd(p[ok]) + 1e-9)
            for pl in np.where(np.abs(np.nan_to_num(z)) > 8)[0]: zip_flags[ax].setdefault(int(pl), []).append(k)
            if k == n // 2: prof[ax] = z.tolist()
    persistent = {ax: {pl: fr for pl, fr in d.items() if len(fr) >= 3} for ax, d in zip_flags.items()}
    res[r] = dict(nbase=nb, t_min=t.tolist(), shift_mm=sh.tolist(), nonbrain_rel=nbS.tolist(), brain_rel=brS.tolist(), bg_mean_rel=bgM.tolist(),
                  n_nonbrain_vox=int(nonbrain.sum()), shift_slope_mm_per_h_late=[slope(sh[:, a]) for a in range(3)],
                  shift_range_mm=[float(np.ptp(sh[:, a])) for a in range(3)], nonbrain_slope_pct_per_h_late=100 * slope(nbS),
                  bg_slope_pct_per_h_late=100 * slope(bgM), spike_ratio_max=Rmax, spikes=spikes,
                  zipper_planes_any={ax: {str(k2): v for k2, v in d.items()} for ax, d in zip_flags.items()},
                  zipper_planes_persistent={ax: {str(k2): v for k2, v in d.items()} for ax, d in persistent.items()}, zipper_profile_midframe=prof)
    print(f"{r}: shift range mm (ax0,ax1,ax2) {np.round(res[r]['shift_range_mm'],3)} | late slope mm/h {np.round(res[r]['shift_slope_mm_per_h_late'],3)} | "
          f"non-brain signal late slope {res[r]['nonbrain_slope_pct_per_h_late']:+.2f}%/h (end {100*(nbS[-1]-1):+.1f}%) | bg mean slope {res[r]['bg_slope_pct_per_h_late']:+.2f}%/h | "
          f"spike max ratio {max(Rmax):.0f}, flagged {len(spikes)} | zipper persistent {[len(d) for d in persistent.values()]}, any {[len(d) for d in zip_flags.values()]}", flush=True)
    del F
json.dump(res, open(f'{OUT}/results_drift_spike.json', 'w'))
