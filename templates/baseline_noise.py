# ORIGINAL SCRIPT FROM AN EARLIER STUDY - read for ideas, do not run. Paths are that study's; its frame interval and
# voxel sizes were removed (set to None): take them from study/study.yaml and the NIfTI header of the current data.
"""Noise in the pre-injection baseline frames of the native DCE, and whether it recurs in later frames (Gd-DTPA, 8 rats).
Native magnitude images (data/Gd-DTPA/rat-XX/dce.nii.gz, read-only). Head mask: Otsu on log baseline mean, largest
component, filled, dilated 3 voxels; background = outside the dilated head (excluding a 2-voxel FOV border).
Baseline noise: D_j = F_{j+1} - F_j (j < nbase-1). Later noise: N_t = F_t - (F_{t-1}+F_{t+1})/2 (removes slow enhancement).
Local z: x / sqrt(Gaussian_3vox(x^2)) (local RMS), so outliers are relative to local noise level.
Tests: (1) recurrence of outlier voxels (|z|>5): enrichment = P(outlier at t | baseline outlier) / P(outlier at t);
(2) signed spatial correlation corr(D_j, N_t) (fixed-pattern artifact); (3) correlation of local noise-RMS maps (stable
noise-strength pattern); (4) frame-level robust noise in head and background (outlier frames)."""
import json, numpy as np, nibabel as nib
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
FRAME_INTERVAL_S = None  # was the earlier study's value; use dce.frame_interval_s from study/study.yaml
DATA = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/data/Gd-DTPA'
POD = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/POD_analysis/GdDTPA/cache'
OUT = '/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/tmp/pod_temporal_randomness'
RATS = [f'rat-{i:02d}' for i in range(1, 9)]; Z = 5.0; DT = FRAME_INTERVAL_S / 60
def lrms(x): return np.sqrt(ndi.gaussian_filter(x * x, 3) + 1e-12)
def rsd(x): return 1.4826 * np.median(np.abs(x - np.median(x)))
res = {}; keep = {}
for r in RATS:
    F = np.asarray(nib.load(f'{DATA}/{r}/dce.nii.gz').dataobj, dtype=np.float32); n = F.shape[-1]
    nb = int(np.load(f'{POD}/{r}_pod.npz')['nbase'])
    base = F[..., :nb].mean(-1); lg = np.log(base + 1)
    head = lg > threshold_otsu(lg); lab, k = ndi.label(head); head = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    head = ndi.binary_fill_holes(ndi.binary_closing(head, iterations=2)); headD = ndi.binary_dilation(head, iterations=3)
    border = np.zeros_like(head); border[2:-2, 2:-2, 2:-2] = True; bg = ~headD & border
    D = [F[..., j + 1] - F[..., j] for j in range(nb - 1)]
    zD = [d / lrms(d) for d in D]
    tN = list(range(1, n - 1)); N = {t: F[..., t] - 0.5 * (F[..., t - 1] + F[..., t + 1]) for t in tN}
    late = [t for t in tN if (t - nb) * DT >= 50]
    ZN = {t: N[t] / lrms(N[t]) for t in late}          # local z, computed once
    G2 = {t: None for t in late}
    # (4) frame level noise
    fr = dict(t_min=[(t - nb) * DT for t in tN], head_sd=[float(rsd(N[t][head]) / np.sqrt(1.5)) for t in tN],
              bg_sd=[float(rsd(N[t][bg]) / np.sqrt(1.5)) for t in tN], bg_mean=[float(F[..., t][bg].mean()) for t in range(n)])
    base_head_sd = [float(rsd(d[head]) / np.sqrt(2)) for d in D]; base_bg_sd = [float(rsd(d[bg]) / np.sqrt(2)) for d in D]
    hs = np.array(fr['head_sd']); out_fr = [int(tN[i]) for i in np.where(hs > np.median(hs) + 5 * rsd(hs))[0]]
    bs = np.array(fr['bg_sd']); out_fr_bg = [int(tN[i]) for i in np.where(bs > np.median(bs) + 5 * rsd(bs))[0]]
    # (1) outlier recurrence
    rec = {}
    for nm, M in [('head', head), ('background', bg)]:
        Ob = np.zeros(M.sum(), bool)
        for z in zD: Ob |= np.abs(z[M]) > Z
        enr, frac = [], []
        for t in late:
            zt = np.abs(ZN[t][M]) > Z; p = zt.mean(); pc = zt[Ob].mean() if Ob.any() else np.nan
            enr.append(pc / p if p > 0 else np.nan); frac.append(p)
        cnt = np.zeros(M.sum(), int)
        for t in late: cnt += np.abs(ZN[t][M]) > Z
        rec[nm] = dict(n_baseline_outliers=int(Ob.sum()), frac_baseline_outliers=float(Ob.mean()), gauss_expect=float(5.7e-7 * len(zD)),
                       enrichment_median=float(np.nanmedian(enr)), enrichment_per_frame=[float(e) for e in enr], p_outlier_late_median=float(np.median(frac)),
                       mean_recurrence_baseline_outliers=float(cnt[Ob].mean() / len(late)) if Ob.any() else None,
                       mean_recurrence_all=float(cnt.mean() / len(late)), voxels_outlier_in_half_late=int((cnt >= len(late) / 2).sum()))
    # (2) signed correlation, (3) noise-strength map correlation
    sc = {nm: [float(np.corrcoef(D[0][M], N[t][M])[0, 1]) for t in late] for nm, M in [('head', head), ('background', bg)]}
    rmsB = lrms(np.stack(D, 0).mean(0) if nb > 2 else D[0]); rmsL = np.sqrt(ndi.gaussian_filter(np.mean([N[t] ** 2 for t in late], 0), 3))
    mc = {nm: float(np.corrcoef(np.log(rmsB[M]), np.log(rmsL[M]))[0, 1]) for nm, M in [('head', head), ('background', bg)]}
    res[r] = dict(nbase=nb, n_frames=n, n_late=len(late), base_head_sd=base_head_sd, base_bg_sd=base_bg_sd,
                  late_head_sd_median=float(np.median([fr['head_sd'][tN.index(t)] for t in late])),
                  late_bg_sd_median=float(np.median([fr['bg_sd'][tN.index(t)] for t in late])),
                  head_signal_median=float(np.median(base[head])), outlier_frames_head=out_fr, outlier_frames_bg=out_fr_bg,
                  recurrence=rec, signed_corr_median={k: float(np.median(v)) for k, v in sc.items()},
                  signed_corr_maxabs={k: float(np.max(np.abs(v))) for k, v in sc.items()}, noise_map_corr=mc, frames=fr)
    print(f"{r} nb={nb} | baseline sd head {np.round(base_head_sd,0)} bg {np.round(base_bg_sd,0)} | late sd head {res[r]['late_head_sd_median']:.0f} bg {res[r]['late_bg_sd_median']:.0f} "
          f"| head signal {res[r]['head_signal_median']:.0f} | outlier frames head {out_fr} bg {out_fr_bg}")
    for nm in ['head', 'background']:
        q = rec[nm]; print(f"    {nm:10s}: baseline outliers {q['n_baseline_outliers']} ({100*q['frac_baseline_outliers']:.3f}%), enrichment {q['enrichment_median']:.1f}x, "
                           f"recurrence baseline-outliers {q['mean_recurrence_baseline_outliers']}, all {q['mean_recurrence_all']:.4f}, "
                           f"signed corr median {res[r]['signed_corr_median'][nm]:+.3f} (max|r| {res[r]['signed_corr_maxabs'][nm]:.3f}), noise-map corr {mc[nm]:.2f}")
    if r == 'rat-01':
        keep = dict(F=F[..., [0, 1, 2, late[0], late[len(late) // 2], late[-1]]], idx=[0, 1, 2, late[0], late[len(late) // 2], late[-1]],
                    D=np.stack(D), zD=np.stack(zD), N=np.stack([N[t] for t in late]), zN=np.stack([ZN[t] for t in late[:3]]),
                    late=late, head=head, bg=bg, rmsB=rmsB, rmsL=rmsL, base=base)
        np.savez_compressed(f'{OUT}/cache_rat01_noise.npz', **{k: v for k, v in keep.items() if k not in ('N',)},
                            Nstd=np.std(np.stack([N[t] for t in late]), 0))
    del F, N, ZN
json.dump(res, open(f'{OUT}/results_baseline_noise.json', 'w'), indent=1)
