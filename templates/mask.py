"""Brain mask (PREPROCESS §2.6). All sizes in mm, scaled by brain length, converted to voxels per axis.

Subject recipe on the bias-corrected structural: foreground (Otsu on log) -> erode (cut bridges) -> largest component
-> dilate back -> close -> fill holes; optionally restricted to an atlas prior; DCE cue for the intracranial mask.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu


def ball(radius_mm, zooms):
    r = np.maximum(np.round(radius_mm / np.asarray(zooms)).astype(int), 1)
    g = np.ogrid[tuple(slice(-k, k + 1) for k in r)]
    return sum((gi / max(k, 1)) ** 2 for gi, k in zip(g, r)) <= 1.0


def largest_component(m):
    lab, k = ndi.label(m)
    if k == 0:
        return m
    return lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)


def brain_mask_structural(struct, zooms, brain_length_mm, prior=None, prior_margin_mm=None, erode_frac=0.05,
                          threshold_scale=1.0):
    """Returns (mask, info). erode_frac x brain length = erosion radius that cuts bridges to skull/muscle."""
    lg = np.log(np.maximum(struct, 0) + 1)
    region = np.ones(struct.shape, bool)
    if prior is not None:
        margin = prior_margin_mm if prior_margin_mm is not None else 0.04 * brain_length_mm
        region = ndi.binary_dilation(prior, structure=ball(margin, zooms))
    thr = threshold_otsu(lg[region]) * threshold_scale
    fg = (lg > thr) & region
    r = erode_frac * brain_length_mm
    se = ball(r, zooms)
    core = largest_component(ndi.binary_erosion(fg, structure=se))
    m = ndi.binary_dilation(core, structure=se) & fg
    m = ndi.binary_closing(m, structure=ball(r / 2, zooms))
    m = ndi.binary_fill_holes(m)
    info = dict(threshold_log=float(thr), erode_radius_mm=float(r), volume_uL=float(m.sum() * np.prod(zooms)),
                used_prior=prior is not None)
    if prior is not None:
        info["dice_with_prior"] = float(2 * (m & prior).sum() / (m.sum() + prior.sum()))
    return m, info


def intracranial_from_dce(brain, enh_early, zooms, brain_length_mm, rel_thr=0.5, reach_frac=0.03):
    """DCE cue: brain + strongly, early-enhancing voxels (CSF) connected to the brain within reach_frac x brain length.
    enh_early = early relative enhancement map on the same grid."""
    reach = ndi.binary_dilation(brain, structure=ball(reach_frac * brain_length_mm, zooms))
    vals = enh_early[brain]
    csf = (enh_early > np.percentile(vals, 99) * rel_thr) & reach
    ic = brain | csf
    return ndi.binary_fill_holes(largest_component(ic))


def valid_mask(S0, brain, frac=0.05):
    """Drop voxels whose baseline signal is below `frac` of the brain median (relative enhancement explodes there)."""
    return brain & (S0 > frac * np.median(S0[brain]))


def eroded(mask, n_vox=1):
    return ndi.binary_erosion(mask, iterations=n_vox)


def checks(mask, zooms, species_range_uL=None):
    vol = float(mask.sum() * np.prod(zooms))
    c = dict(volume_uL=vol)
    if species_range_uL:
        c["volume_ok"] = bool(species_range_uL[0] <= vol <= species_range_uL[1])
    return c
