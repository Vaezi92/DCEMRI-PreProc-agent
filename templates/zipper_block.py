"""Interpret persistent 'zipper' detections (PREPROCESS §2.7). TEMPLATE: read for ideas.

Why: a zipper artifact is a single (or very few, isolated) plane(s) of high temporal noise. A contiguous block of many
planes flagged over many frames is more often real signal change outside the brain along that axis (neck, body,
caudal CSF) or wrap-around during enhancement. Reporting both the same way invites an unnecessary exclusion.
"""
import numpy as np


def classify_planes(planes, frames, mask=None, axis=None, max_gap=2):
    """planes: flagged plane indices along one axis; frames: frames in which they were flagged.
    Returns a dict with 'kind' = 'isolated' or 'block', the range, and (if mask given) the mask extent on that axis."""
    pl = sorted(set(int(p) for p in planes))
    fr = sorted(set(int(f) for f in frames))
    if not pl:
        return dict(kind="none")
    span = pl[-1] - pl[0] + 1
    block = len(pl) > 2 and span <= len(pl) + max_gap
    out = dict(kind="block" if block else "isolated", planes=[pl[0], pl[-1]], n_planes=len(pl),
               frames=[fr[0], fr[-1]] if fr else None)
    if mask is not None and axis is not None:
        ext = np.where(mask.any(axis=tuple(i for i in range(mask.ndim) if i != axis)))[0]
        out["mask_extent"] = [int(ext.min()), int(ext.max())]
        out["overlaps_mask"] = bool(pl[-1] >= ext.min() and pl[0] <= ext.max())
    out["proposal"] = ("flag only: contiguous block, likely signal change outside the brain or wrap-around"
                       if block else "zipper-like isolated plane(s): flag; offer exclusion of those planes")
    return out
