"""Orientation and transform sanity checks (PREPROCESS §1.2, §2.2, §2.5). TEMPLATE: read for ideas, do not import.

Why: NIfTI headers can claim an orientation the anatomy does not have, atlas files can ship with inconsistent affines,
and the order of transforms in a SimpleITK CompositeTransform is easy to get backwards. Each function here is a cheap
check that turns one of these silent failures into a number.
"""
import itertools

import numpy as np


def proper_rotations():
    """All 24 signed permutation matrices with det +1 (identity, every 90/180 deg axis change).
    Use as the candidate set of an initial orientation search when the header cannot be trusted; restricting to
    identity + 180 deg flips misses axis swaps."""
    out = []
    for p in itertools.permutations(range(3)):
        for s in itertools.product([1, -1], repeat=3):
            R = np.zeros((3, 3))
            for i in range(3):
                R[i, p[i]] = s[i]
            if np.linalg.det(R) > 0:
                out.append(R)
    return out


def affine_axis_map(A_ref, A_other):
    """For each voxel axis of `other`, the voxel axis of `ref` it points along (by direction cosines), and |cos|.
    A permutation that is not the identity means the two files disagree on axis order."""
    D_ref = A_ref[:3, :3] / np.linalg.norm(A_ref[:3, :3], axis=0)
    D_oth = A_other[:3, :3] / np.linalg.norm(A_other[:3, :3], axis=0)
    C = np.abs(D_ref.T @ D_oth)                      # ref axis x other axis
    return C.argmax(0), C.max(0)


def check_same_grid(files_affines, ref_name, shapes=None, tol_mm=1e-3):
    """Compare every image's affine (and shape) with a reference image of the same space (e.g. an atlas template and its
    mask/labels). Returns rows with the axis map, max affine difference and a verdict. A mismatch with equal shapes and
    a non-identity axis map usually means a broken header; the usual fix is to write a copy with the reference affine
    after confirming visually that the data overlay."""
    A0 = files_affines[ref_name]
    rows = []
    for name, A in files_affines.items():
        amap, cos = affine_axis_map(A0, A)
        d = float(np.abs(A - A0).max())
        same_shape = None if shapes is None else tuple(shapes[name][:3]) == tuple(shapes[ref_name][:3])
        verdict = "ok" if d < tol_mm else ("axis order differs" if list(amap) != [0, 1, 2] else "affine differs")
        rows.append(dict(name=name, max_abs_diff=d, axis_map=amap.tolist(), min_cos=float(cos.min()),
                         same_shape=same_shape, verdict=verdict))
    return rows


def compose_checked(sitk, first, second, test_points):
    """Return a CompositeTransform equal to applying `first` then `second` to points, verified numerically.
    (SimpleITK's list order convention has changed meaning across code bases; never trust it without this check.)"""
    want = [np.array(second.TransformPoint(first.TransformPoint(p))) for p in test_points]
    for order in ([second, first], [first, second]):
        comp = sitk.CompositeTransform(order)
        got = [np.array(comp.TransformPoint(p)) for p in test_points]
        if max(np.abs(g - w).max() for g, w in zip(got, want)) < 1e-6:
            return comp
    raise RuntimeError("no CompositeTransform order reproduces first-then-second")


def anatomical_axes_from_mask(mask, zooms):
    """Extent (mm) of a brain mask along each voxel axis, longest first. With a known species brain length this gives
    the rostro-caudal axis independent of the header; the left-right axis is the one about which the mask is most
    mirror-symmetric (see mirror_symmetry)."""
    ext = []
    for a in range(3):
        idx = np.where(mask.any(axis=tuple(i for i in range(3) if i != a)))[0]
        ext.append(float((idx.max() - idx.min() + 1) * zooms[a]) if len(idx) else 0.0)
    return sorted(((e, a) for a, e in enumerate(ext)), reverse=True)


def mirror_symmetry(mask):
    """Dice of the mask with its own mirror image about its centre of mass, per voxel axis. The left-right axis
    normally scores highest."""
    out = []
    coords = np.argwhere(mask)
    for a in range(3):
        c = coords[:, a].mean()
        m2 = np.zeros_like(mask, bool)
        mir = coords.copy(); mir[:, a] = np.round(2 * c - coords[:, a]).astype(int)
        ok = (mir[:, a] >= 0) & (mir[:, a] < mask.shape[a])
        m2[tuple(mir[ok].T)] = True
        out.append(float(2 * (mask & m2).sum() / (mask.sum() + m2.sum())))
    return out
