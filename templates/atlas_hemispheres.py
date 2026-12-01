"""Left/right hemisphere voxel sets for the POD reproducibility test (PREPROCESS §4.3). TEMPLATE: read for ideas.

Why: splitting at the centre of mass along the header's x axis assumes the header orientation is right and the brain is
centred. When an atlas with separate left/right labels has been mapped to the DCE grid, the label sets give the
hemispheres directly and exclude midline structures. Fall back to the geometric split only without such an atlas.
"""
import numpy as np


def label_sets_from_table(table, right_col, left_col):
    """table: a pandas DataFrame (read with pandas: atlas label CSVs often contain quoted commas). Labels present in
    both columns are midline/bilateral structures and belong to neither hemisphere."""
    right = set(int(x) for x in table[right_col]); left = set(int(x) for x in table[left_col])
    return left - right, right - left, left & right


def hemisphere_masks(labels, left_only, right_only):
    """labels: integer label volume (or label values of the POD voxels). Returns boolean left, right."""
    return np.isin(labels, list(left_only)), np.isin(labels, list(right_only))


def balance_report(left, right, zooms=None):
    v = 1.0 if zooms is None else float(np.prod(zooms))
    nl, nr = int(left.sum()), int(right.sum())
    return dict(left_vox=nl, right_vox=nr, ratio_r_over_l=nr / max(nl, 1), left_uL=nl * v, right_uL=nr * v,
                ok=bool(0.85 <= nr / max(nl, 1) <= 1.15))


def geometric_split(coords_vox, lr_axis):
    """Fallback: split at the median coordinate along a left-right voxel axis chosen from the anatomy (e.g. the most
    mirror-symmetric axis of the brain mask), not from the header."""
    c = np.median(coords_vox[:, lr_axis])
    return coords_vox[:, lr_axis] < c, coords_vox[:, lr_axis] > c
