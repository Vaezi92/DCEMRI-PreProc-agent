"""Side-by-side views of the data and two rank-r reconstructions (PREPROCESS §4.5, Gate 2). TEMPLATE: read for ideas.

Why: error and energy curves are global. Slices of the original, rank A, rank B and both residuals at several times
(including during infusion), plus a few voxel curves (high, median, low enhancement, away from the mask edge), show what
a rank keeps and what it smooths away. On the first mouse this revealed structure that the chosen rank missed only in
the infusion window, which no index had flagged.
Axis names and plane labels are arguments: the voxel axes of a dataset are what the orientation check found, not what
the header claims.
"""
import numpy as np
from scipy import ndimage as ndi


def reconstruct(mu, U, s, V, r):
    """mu: rows; U: rows x k (unit columns); s: singular values; V: frames x k. Returns rows x frames."""
    return mu[:, None] + (U[:, :r] * s[:r]) @ V[:, :r].T


def to_volume(vec, idx, shape, fill=np.nan):
    a = np.full(shape, fill, np.float32); a[tuple(idx.T)] = vec
    return a


def slice2d(vol, axis, i):
    return np.take(vol, i, axis=axis).T


def compare_figure(plt, X, recs, idx, shape, frame, plane_names, title="", centre=None, units=""):
    """X: rows x frames original; recs: {label: rows x frames}; idx: rows x 3 voxel indices; plane_names: 3 strings for
    slices normal to voxel axes 0, 1, 2. Rows: original, each reconstruction, each residual. Shared colour scale for
    images, shared symmetric scale for residuals."""
    m = np.zeros(shape, bool); m[tuple(idx.T)] = True
    centre = centre or [int(round(c)) for c in ndi.center_of_mass(m)]
    rows = [("original", X[:, frame], False)] + [(k, v[:, frame], False) for k, v in recs.items()] + \
           [(f"original − {k}", X[:, frame] - v[:, frame], True) for k, v in recs.items()]
    vlim = np.percentile(X[:, frame], [1, 99])
    dl = max(np.percentile(np.abs(X[:, frame] - v[:, frame]), 99) for v in recs.values())
    fig, ax = plt.subplots(len(rows), 3, figsize=(10, 3 * len(rows)))
    for i, (name, vec, diff) in enumerate(rows):
        cm = plt.get_cmap("RdBu_r" if diff else "inferno").copy(); cm.set_bad("black")
        lo, hi = (-dl, dl) if diff else vlim
        for a in range(3):
            h = ax[i, a].imshow(slice2d(to_volume(vec, idx, shape), a, centre[a]), origin="lower", cmap=cm,
                                vmin=lo, vmax=hi, interpolation="nearest")
            ax[i, a].set_xticks([]); ax[i, a].set_yticks([])
            if i == 0:
                ax[i, a].set_title(f"{plane_names[a]}: axis {a} = {centre[a]} (0-based)", fontsize=9)
        ax[i, 0].set_ylabel(name)
        fig.colorbar(h, ax=ax[i].tolist(), shrink=0.8, label=units)
    fig.suptitle(title, fontsize=10)
    return fig


def pick_voxels(X, idx, shape, min_depth=3, quantiles=(0.99, 0.5, 0.05)):
    """Rows of X at the given quantiles of peak value, at least min_depth voxels inside the mask."""
    m = np.zeros(shape, bool); m[tuple(idx.T)] = True
    depth = ndi.distance_transform_edt(m)[tuple(idx.T)]
    deep = np.where(depth >= min_depth)[0]
    order = deep[np.argsort(X[deep].max(1))]
    return [int(order[int(q * (len(order) - 1))]) for q in quantiles]


def curves_figure(plt, t, X, recs, rows, labels=None, units="", t_label="time (min)"):
    fig, ax = plt.subplots(1, len(rows), figsize=(4.6 * len(rows), 3.6))
    ax = np.atleast_1d(ax)
    for a, j, i in zip(ax, rows, range(len(rows))):
        a.plot(t, X[j], color="0.6", lw=0.8, label="original")
        for k, v in recs.items():
            a.plot(t, v[j], lw=1.4, label=k)
        a.set_title(labels[i] if labels else f"row {j}", fontsize=9); a.set_xlabel(t_label); a.set_ylabel(units)
    ax[0].legend(fontsize=8)
    return fig
