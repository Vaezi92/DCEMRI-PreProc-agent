"""Three-slice views for review sheets (PIPELINE §3.6). Species- and study-independent.

Images are shown in a fixed radiological-free convention derived from the affine:
axial / coronal / sagittal planes are chosen from the voxel axes closest to world x (L-R), y and z,
so the same code works for any scanner orientation. Each panel pair = original | original + overlay.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def axis_roles(affine):
    """Return the voxel axis that best matches each world axis (x, y, z)."""
    R = np.abs(affine[:3, :3])
    return [int(np.argmax(R[w])) for w in range(3)]


def plane(vol, axis, idx):
    return np.take(vol, idx, axis)


def three_slices(bg, overlays, affine, centre=None, titles=None, out=None, suptitle="", vmax_pct=99.5,
                 cmap_list=("autumn", "winter", "spring", "cool", "Wistia")):
    """bg: 3D array; overlays: list of (3D array, label) drawn on the right panels.
    centre: voxel (i, j, k) the slices pass through (default: centre of the first overlay, else of bg)."""
    ax_x, ax_y, ax_z = axis_roles(affine)
    if centre is None:
        m = overlays[0][0] > 0 if overlays else bg > np.percentile(bg, 50)
        centre = np.round(np.argwhere(m).mean(0)).astype(int) if m.any() else np.array(bg.shape) // 2
    vmax = np.percentile(bg, vmax_pct)
    zooms = np.sqrt((affine[:3, :3] ** 2).sum(0))
    planes = [("axial (⊥ world z)", ax_z), ("coronal (⊥ world y)", ax_y), ("sagittal (⊥ world x)", ax_x)]
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    for c, (name, a) in enumerate(planes):
        img = plane(bg, a, centre[a])
        rest = [d for d in range(3) if d != a]
        aspect = zooms[rest[0]] / zooms[rest[1]]
        for r in range(2):
            ax = axs[r, c]
            ax.imshow(img.T, cmap="gray", vmin=0, vmax=vmax, origin="lower", aspect=1 / aspect)
            if r == 1:
                for n, (ov, lab) in enumerate(overlays):
                    o = plane(ov, a, centre[a]).astype(float)
                    if o.max() > 1:      # label image: show each label in turn
                        ax.imshow(np.ma.masked_where(o.T == 0, o.T), cmap="tab10", alpha=0.5, vmin=0, vmax=10,
                                  origin="lower", aspect=1 / aspect, interpolation="nearest")
                    else:
                        ax.contour(o.T, levels=[0.5], colors=[plt.get_cmap(cmap_list[n % len(cmap_list)])(0.3)],
                                   linewidths=0.8)
            ax.set_title(f"{name}, voxel axis {a} = {centre[a]} (0-based) / {centre[a] + 1} (1-based)"
                         + (" — overlay" if r == 1 else " — original"), fontsize=8)
            ax.set_xlabel(f"voxel axis {rest[0]}", fontsize=7); ax.set_ylabel(f"voxel axis {rest[1]}", fontsize=7)
            ax.tick_params(labelsize=6)
    if overlays:
        axs[1, 0].legend(handles=[plt.Line2D([], [], color=plt.get_cmap(cmap_list[n % len(cmap_list)])(0.3), label=lab)
                                  for n, (_, lab) in enumerate(overlays)], fontsize=7, loc="upper right")
    fig.suptitle(suptitle)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=90)
    plt.close(fig)
    return centre


def montage(vol, axis, n=12, out=None, title="", overlay=None):
    """n evenly spaced slices along one voxel axis, for orientation checks."""
    idx = np.linspace(0.08, 0.92, n) * vol.shape[axis]
    cols = 6; rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    vmax = np.percentile(vol, 99.5)
    for ax, s in zip(axs.flat, idx.astype(int)):
        ax.imshow(plane(vol, axis, s).T, cmap="gray", vmin=0, vmax=vmax, origin="lower")
        if overlay is not None:
            ax.contour(plane(overlay, axis, s).T.astype(float), levels=[0.5], colors="r", linewidths=0.6)
        ax.set_title(f"axis {axis} = {s}", fontsize=8); ax.axis("off")
    fig.suptitle(title); fig.tight_layout()
    if out:
        fig.savefig(out, dpi=70)
    plt.close(fig)


def load(path):
    img = nib.load(str(path))
    return img.get_fdata(dtype=np.float32), img.affine
