"""Figures for the reports. Planes are chosen from the affine (voxel axis closest to world x/y/z), so any scanner
orientation works (revised from templates/examples/earlier_preprocessing/viewer.py). Coordinates are labelled 0- and 1-based."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PLANES = (("axial", 2), ("coronal", 1), ("sagittal", 0))     # (name, world axis it is perpendicular to)


def axis_roles(affine):
    R = np.abs(affine[:3, :3])
    return [int(np.argmax(R[w])) for w in range(3)]


def _slice(vol, affine, world_axis, centre):
    a = axis_roles(affine)[world_axis]
    rest = [d for d in range(3) if d != a]
    z = np.sqrt((affine[:3, :3] ** 2).sum(0))
    return np.take(vol, centre[a], a).T, z[rest[1]] / z[rest[0]], a


def centre_of(mask=None, shape=None):
    return np.round(np.argwhere(mask).mean(0)).astype(int) if mask is not None and mask.any() else np.array(shape) // 2


def three_planes(rows, affine, centre, out, title="", contour=None, figw=13):
    """rows: list of (label, 3D array, dict(cmap, vmin, vmax)). One row per array, three planes per row.
    contour: optional 3D mask drawn on every panel."""
    fig, axs = plt.subplots(len(rows), 3, figsize=(figw, 3.6 * len(rows)), squeeze=False)
    for i, (lab, vol, kw) in enumerate(rows):
        kw = dict(kw or {}); kw.setdefault("cmap", "gray")
        if "vmax" not in kw and kw["cmap"] == "gray":
            kw["vmin"], kw["vmax"] = 0, np.nanpercentile(vol, 99.5)
        for j, (pname, w) in enumerate(PLANES):
            img, aspect, a = _slice(vol, affine, w, centre)
            ax = axs[i, j]
            im = ax.imshow(img, origin="lower", aspect=aspect, interpolation="nearest", **kw)
            if contour is not None:
                c, _, _ = _slice(contour.astype(float), affine, w, centre)
                ax.contour(c, [0.5], colors="lime", linewidths=0.6)
            ax.set_title(f"{lab} — {pname}, voxel axis {a} = {centre[a]} (0-based) / {centre[a] + 1} (1-based)", fontsize=8)
            ax.axis("off")
        if kw["cmap"] != "gray":
            fig.colorbar(im, ax=axs[i].tolist(), fraction=0.02)
    fig.suptitle(title, fontsize=11)
    fig.savefig(out, dpi=95, bbox_inches="tight"); plt.close(fig)
    return out


def edge_overlay(fixed, moving, affine, centre, out, title):
    """Moving image in grey with the fixed image's edges (yellow)."""
    from scipy import ndimage as ndi
    g = ndi.gaussian_gradient_magnitude(fixed.astype(np.float64), 1.0)
    thr = np.percentile(g, 92)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.6))
    for j, (pname, w) in enumerate(PLANES):
        img, aspect, a = _slice(moving, affine, w, centre)
        e, _, _ = _slice(g, affine, w, centre)
        axs[j].imshow(img, origin="lower", aspect=aspect, cmap="gray", vmax=np.percentile(moving, 99.5))
        axs[j].contour(e, [thr], colors="yellow", linewidths=0.5)
        axs[j].set_title(f"{pname}, voxel axis {a} = {centre[a]}", fontsize=8); axs[j].axis("off")
    fig.suptitle(title, fontsize=11); fig.savefig(out, dpi=95, bbox_inches="tight"); plt.close(fig)
    return out


def lines(x, ys, out, xlabel, ylabel, title, shade=None, hlines=(), marks=None, logy=False, figsize=(10, 3.8)):
    """ys: dict label -> y. shade: (x0, x1, label). marks: dict label -> list of x positions."""
    fig, ax = plt.subplots(figsize=figsize)
    for lab, y in ys.items():
        ax.plot(x if not isinstance(y, tuple) else y[0], y if not isinstance(y, tuple) else y[1], "-o", ms=2.5, lw=1, label=lab)
    if shade:
        ax.axvspan(shade[0], shade[1], color="0.9", label=shade[2])
    for h in hlines:
        ax.axhline(h, color="k", lw=0.6, ls="--")
    for lab, xs in (marks or {}).items():
        for i, xv in enumerate(xs):
            ax.axvline(xv, color="r", lw=0.8, ls=":", label=lab if i == 0 else None)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)
    return out


def modes_panel(t, W, rows, out, n_show, title):
    col = dict(structured="#c0392b", borderline="#e67e22", random="#7f8c8d")
    nc = 4; nr = int(np.ceil(n_show / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(15, 2.6 * nr), squeeze=False)
    for k in range(nr * nc):
        ax = axs.flat[k]
        if k >= n_show:
            ax.axis("off"); continue
        r = rows[k]
        ax.plot(t, W[:, k], "-o", ms=2, lw=1, color=col[r["verdict"]]); ax.axhline(0, color="k", lw=0.4)
        ax.set_title(f"mode {k + 1}: late p={r['p_late']:.3f}, R={r['repro']:.2f}", fontsize=8, color=col[r["verdict"]])
        ax.tick_params(labelsize=7)
    fig.suptitle(title + " (red = structured, orange = borderline, grey = random)", fontsize=11)
    fig.tight_layout(); fig.savefig(out, dpi=100); plt.close(fig)
    return out


def spectrum_panel(energy, rows, cut, err_curve, out, title):
    k = np.arange(1, len(energy) + 1)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4))
    axs[0].semilogy(k, energy, "k-o", ms=3); axs[0].set_title("energy per mode"); axs[0].set_xlabel("mode")
    axs[0].plot(k, np.cumsum(energy), "b-", lw=1, label="cumulative"); axs[0].legend(fontsize=7)
    kk = [r["mode"] for r in rows]
    axs[1].plot(kk, [r["repro"] for r in rows], "k-o", ms=3, label="reproducibility R")
    axs[1].fill_between(kk, 0, [r["repro_null95"] for r in rows], color="0.85", label="95 % of null")
    axs[1].plot(kk, [min(1, -np.log10(r["p_late"]) / 4) for r in rows], "r--", lw=1, label="late-window −log10 p / 4")
    axs[1].set_ylim(0, 1); axs[1].set_xlabel("mode"); axs[1].legend(fontsize=7); axs[1].set_title("randomness tests")
    axs[2].semilogy(k[:len(err_curve["vs_data"])], 100 * np.maximum(np.array(err_curve["vs_data"]), 1e-6), "k-", label="vs data")
    axs[2].semilogy(k[:len(err_curve["vs_fluct"])], 100 * np.maximum(np.array(err_curve["vs_fluct"]), 1e-6), "b-", label="vs mean-removed")
    axs[2].set_xlabel("modes kept"); axs[2].set_ylabel("relative L2 error (%)"); axs[2].legend(fontsize=7); axs[2].set_title("reconstruction error")
    for ax in axs:
        if cut:
            ax.axvline(cut - 0.5, color="k", lw=1.5)
        ax.set_xlim(0.5, min(len(energy), 32))
    fig.suptitle(title + (f" — first random mode {cut}" if cut else ""), fontsize=11)
    fig.tight_layout(); fig.savefig(out, dpi=100); plt.close(fig)
    return out
