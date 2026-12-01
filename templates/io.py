"""NIfTI helpers and the time axis."""
import nibabel as nib
import numpy as np


def load(path, dtype=np.float32):
    img = nib.load(str(path))
    return np.asarray(img.dataobj, dtype=dtype), img


def save_like(arr, ref_img, path, dtype=np.float32, tunit="sec"):
    img = nib.Nifti1Image(np.asarray(arr).astype(dtype), ref_img.affine)
    img.header.set_xyzt_units("mm", tunit)
    img.to_filename(str(path))
    return path


def zooms(img):
    return np.sqrt((img.affine[:3, :3] ** 2).sum(0))


def frame_times_min(study, n_frames):
    """Frame-midpoint times in minutes from injection start (PREPROCESS §9).
    Uses dce.frame_times_s (list or file) if given, else dce.frame_interval_s. Injection starts at the beginning of
    frame injection.start_frame (default: the number of baseline frames)."""
    d = study["dce"]
    t0_frame = (study.get("injection") or {}).get("start_frame")
    if t0_frame is None:
        t0_frame = d.get("n_baseline_frames") or 0
    ft = d.get("frame_times_s")
    if ft:
        t = np.loadtxt(ft) if isinstance(ft, str) else np.asarray(ft, float)
        t = np.asarray(t, float)[:n_frames]
        return (t - t[int(t0_frame)]) / 60.0
    dt = d.get("frame_interval_s")
    if not dt:
        raise ValueError("frame interval unknown: ask the user (PREPROCESS §1.1) and set dce.frame_interval_s")
    return (np.arange(n_frames) - int(t0_frame) + 0.5) * float(dt) / 60.0


def write_time_csv(path, t_min, n_baseline, dt_min=None):
    with open(path, "w") as f:
        f.write("frame,t_mid_min,is_baseline\n")
        for i, tm in enumerate(t_min):
            f.write(f"{i},{tm:.4f},{int(i < n_baseline)}\n")
