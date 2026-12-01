"""Stage 0 (PREPROCESS §1): inventory, missing-fact questions, and checks of the user's facts against the data."""
import json

import nibabel as nib
import numpy as np
from skimage.filters import threshold_otsu

from . import config

# (study key path, question to the user, how it is inferred if not given)
FACTS = [
    (("files", "dce"), "Which file is the DCE 4D series?", "search data/ for 4D images"),
    (("files", "structural"), "Which file is the structural image, and which contrast (T2w, T1w, CISS, ...)?", "search data/ for 3D images"),
    (("files", "atlas"), "Do you have an atlas/template image (and its brain mask / labels)? (optional)", "none: subject space only"),
    (("study", "species"), "Species (and approximate brain size)?", "inferred from image size; flagged"),
    (("dce", "frame_interval_s"), "Time between DCE frames (s), or a list of exact frame times?", "total duration / frames or phase-encoding steps x TR; flagged"),
    (("dce", "n_baseline_frames"), "How many frames were acquired before the injection?", "detected from the signal"),
    (("injection", "start_frame"), "Injection: site, start (frame or time), duration/rate, volume, contrast agent?", "start = detected arrival"),
    (("dce", "sequence"), "DCE sequence type, TR, flip angle, field strength; contrast-agent relaxivity?", "proxy tier (relative enhancement)"),
    (("files", "t1_vfa"), "Any T1 calibration (variable flip angle, inversion recovery) or B1 scans? (optional)", "none: tier B or C"),
    (("dce", "readout_axis"), "Readout and phase-encoding directions? (optional)", "inferred from drift and ghost directions"),
]


def get(study, keys):
    v = study
    for k in keys:
        v = (v or {}).get(k)
    return v


def missing_questions(study):
    """Questions for facts that study.yaml does not have yet (one intake message, §1.1)."""
    qs = [f"- {q}  (if unknown: {how})" for keys, q, how in FACTS if get(study, keys) in (None, "", [])]
    if not qs:
        return ""
    return ("Before I start, please give me these facts about the dataset, or a document that has them "
            "(paper, protocol, scanner method files, README). Anything you skip I will infer from the data and flag:\n"
            + "\n".join(qs))


def inventory(paths):
    rows = []
    for p in paths:
        img = nib.load(str(p))
        z = img.header.get_zooms()
        rows.append(dict(file=str(p), shape=list(img.shape), voxel_mm=[float(v) for v in z[:3]],
                         n_frames=int(img.shape[3]) if img.ndim == 4 else 1,
                         header_time_step=float(z[3]) if len(z) > 3 else None,
                         time_unit=img.header.get_xyzt_units()[1], dtype=str(img.get_data_dtype()),
                         axis_roles=axis_roles(img.affine)))
    return rows


def axis_roles(affine):
    """Voxel axis closest to world x, y, z (for orientation reporting)."""
    R = np.abs(affine[:3, :3])
    return [int(np.argmax(R[w])) for w in range(3)]


def whole_head_curve(dce):
    """Mean signal over the head (Otsu on the log temporal mean) per frame."""
    m = dce.mean(-1)
    lg = np.log(m + 1)
    head = lg > threshold_otsu(lg)
    return np.array([dce[..., k][head].mean() for k in range(dce.shape[-1])]), head


def detect_baseline(curve, rise=0.02, min_frames=2):
    """PREPROCESS §1.2: first frame above the early mean by `rise`, stepped back to the start of the rise."""
    ref = curve[:min_frames].mean()
    above = np.where(curve > ref * (1 + rise))[0]
    if len(above) == 0:
        return None
    k = int(above[0])
    while k > min_frames and curve[k - 1] > curve[k - 2]:
        k -= 1
    return max(k, min_frames)


def check_frame_interval(study, dce_img):
    """Compare the user's frame interval with the header and with any stated total duration. Returns messages."""
    msgs = []
    dt_user = study["dce"].get("frame_interval_s")
    z = dce_img.header.get_zooms()
    hdr = float(z[3]) if len(z) > 3 else 0.0
    unit = dce_img.header.get_xyzt_units()[1]
    if not dt_user:
        msgs.append(f"frame interval not given; header time step = {hdr:g} ({unit}) — not trusted; ask the user")
    else:
        hdr_s = hdr / 1000 if unit == "msec" else hdr
        if hdr and abs(hdr_s - dt_user) / dt_user > 0.05:
            msgs.append(f"header time step {hdr:g} {unit} differs from the user's {dt_user:g} s; header value is often the "
                        f"sequence TR — using the user's value")
        dur = study["dce"].get("total_duration_s")
        n = dce_img.shape[3]
        if dur and abs(dur / n - dt_user) / dt_user > 0.05:
            msgs.append(f"total duration {dur:g} s / {n} frames = {dur / n:.2f} s per frame, not {dt_user:g} s: please confirm")
    return msgs


def run(study, subject):
    """Inventory + checks; writes results/<subject>/intake.json; returns (report dict, list of conflicts)."""
    od = config.subject_dir(subject)
    files = [config.data_path(study, k, subject) for k in ("dce", "structural", "atlas", "t1_vfa", "b1")]
    files = [f for f in files if f is not None]
    inv = inventory(files)
    dimg = nib.load(str(config.data_path(study, "dce", subject)))
    dce = np.asarray(dimg.dataobj, np.float32)
    curve, _ = whole_head_curve(dce)
    nb_det = detect_baseline(curve)
    nb_user = study["dce"].get("n_baseline_frames")
    conflicts = check_frame_interval(study, dimg)
    if nb_user is not None and nb_det is not None and nb_det != nb_user:
        conflicts.append(f"baseline frames: user {nb_user}, detected {nb_det} (signal already rising in frame {nb_det}); "
                         f"using the detected count")
    rep = dict(inventory=inv, head_curve=curve.tolist(), baseline_detected=nb_det, baseline_user=nb_user,
               conflicts=conflicts, questions=missing_questions(study))
    json.dump(rep, open(od / "intake.json", "w"), indent=1)
    config.log(f"intake {subject}: {len(inv)} files; baseline detected {nb_det} (user {nb_user}); conflicts: {conflicts or 'none'}")
    return rep, conflicts
