"""Stage 0 + Stage 1 + Report 1 (PREPROCESS §1–3) for one subject.

  (template) python templates/run_stage1.py SUBJECT [--threads 16] [--steps intake,struct,atlas,motion,dce2struct,mask,noise,report]

Exit code 2 = facts missing: the printed intake questions must be sent to the user (§1.1) before continuing.
Heavy steps (struct, atlas, motion, dce2struct) belong on the cluster (see ENVIRONMENT.md).
"""
import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dcepre import config, figures, intake, io, mask, motion, noise, registration  # noqa: E402
from dcepre.report import Report  # noqa: E402

ALL = ["intake", "struct", "atlas", "motion", "dce2struct", "mask", "noise", "report"]


def step_intake(study, subj, od):
    rep, conflicts = intake.run(study, subj)
    if rep["questions"]:
        print(rep["questions"])
    if not (study["dce"].get("frame_interval_s") or study["dce"].get("frame_times_s")):
        print("\nSTOP: the frame interval is needed for every time axis. Ask the user (exit 2).")
        sys.exit(2)
    if study["dce"].get("n_baseline_frames") is None or (rep["baseline_detected"] and rep["baseline_detected"] != study["dce"]["n_baseline_frames"]):
        study["dce"]["n_baseline_frames"] = rep["baseline_detected"]
        config.save_study(study)
        config.log(f"{subj}: n_baseline_frames set to detected value {rep['baseline_detected']}")
    return rep


def step_struct(study, subj, od, tmp, th):
    avg = registration.average_repeats(config.data_path(study, "structural", subj), od / "struct_avg.nii.gz", tmp, th)
    registration.n4(avg, od / "struct_n4.nii.gz", th)
    config.log(f"{subj}: structural averaged and N4-corrected")


def step_atlas(study, subj, od):
    if not study["files"].get("atlas"):
        config.log(f"{subj}: no atlas; subject space only"); return None
    A = registration.to_sitk(config.data_path(study, "atlas"))
    S = registration.to_sitk(od / "struct_n4.nii.gz")
    M = sitk.ReadImage(str(config.data_path(study, "atlas_brain_mask")), sitk.sitkUInt8)
    bl = config.brain_length_mm(study) or 10.0
    sp = np.array(M.GetSpacing())
    fmask = sitk.BinaryDilate(M, [max(1, int(round(0.05 * bl / s))) for s in sp])
    rots = registration.rotation_candidates(study["registration"].get("swap_axes_candidates"))
    tx, info = registration.register_robust(A, S, fixed_mask=fmask, search_mm=study["registration"].get("atlas_search_mm") or bl,
                                            step_mm=max(0.5, bl / 12), rotations=rots,
                                            scale_limits=tuple(study["registration"]["affine_scale_limits"]))
    sitk.WriteTransform(tx, str(od / "xfm" / "atlas_to_struct.tfm"))           # maps atlas points -> structural points
    prior = registration.map_mask(M, S, tx.GetInverse())                       # atlas mask on the structural grid
    sitk.WriteImage(prior, str(od / "masks" / "atlas_prior_struct.nii.gz"))
    regS = registration.resample_to(S, A, tx)
    sitk.WriteImage(regS, str(od / "xfm" / "struct_in_atlas.nii.gz"))
    json.dump(info, open(od / "xfm" / "atlas_registration.json", "w"), indent=1)
    config.log(f"{subj}: structural -> atlas {info}")
    return info


def step_motion(study, subj, od, tmp, th):
    dpath = config.data_path(study, "dce", subj)
    F, img = io.load(dpath)
    head = motion.head_mask(F.mean(-1))
    mpath = None
    mode = study["registration"].get("motion_mask", "head")
    if mode in ("head", "edge"):
        m = ndi.binary_dilation(head, iterations=2) if mode == "head" else motion.edge_band(head)
        mpath = od / "masks" / f"motion_{mode}_mask.nii.gz"; io.save_like(m, img, mpath, np.uint8)
    nb = study["dce"]["n_baseline_frames"]
    res = motion.motion_correct(dpath, od, tmp, config.brain_length_mm(study), n_par=max(1, th // 2), mask=mpath)
    config.log(f"{subj}: motion correction done (mask {mode}); max FD {res['traces'][:, -1].max():.3f} mm")
    # baseline reference for DCE -> structural and for the edge-band check
    Fm, _ = io.load(res["dce_mc"])
    io.save_like(Fm[..., :nb].mean(-1), img, od / "dce_baseline_mean.nii.gz")


def step_dce2struct(study, subj, od):
    S = registration.to_sitk(od / "struct_n4.nii.gz")
    D = registration.to_sitk(od / "dce_baseline_mean.nii.gz")
    tx, info = registration.register_rigid_same_session(S, D)
    sitk.WriteTransform(tx, str(od / "xfm" / "struct_to_dce.tfm"))             # maps structural points -> DCE points
    sitk.WriteImage(registration.resample_to(D, S, tx), str(od / "xfm" / "dce_baseline_in_struct.nii.gz"))
    json.dump(info, open(od / "xfm" / "dce2struct.json", "w"), indent=1)
    config.log(f"{subj}: DCE baseline -> structural rigid {info}")


def step_mask(study, subj, od):
    S_img = nib.load(str(od / "struct_n4.nii.gz")); S = np.asarray(S_img.dataobj, np.float32)
    zs = io.zooms(S_img); bl = config.brain_length_mm(study) or 10.0
    prior = None
    if (od / "masks" / "atlas_prior_struct.nii.gz").exists():
        prior = np.asarray(nib.load(str(od / "masks" / "atlas_prior_struct.nii.gz")).dataobj) > 0
    bm, info = mask.brain_mask_structural(S, zs, bl, prior=prior, prior_margin_mm=study["mask"]["prior_margin_frac"] * bl,
                                          erode_frac=study["mask"]["erode_frac"])
    io.save_like(bm, S_img, od / "masks" / "brain_struct.nii.gz", np.uint8)
    # to the DCE grid: transform maps DCE points -> structural points = inverse of struct_to_dce
    tx = sitk.ReadTransform(str(od / "xfm" / "struct_to_dce.tfm"))
    ref = sitk.ReadImage(str(od / "dce_baseline_mean.nii.gz"))
    bmd = registration.arr(registration.map_mask(sitk.ReadImage(str(od / "masks" / "brain_struct.nii.gz")), ref, tx.GetInverse())) > 0
    Fm, dimg = io.load(od / "dce_mc_4d.nii.gz"); nb = study["dce"]["n_baseline_frames"]
    t = io.frame_times_min(study, Fm.shape[-1])
    S0 = Fm[..., :nb].mean(-1)
    early = (t > 0) & (t <= max(t[t > 0].min() * 4, 10))
    enh = (Fm[..., early].mean(-1) - S0) / np.maximum(S0, 1e-6)
    ic = mask.intracranial_from_dce(bmd, enh, io.zooms(dimg), bl)
    valid = mask.valid_mask(S0, bmd, study["mask"]["s0_min_frac"])
    for name, m in [("brain", bmd), ("intracranial", ic), ("valid", valid), ("brain_eroded1", mask.eroded(bmd))]:
        io.save_like(m, dimg, od / "masks" / f"{name}_dce.nii.gz", np.uint8)
    info.update(mask.checks(bmd, io.zooms(dimg), study["study"].get("brain_volume_range_uL")),
                n_valid=int(valid.sum()), n_brain_dce=int(bmd.sum()))
    json.dump(info, open(od / "masks" / "mask_info.json", "w"), indent=1)
    c = figures.centre_of(bm)
    figures.three_planes([("structural", S, None), ("structural + brain mask", S, None)], S_img.affine, c,
                         od / "review" / "mask_structural.png", f"{subj}: brain mask on the structural image", contour=bm)
    cd = figures.centre_of(bmd)
    figures.three_planes([("DCE baseline", S0, None), ("DCE early enhancement", enh, dict(cmap="magma", vmin=0, vmax=np.percentile(enh[bmd], 99)))],
                         dimg.affine, cd, od / "review" / "mask_dce.png", f"{subj}: brain mask on the DCE grid", contour=bmd)
    with zipfile.ZipFile(od / "review" / "viewer_bundle.zip", "w") as z:
        for f in [od / "struct_n4.nii.gz", od / "masks" / "brain_struct.nii.gz", od / "dce_baseline_mean.nii.gz"] + \
                 [od / "masks" / f"{n}_dce.nii.gz" for n in ("brain", "intracranial", "valid")]:
            z.write(f, f.name)
        z.writestr("README.txt", f"Open the structural with brain_struct, and dce_baseline_mean with the *_dce masks.\n"
                                 f"Slice centre (structural) 0-based {c.tolist()} / 1-based {(c + 1).tolist()}.\n")
    config.log(f"{subj}: masks {info}")


def step_noise(study, subj, od):
    F, img = io.load(od / "dce_mc_4d.nii.gz"); nb = study["dce"]["n_baseline_frames"]; n = F.shape[-1]
    t = io.frame_times_min(study, n); nz = study["noise"]; zs = io.zooms(img)
    head = motion.head_mask(F.mean(-1)); bg = noise.background_mask(head)
    brain = np.asarray(nib.load(str(od / "masks" / "brain_dce.nii.gz")).dataobj) > 0
    bl = config.brain_length_mm(study) or 10.0
    nonbrain = head & ~ndi.binary_dilation(brain, structure=mask.ball(0.1 * bl, zs)) & ~motion.edge_band(head)
    late = [k for k in range(1, n - 1) if t[k] >= (study["pod"].get("late_window_start_min") or t[n // 3])]
    R = dict(thermal=noise.thermal(F, nb, head, bg, brain), frames=noise.frame_noise(F, head, bg),
             outliers=noise.outlier_recurrence(F, nb, late, head, nz["outlier_z"]),
             repeatability_bg=noise.noise_map_repeatability(F, nb, late, bg),
             drift_intensity=noise.intensity_drift(F, t, nonbrain, bg, nb, nz["drift_fit_after_min"]),
             spikes=noise.spikes(F, nz["spike_ratio"], nz["spike_isolation"], nz["spike_core_k"]),
             zipper=noise.zipper(F, bg, nz["zipper_z"]))
    sd_map, R["ghost"] = noise.ghost_map(F, late, bg)
    ref = F[..., :nb].mean(-1)
    R["edge_shift_mm"] = motion.edge_band_shifts(F, ref, zs, motion.edge_band(head)).tolist()
    R["frame_change"] = motion.frame_change_index(F, head).tolist()
    tr = np.loadtxt(od / "motion_traces.csv", delimiter=",", skiprows=1)
    R["fd_flag_frames"] = [int(i) for i in np.where(tr[:, -1] > nz["fd_flag_vox"] * zs.mean())[0]]
    json.dump(R, open(od / "noise" / "detection.json", "w"), indent=1)
    io.save_like(sd_map, img, od / "noise" / "late_noise_sd.nii.gz")
    nf = od / "noise"
    figures.lines(t[1:-1], {"head": R["frames"]["head_sd"], "background": R["frames"]["bg_sd"]}, nf / "frame_noise.png",
                  "min from injection start", "noise SD (2nd difference)", "Frame noise level")
    figures.lines(t, {f"axis {a}": np.array(R["edge_shift_mm"])[:, a] for a in range(3)}, nf / "edge_shift.png",
                  "min from injection start", "shift vs baseline (mm)", "Residual shift after motion correction (edge band)")
    figures.lines(t, {"non-brain tissue": 100 * (np.array(R["drift_intensity"]["nonbrain_rel"]) - 1),
                      "background mean": 100 * (np.array(R["drift_intensity"]["bg_mean_rel"]) - 1)}, nf / "intensity_drift.png",
                  "min from injection start", "% change vs baseline", "Intensity-drift references")
    figures.lines(t[1:-1], {"isolated k-point score": np.maximum(R["spikes"]["score_per_frame"], 1)}, nf / "spikes.png",
                  "min from injection start", "score", "RF-spike search (threshold dashed)", hlines=[nz["spike_ratio"]], logy=True)
    figures.three_planes([("temporal SD of late 2nd differences", sd_map, dict(cmap="magma", vmin=0, vmax=np.percentile(sd_map, 99)))],
                         img.affine, figures.centre_of(head), nf / "ghost_map.png", "Ghosting / repeatable noise pattern", contour=head)
    config.log(f"{subj}: noise detection done: spikes {len(R['spikes']['spikes'])} (detector valid {R['spikes']['detector_valid']}), "
               f"zipper persistent {sum(len(v) for v in R['zipper']['persistent'].values())}, FD-flagged {R['fd_flag_frames']}")


def step_report(study, subj, od):
    rep = json.load(open(od / "intake.json")); N = json.load(open(od / "noise" / "detection.json"))
    mi = json.load(open(od / "masks" / "mask_info.json"))
    F, img = io.load(od / "dce_mc_4d.nii.gz"); n = F.shape[-1]; nb = study["dce"]["n_baseline_frames"]
    t = io.frame_times_min(study, n); brain = np.asarray(nib.load(str(od / "masks" / "brain_dce.nii.gz")).dataobj) > 0
    S0 = F[..., :nb].mean(-1); curve = np.array([((F[..., k] - S0) / np.maximum(S0, 1e-6))[brain].mean() for k in range(n)]) * 100
    inj = study["injection"]
    figures.lines(t, {"brain mean relative enhancement (preview)": curve}, od / "figures" / "contrast_curve.png",
                  "min from injection start", "% enhancement", "Contrast curve (preview; final curve after Stage 2)",
                  shade=(0, inj["duration_min"], "injection") if inj.get("duration_min") else None)
    peak = int(np.argmax(curve))
    figures.three_planes([("DCE baseline", S0, None), (f"DCE peak frame {peak}", F[..., peak], None)], img.affine,
                         figures.centre_of(brain), od / "figures" / "dce_slices.png", f"{subj}: DCE", contour=brain)
    tr = np.loadtxt(od / "motion_traces.csv", delimiter=",", skiprows=1)
    figures.lines(t, {"FD (mm)": tr[:, -1], "displacement from reference (mm)": tr[:, -2]}, od / "figures" / "motion.png",
                  "min from injection start", "mm", "Motion correction")
    if (od / "xfm" / "dce_baseline_in_struct.nii.gz").exists():
        Si = nib.load(str(od / "struct_n4.nii.gz")); S = np.asarray(Si.dataobj, np.float32)
        Dm = np.asarray(nib.load(str(od / "xfm" / "dce_baseline_in_struct.nii.gz")).dataobj, np.float32)
        figures.edge_overlay(S, Dm, Si.affine, figures.centre_of(S > np.percentile(S, 70)), od / "figures" / "dce_on_struct.png",
                             "DCE baseline on the structural (yellow = structural edges)")
    r = Report(f"Report 1 — registration and motion correction: {subj}", "PREPROCESS.md §3")
    r.h("1. Dataset facts")
    r.table(["fact", "value"], [[k, json.dumps(v)] for k, v in [("frame interval (s)", study["dce"]["frame_interval_s"]),
            ("baseline frames (used / user / detected)", [nb, rep["baseline_user"], rep["baseline_detected"]]),
            ("injection", inj), ("species", study["study"]["species"])]])
    if rep["conflicts"]:
        r.p("Conflicts between your facts and the data: " + "; ".join(rep["conflicts"]))
    r.h("2. What was done")
    r.bullets(["structural: rigid average of repeats, N4", "atlas registration: " + ("yes" if study["files"].get("atlas") else "no atlas (subject space)"),
               "DCE: two-pass rigid motion correction (one resampling of the time series)", "DCE baseline → structural: rigid",
               "brain mask from the subject's structural image" + (" with the atlas prior" if mi.get("used_prior") else ""),
               "noise detection on the motion-corrected series (no changes made yet)"])
    r.h("3. Registration")
    r.fig(od / "figures" / "dce_on_struct.png", "DCE baseline resampled to the structural; yellow = structural edges.")
    if (od / "xfm" / "atlas_registration.json").exists():
        r.p("Atlas registration: " + json.dumps(json.load(open(od / "xfm" / "atlas_registration.json"))))
    r.h("4. Motion correction")
    r.fig(od / "figures" / "motion.png", "Framewise displacement and displacement from the reference.")
    r.fig(od / "noise" / "edge_shift.png", "Independent check after correction: shift of the head edge per axis (should be flat).")
    r.h("5. Contrast curve")
    r.fig(od / "figures" / "contrast_curve.png", "Whole-brain mean relative enhancement (preview).")
    r.h("6. Brain")
    r.fig(od / "review" / "mask_structural.png", "Brain mask on the structural image.")
    r.fig(od / "review" / "mask_dce.png", "Brain mask on the DCE grid, with early enhancement.")
    r.fig(od / "figures" / "dce_slices.png", "DCE baseline and peak frame.")
    r.p(f"Mask volume {mi.get('volume_uL', float('nan')):.1f} µL; Dice with atlas prior: {mi.get('dice_with_prior', 'n/a')}. "
        "A NIfTI bundle for your viewer is in review/viewer_bundle.zip.")
    r.h("7. Noise table: found and proposed action")
    th = N["thermal"]; dr = N["drift_intensity"]; sp = N["spikes"]
    shift = np.array(N["edge_shift_mm"]); rng_mm = np.ptp(shift, 0)
    r.table(["noise", "found", "proposed action"], [
        ["thermal / receiver", f"σ ≈ {th['sigma_from_background_mean']:.4g} (background); median SNR {th['snr_median']:.1f}", "POD truncation (no smoothing)"],
        ["Rician bias", f"{100 * th['frac_snr_below_5']:.2f} % of brain voxels with SNR < 5", "correct those voxels" if th["frac_snr_below_5"] > 0.001 else "none needed"],
        ["geometric drift / motion", f"FD-flagged frames {N['fd_flag_frames']}; residual edge shift range {np.round(rng_mm, 3).tolist()} mm",
         "exclude or repair flagged frames (your choice)" if N["fd_flag_frames"] else "none needed"],
        ["intensity drift", f"non-brain {dr['nonbrain_slope_pct_per_h']} %/h, background {dr['bg_slope_pct_per_h']} %/h (after {dr['fit_after_min']} min)", "report only (default)"],
        ["respiration / cardiac (ghosting)", f"stripe score per axis {N['ghost']['stripe_score_per_axis']}; noise-map repeatability (background) r = {N['repeatability_bg']:.2f}", "cannot be removed; flag"],
        ["RF spikes", f"{len(sp['spikes'])} found; detector valid on synthetic spikes: {sp['detector_valid']}", "repair or exclude frames (your choice)" if sp["spikes"] else "none needed"],
        ["zipper", f"persistent planes: {sum(len(v) for v in N['zipper']['persistent'].values())}", "flag" if any(N["zipper"]["persistent"].values()) else "none needed"],
        ["outlier voxels", f"{N['outliers']['n_baseline_outliers']} in baseline; recurrence enrichment {N['outliers']['enrichment']}", "none (not repeated)" if not N["outliers"]["recurring_voxels"] else "inspect listed voxels"],
    ])
    for f, c in [("frame_noise.png", "Frame noise level."), ("intensity_drift.png", "Intensity-drift references."),
                 ("spikes.png", "RF-spike search per frame."), ("ghost_map.png", "Temporal SD of late second differences.")]:
        r.fig(od / "noise" / f, c)
    r.h("8. Next steps (Stage 2)")
    r.bullets(["exclude voxels outside the brain mask and invalid voxels", "exclude the baseline frames from the POD (they still define S0)",
               "apply the approved actions from the table", "convert to concentration (tier " + str(study["quantification"]["tier"]) + ")",
               "POD with the randomness cutoff (late-window whiteness + reproducibility)"])
    r.h("9. Your decision")
    r.p("Please approve, or tell me what to change (frames to exclude or repair, mask edits, any other thoughts). "
        "Your answer is saved to approval_gate1.yaml.")
    out = r.write(od / "REPORT1_registration.html")
    config.log(f"{subj}: Report 1 written ({out})")
    print(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("subject"); ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--steps", default=",".join(ALL)); a = ap.parse_args()
    study = config.load_study(); od = config.subject_dir(a.subject)
    tmp = Path(tempfile.mkdtemp(prefix=f"{a.subject}_", dir=str(config.TMP)))
    try:
        for s in a.steps.split(","):
            print("==", s, flush=True)
            if s == "intake": step_intake(study, a.subject, od); study = config.load_study()
            elif s == "struct": step_struct(study, a.subject, od, tmp, a.threads)
            elif s == "atlas": step_atlas(study, a.subject, od)
            elif s == "motion": step_motion(study, a.subject, od, tmp, a.threads)
            elif s == "dce2struct": step_dce2struct(study, a.subject, od)
            elif s == "mask": step_mask(study, a.subject, od)
            elif s == "noise": step_noise(study, a.subject, od)
            elif s == "report": step_report(study, a.subject, od)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
