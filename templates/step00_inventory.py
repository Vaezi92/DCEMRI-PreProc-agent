"""Step 0: inventory every file in data/ and author_code/ (PIPELINE §2).

Writes results/00_inventory.csv with
subject, modality, file, shape, voxel_size_mm, n_frames, frame_dt_min, notes
"""
import csv
import hashlib

import nibabel as nib
import numpy as np

from common import AUTHOR, DATA, DCE_FRAME_DT_MIN, RESULTS


def md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    rows = []
    for p in sorted(DATA.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(DATA.parent)
        parts = p.relative_to(DATA).parts
        cohort = parts[0]
        subject = parts[1] if cohort != "template" else "template"
        modality = p.name.replace(".nii.gz", "")
        row = dict(subject=f"{cohort}/{subject}" if cohort != "template" else "template",
                   modality=modality, file=str(rel), shape="", voxel_size_mm="",
                   n_frames="", frame_dt_min="", notes="")
        if p.name.endswith(".nii.gz"):
            img = nib.load(p)
            z = img.header.get_zooms()
            row["shape"] = "x".join(map(str, img.shape))
            row["voxel_size_mm"] = "x".join(f"{v:.4f}" for v in z[:3])
            row["n_frames"] = img.shape[3] if img.ndim == 4 else 1
            notes = []
            if img.ndim == 4:
                notes.append(f"header pixdim4={z[3]:g} {img.header.get_xyzt_units()[1]} (not trusted)")
            if cohort == "Gd-DTPA" and modality == "dce":
                row["frame_dt_min"] = f"{DCE_FRAME_DT_MIN:.4f}"
                notes.append("dt from paper (4 min 5 s)")
            if cohort == "GadospinP" and modality == "dce":
                row["frame_dt_min"] = "2.5000"
                notes.append("dt from paper (2 min 30 s)")
            if subject == "template" or cohort == "template":
                d = np.asarray(img.dataobj)
                u = np.unique(d)
                if len(u) <= 10:
                    notes.append("labels=" + ",".join(f"{v:g}" for v in u))
            row["notes"] = "; ".join(notes)
        else:
            row["notes"] = "text: " + p.read_text(errors="replace").strip().replace("\n", " ")[:200]
        rows.append(row)

    # duplicate check (rat-08 T2_scan vs T2_scans)
    dup = DATA / "Gd-DTPA" / "rat-08"
    a, b = dup / "T2_scan.nii.gz", dup / "T2_scans.nii.gz"
    if a.exists() and b.exists():
        same = md5(a) == md5(b)
        for r in rows:
            if r["file"].endswith(("rat-08/T2_scan.nii.gz", "rat-08/T2_scans.nii.gz")):
                r["notes"] += f"; byte-identical to its twin: {same}"

    for p in sorted(AUTHOR.rglob("*")):
        if p.is_file():
            rows.append(dict(subject="author_code", modality=p.suffix.lstrip("."),
                             file=str(p.relative_to(AUTHOR.parent)), shape="", voxel_size_mm="",
                             n_frames="", frame_dt_min="", notes="read-only author code"))

    out = RESULTS / "00_inventory.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
