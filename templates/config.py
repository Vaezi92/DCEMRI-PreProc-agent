"""Paths, study file and machine settings. No dataset values live here: they come from study.yaml (PREPROCESS §1.3).

Machine settings come from environment variables; the defaults mirror ENVIRONMENT.md and can be overridden:
  DCEPRE_ANTS_BIN   folder with antsRegistration / N4BiasFieldCorrection
  DCEPRE_TMP        scratch folder for temporary frames (never the home directory)
  STUDY_YAML        path of the study file (default: <project>/study/study.yaml)
"""
import datetime
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
ANTS_BIN = Path(os.environ.get("DCEPRE_ANTS_BIN", "/software/ants/220104/bin"))
TMP = Path(os.environ.get("DCEPRE_TMP", os.environ.get("TMPDIR", "/gpfs/fs2/scratch/mvaezi/tmp")))
STUDY_YAML = Path(os.environ.get("STUDY_YAML", ROOT / "study" / "study.yaml"))


def load_study(path=None):
    """Return the study dict. Missing keys are filled from study/study_template.yaml defaults."""
    p = Path(path or STUDY_YAML)
    tmpl = yaml.safe_load(open(ROOT / "study" / "study_template.yaml"))
    cur = yaml.safe_load(open(p)) if p.exists() else {}

    def merge(a, b):
        out = dict(a)
        for k, v in (b or {}).items():
            out[k] = merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
        return out
    return merge(tmpl, cur)


def save_study(study, path=None):
    p = Path(path or STUDY_YAML)
    p.parent.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(study, open(p, "w"), sort_keys=False)


def data_path(study, key, subject=None):
    """Resolve study['files'][key] (may contain {subject}) relative to the project root."""
    v = study["files"].get(key)
    if not v:
        return None
    v = v.format(subject=subject) if subject else v
    p = Path(v)
    return p if p.is_absolute() else ROOT / p


def subject_dir(subject):
    d = RESULTS / subject
    for sub in ("xfm", "masks", "noise", "pod", "figures", "review"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def log(msg):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "LOG.md", "a") as f:
        f.write(f"- {datetime.date.today().isoformat()} {msg}\n")


def brain_length_mm(study):
    """Brain length scales every morphological size (PREPROCESS §2.6)."""
    b = study["study"].get("brain_length_mm")
    if b:
        return float(b)
    v = study["study"].get("brain_volume_uL")
    return float(v) ** (1 / 3) if v else None
