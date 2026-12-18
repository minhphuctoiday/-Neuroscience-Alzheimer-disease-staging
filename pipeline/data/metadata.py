"""OASIS-1 demographics (age, CDR) per patient, the label consistency check and the cohort (age) filter.

Everything here works on the PATIENT table (one row per person) and happens BEFORE the split; nothing reads pixels.
The cohort rule (age > cohort.age_min by default) is a fixed inclusion criterion from the configuration: it is not
derived from the data, so it cannot carry information from the test patients into training.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.config import Cfg


class MetadataError(ValueError):
    pass


def load_metadata(cfg: Cfg) -> pd.DataFrame | None:
    """Per-patient (patient_id, age, cdr, meta_sessions), or None when the CSV is absent and not required."""
    path = cfg.get("paths.metadata_csv")
    m = cfg.data.metadata
    if not path or not Path(path).exists():
        if cfg.cohort.require_metadata:
            raise MetadataError(
                f"metadata CSV not found: {path}. The cohort filter (age) needs the OASIS-1 demographics file "
                "(oasis_cross-sectional.csv: ID, Age, CDR, ...). Add it, or set cohort.require_metadata=false "
                "to run WITHOUT age control.")
        return None
    raw = pd.read_csv(path)
    for col in (m.id_column, m.age_column, m.cdr_column):
        if col not in raw.columns:
            raise MetadataError(f"{path}: column {col!r} missing (columns: {list(raw.columns)})")
    regex = re.compile(m.id_regex)
    parsed = raw[m.id_column].astype(str).str.strip().map(lambda s: regex.match(s))
    bad = raw.loc[parsed.isna(), m.id_column].tolist()
    if bad:
        raise MetadataError(f"{len(bad)} IDs do not match data.metadata.id_regex, e.g. {bad[:5]}")
    df = pd.DataFrame({
        "patient_id": [p.group(cfg.data.group_key) for p in parsed],
        "session": [p.groupdict().get("session") or "" for p in parsed],
        "age": pd.to_numeric(raw[m.age_column], errors="coerce"),
        "cdr": pd.to_numeric(raw[m.cdr_column], errors="coerce"),
    }).sort_values(["patient_id", "session"])
    # one row per person: age at the first session (MR2 is within 90 days), CDR = first non-missing value
    first_cdr = df.dropna(subset=["cdr"]).groupby("patient_id")["cdr"].first()
    per = df.groupby("patient_id").agg(age=("age", "first"), meta_sessions=("session", "nunique"))
    per["cdr"] = first_cdr
    return per.reset_index()


def build_patient_table(slices: pd.DataFrame, meta: pd.DataFrame | None, cfg: Cfg):
    """One row per patient of the image set, with age/CDR when available, plus a report of every check."""
    g = slices.groupby("patient_id")
    scans = slices[["patient_id", "session", "scan"]].drop_duplicates().groupby("patient_id").size()
    patients = pd.DataFrame({
        "label": g["label"].first(), "label_idx": g["label_idx"].first(), "raw_class": g["raw_class"].first(),
        "n_slices": g.size(), "n_sessions": g["session"].nunique(), "n_scans": scans,
    }).reset_index()
    report = {"patients_in_images": int(len(patients)), "metadata": meta is not None}
    if meta is None:
        patients["age"] = np.nan
        patients["cdr"] = np.nan
        report["warning"] = "no metadata: no age control, no CDR consistency check"
        return patients, report

    patients = patients.merge(meta, on="patient_id", how="left")
    report["patients_without_metadata"] = sorted(patients.loc[patients["age"].isna() & patients["cdr"].isna(),
                                                              "patient_id"].tolist())
    # Kaggle folder label vs the clinical CDR of the CSV
    m = cfg.data.metadata
    expected = {float(k): v for k, v in m.cdr_to_raw_class.items()}
    has_cdr = patients["cdr"].notna()
    exp_raw = patients.loc[has_cdr, "cdr"].map(lambda c: expected.get(float(c)))
    mismatch = patients.loc[has_cdr][exp_raw.values != patients.loc[has_cdr, "raw_class"].values]
    report["label_mismatches"] = mismatch[["patient_id", "raw_class", "cdr"]].to_dict("records")
    if len(mismatch):
        if m.on_label_mismatch == "error":
            raise MetadataError(f"{len(mismatch)} patients: class folder disagrees with the CSV CDR, e.g. "
                                f"{report['label_mismatches'][:5]} (data.metadata.on_label_mismatch=error)")
        if m.on_label_mismatch == "drop":
            patients = patients[~patients["patient_id"].isin(mismatch["patient_id"])]
    missing_cdr = patients["cdr"].isna()
    report["patients_without_cdr"] = int(missing_cdr.sum())
    report["patients_without_cdr_by_label"] = patients.loc[missing_cdr, "label"].value_counts().to_dict()
    if m.missing_cdr == "drop":
        patients = patients[~missing_cdr]
    return patients.reset_index(drop=True), report


def apply_cohort(patients: pd.DataFrame, cfg: Cfg):
    """Keep the patients that satisfy the age rule of `cohort` (ages from the CSV)."""
    c = cfg.cohort
    report = {"rule": {"age_min": c.age_min, "age_min_inclusive": c.age_min_inclusive, "age_max": c.age_max},
              "before": int(len(patients))}
    if patients["age"].isna().all():
        report["applied"] = False
        report["after"] = int(len(patients))
        return patients.copy(), report
    keep = patients["age"].notna()
    report["excluded_no_age"] = int((~keep).sum())
    if c.age_min is not None:
        keep &= (patients["age"] >= c.age_min) if c.age_min_inclusive else (patients["age"] > c.age_min)
    if c.age_max is not None:
        keep &= patients["age"] <= c.age_max
    out = patients[keep].reset_index(drop=True)
    report.update(applied=True, after=int(len(out)), excluded=int(len(patients) - len(out)),
                  by_label=out["label"].value_counts().to_dict(),
                  age_by_label={lab: {"n": int(len(s)), "mean": float(s.mean()), "sd": float(s.std(ddof=1))
                                      if len(s) > 1 else 0.0, "min": float(s.min()), "max": float(s.max())}
                                for lab, s in out.groupby("label")["age"]})
    if len(out) == 0:
        raise MetadataError(f"the cohort rule {report['rule']} leaves no patient")
    return out, report


def age_smd(a: pd.Series, b: pd.Series) -> float:
    """Standardised mean difference of age between two groups (|SMD| > 0.1 = imbalance worth reporting)."""
    a, b = a.dropna().astype(float), b.dropna().astype(float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0
