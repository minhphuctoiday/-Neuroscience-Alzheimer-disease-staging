"""From the raw folders to a leakage-checked, split slice table. Order of operations (see docs/PIPELINE_OASIS.md):

  1. index from FILE NAMES             (pipeline/data/index.py: no pixel read)
  2. patient table + metadata (age/CDR) (pipeline/data/metadata.py)
  3. cohort rule from the config        (age > cohort.age_min)
  4. split of the PATIENT table         (pipeline/data/split.py), written once to paths.split_csv and reused
  5. only afterwards: images are read, per image, inside the datasets; whatever is fitted uses TRAIN (or VAL)

The evaluation manifest (which slices of which scan every model sees at evaluation) is derived deterministically from
the split and `bags.eval_slices`; its md5 is stored with every model so the comparison can prove all models saw the
same slices.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pipeline.config import Cfg
from pipeline.constants import SPLITS
from pipeline.data.index import build_index
from pipeline.data.metadata import age_smd, apply_cohort, build_patient_table, load_metadata
from pipeline.data.split import (SplitError, assert_no_leakage, attach_split, make_split, read_split,
                                 write_split)
from pipeline.utils import file_md5, frame_md5, write_json

MANIFEST_COLUMNS = ["bag_id", "patient_id", "session", "scan", "slice", "path", "label_idx", "split"]


@dataclass
class Prepared:
    slices: pd.DataFrame
    split: pd.DataFrame
    split_md5: str
    manifest: pd.DataFrame
    manifest_md5: str
    leakage_report: dict


def cohort_table(cfg: Cfg):
    slices = build_index(cfg)
    meta = load_metadata(cfg)
    patients, meta_report = build_patient_table(slices, meta, cfg)
    cohort, cohort_report = apply_cohort(patients, cfg)
    return slices, cohort, {"metadata": meta_report, "cohort": cohort_report}


def age_report(split_df: pd.DataFrame, cfg: Cfg) -> dict:
    if split_df["age"].isna().all():
        return {"available": False}
    pos, labels = cfg.data.positive_class, list(cfg.data.classes)
    out = {"available": True}
    for s in ("all",) + SPLITS:
        part = split_df if s == "all" else split_df[split_df["split"] == s]
        stats = {lab: {"n": int(len(g)), "mean": float(g["age"].mean()), "sd": float(g["age"].std(ddof=1))
                       if len(g) > 1 else 0.0} for lab, g in part.groupby("label")}
        if len(labels) == 2:
            others = [lab for lab in labels if lab != pos]
            smd = age_smd(part.loc[part["label"] == pos, "age"], part.loc[part["label"].isin(others), "age"])
            out[s] = {"by_label": stats, "smd_positive_vs_rest": smd}
        else:   # ordered classes: every impaired class (index >= 1) against the first one
            smd = age_smd(part.loc[part["label_idx"] >= 1, "age"], part.loc[part["label_idx"] == 0, "age"])
            out[s] = {"by_label": stats, "smd_impaired_vs_first": smd}
    return out


def prepare_split(cfg: Cfg, regenerate: bool = False) -> dict:
    """`python -m pipeline split`: make (or reuse and verify) the patient-level split file."""
    slices, cohort, report = cohort_table(cfg)
    path = cfg.path("split_csv")
    if path.exists() and not regenerate:
        split_df = read_split(path)
        same = set(split_df["patient_id"]) == set(cohort["patient_id"])
        labels_ok = same and bool(
            (split_df["label"].astype(str).to_numpy()
             == cohort.set_index("patient_id")["label"].astype(str).loc[split_df["patient_id"]].to_numpy()).all())
        if not (same and labels_ok):
            raise SplitError(f"{path} was made for another cohort (patients or labels differ from the current data "
                             "and cohort rule). Re-run with --regenerate to make a new split ON PURPOSE.")
        report["split_file"] = {"path": str(path), "action": "reused"}
    else:
        split_df = make_split(cohort, cfg)
        write_split(split_df, path)
        split_df = read_split(path)
        report["split_file"] = {"path": str(path), "action": "written"}
    report["split_file"]["md5"] = file_md5(path)
    report["leakage_checks"] = assert_no_leakage(attach_split(slices, split_df), split_df)
    report["age"] = age_report(split_df, cfg)
    write_json(cfg.path("output_dir") / "data" / "split_report.json", report)
    return report


def eval_manifest(slices: pd.DataFrame, k: int) -> pd.DataFrame:
    """Evaluation slices of every scan: all of them (k = 0) or k evenly spaced ones. Deterministic."""
    rows = []
    for (pid, session, scan), g in slices.groupby(["patient_id", "session", "scan"], sort=True):
        g = g.sort_values("slice")
        pick = np.arange(len(g)) if (k == 0 or len(g) <= k) else np.unique(np.round(np.linspace(0, len(g) - 1, k)))
        sel = g.iloc[pick.astype(int)].copy()
        sel["bag_id"] = f"{pid}|{session}|{scan}"
        rows.append(sel)
    man = pd.concat(rows, ignore_index=True)
    return man[MANIFEST_COLUMNS]


def load_prepared(cfg: Cfg) -> Prepared:
    path = cfg.path("split_csv")
    if not path.exists():
        raise SplitError(f"no split file at {path}: run `python -m pipeline split --config ...` first")
    split_df = read_split(path)
    slices = attach_split(build_index(cfg), split_df)
    report = assert_no_leakage(slices, split_df)
    manifest = eval_manifest(slices, cfg.bags.eval_slices)
    return Prepared(slices, split_df, file_md5(path), manifest,
                    frame_md5(manifest[["bag_id", "slice", "path", "split"]]), report)
