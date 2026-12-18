"""Patient-level split (train / val / test), made on the PATIENT table and only then propagated to the slices.

Because every row of the patient table is one person, a stratified split of that table is exactly a grouped split
of the slices (StratifiedGroupKFold with groups = patient_id) with exact stratification. Strata = label x age bin;
strata smaller than split.min_stratum fall back to the label alone.

assert_no_leakage() is called every time the split is used (pipeline/data/prepare.py):
  A1  train, val, test patient sets are pairwise disjoint and together equal the cohort;
  A2  every slice carries the split of its patient (so MR1/MR2 sessions and mpr-k scans of one person can never be
      in two splits).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from pipeline.config import Cfg
from pipeline.constants import SPLITS, TEST, TRAIN, VAL
from pipeline.data.guard import LeakageError

SPLIT_COLUMNS = ["patient_id", "label", "label_idx", "raw_class", "age", "cdr", "age_bin", "n_slices",
                 "n_sessions", "n_scans", "split", "cv_fold"]


class SplitError(ValueError):
    pass


def age_bins(age: pd.Series, edges) -> pd.Series:
    if age.isna().all():
        return pd.Series(["na"] * len(age), index=age.index)
    b = pd.cut(age, bins=list(edges), include_lowest=True)
    return b.astype(str).where(b.notna(), "na")


def stratum_keys(df: pd.DataFrame, min_count: int) -> pd.Series:
    """label|age_bin; bins smaller than min_count are pooled into label|*; a pool still too small joins the largest
    bin of the same label (ties: smallest key), or becomes the label alone. Deterministic."""
    label = df["label_idx"].astype(str)
    keys = label + "|" + df["age_bin"].astype(str)
    counts = keys.map(keys.value_counts())
    keys = keys.where(counts >= min_count, label + "|*")
    for lab in sorted(label.unique()):
        star = keys == f"{lab}|*"
        if 0 < star.sum() < min_count:
            others = keys[(label == lab) & ~star].value_counts()
            if len(others):
                keys[star] = sorted(others.index[others == others.max()])[0]
            else:
                keys[star] = lab
    small = keys.value_counts()
    small = small[small < min_count]
    if len(small):
        raise SplitError(f"strata with fewer than {min_count} patients even by label alone: {small.to_dict()}")
    return keys


def _split_off(idx: np.ndarray, df: pd.DataFrame, frac: float, seed: int, min_count: int):
    """(rest, taken) indices: `frac` of `idx` taken, stratified (label x age bin, label only as fallback)."""
    sub = df.iloc[idx]
    for keys in (stratum_keys(sub, min_count), sub["label_idx"].astype(str)):
        try:
            rest, taken = train_test_split(idx, test_size=frac, stratify=keys.values, random_state=seed)
            return np.sort(rest), np.sort(taken)
        except ValueError:
            continue
    raise SplitError(f"cannot take a stratified {frac:.0%} of {len(idx)} patients")


def make_split(cohort: pd.DataFrame, cfg: Cfg) -> pd.DataFrame:
    s = cfg.split
    df = cohort.sort_values("patient_id").reset_index(drop=True).copy()
    df["age_bin"] = age_bins(df["age"], s.stratify_age_bins)
    idx = np.arange(len(df))
    df["cv_fold"] = -1
    if s.method == "holdout":
        trval, test = _split_off(idx, df, s.test_frac, cfg.seed, s.min_stratum)
    else:
        keys = stratum_keys(df, max(s.min_stratum, s.n_folds))
        folds = list(StratifiedKFold(s.n_folds, shuffle=True, random_state=cfg.seed).split(idx, keys.values))
        for k, (_, te) in enumerate(folds):
            df.loc[te, "cv_fold"] = k
        trval, test = np.sort(folds[s.fold][0]), np.sort(folds[s.fold][1])
    train, val = _split_off(trval, df, s.val_frac, cfg.seed, s.min_stratum)
    df["split"] = ""
    df.loc[train, "split"], df.loc[val, "split"], df.loc[test, "split"] = TRAIN, VAL, TEST
    if (df["split"] == "").any():
        raise SplitError("internal error: a patient received no split")
    return df[SPLIT_COLUMNS]


def write_split(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.sort_values("patient_id").to_csv(path, index=False, lineterminator="\n", float_format="%.4f")


def read_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"patient_id": str, "label": str, "raw_class": str, "split": str, "age_bin": str})
    missing = set(SPLIT_COLUMNS) - set(df.columns)
    if missing:
        raise SplitError(f"{path}: columns missing {sorted(missing)}")
    return df


def attach_split(slices: pd.DataFrame, split_df: pd.DataFrame) -> pd.DataFrame:
    """Slices of the cohort patients with their split (slices of excluded patients are dropped)."""
    out = slices.merge(split_df[["patient_id", "split", "age"]], on="patient_id", how="inner", validate="many_to_one")
    lost = sorted(set(split_df["patient_id"]) - set(out["patient_id"]))
    if lost:
        raise SplitError(f"{len(lost)} patients of the split file have no image, e.g. {lost[:5]}: wrong data_root "
                         "or a different copy of the dataset")
    return out.sort_values(["patient_id", "session", "scan", "slice"]).reset_index(drop=True)


def _require(ok: bool, message: str) -> None:
    """Explicit check (not `assert`, which `python -O` removes)."""
    if not ok:
        raise LeakageError(message)


def assert_no_leakage(slices: pd.DataFrame, split_df: pd.DataFrame) -> dict:
    sets = {s: set(split_df.loc[split_df["split"] == s, "patient_id"]) for s in SPLITS}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            both = sets[a] & sets[b]
            _require(not both, f"A1 violated: {len(both)} patients in both {a} and {b}, e.g. {sorted(both)[:5]}")
    union = set().union(*sets.values())
    _require(union == set(split_df["patient_id"]), "A1 violated: the splits do not cover the cohort exactly")
    _require(split_df["patient_id"].is_unique, "A1 violated: a patient has several rows in the split file")
    per_patient = slices.groupby("patient_id")["split"].nunique()
    straddle = per_patient[per_patient > 1]
    _require(straddle.empty, f"A2 violated: patients with slices in several splits: {straddle.index[:5].tolist()}")
    expected = slices["patient_id"].map(split_df.set_index("patient_id")["split"])
    _require(bool((expected == slices["split"]).all()), "A2 violated: a slice does not carry its patient's split")
    report = {"patients": {s: len(sets[s]) for s in SPLITS},
              "slices": slices["split"].value_counts().reindex(list(SPLITS), fill_value=0).to_dict(),
              "patients_by_label": {s: split_df[split_df["split"] == s]["label"].value_counts().to_dict()
                                    for s in SPLITS},
              "sessions_per_patient_max": int(slices.groupby("patient_id")["session"].nunique().max()),
              "A1_disjoint_and_complete": True, "A2_slices_follow_patient": True}
    for s in SPLITS:
        if split_df[split_df["split"] == s]["label"].nunique() < split_df["label"].nunique():
            report.setdefault("warnings", []).append(f"split {s} misses a class")
    return report
