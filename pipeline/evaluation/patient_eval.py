"""Patient-level evaluation shared by the four models (one decision per PERSON, never per slice).

Protocol (identical for every model):
- each model gives one probability p(positive) per patient: MIL models average the probabilities of the patient's
  scan bags (MR1/MR2 sessions, mpr-k scans), the XGBoost model pools the patient's slice features; so every person
  counts once whatever the number of scans;
- the decision threshold is chosen on VALIDATION patients (Youden J, or fixed) and applied once to the test patients;
- metrics: ROC-AUC, PR-AUC, accuracy, balanced accuracy, F1, sensitivity, specificity, MCC;
- 95 % CIs by a bootstrap over patients stratified by class; model comparisons by a PAIRED bootstrap of the AUC
  difference (same resampled patients for both models) with Holm correction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, matthews_corrcoef, roc_auc_score, roc_curve)

from pipeline.constants import TRAIN


def aggregate_bags(bags: pd.DataFrame) -> pd.DataFrame:
    """bag-level rows (patient_id, y_true, p_pos, [label_idx, p_0..p_{K-1}]) -> one row per patient: mean
    probabilities of its bags."""
    spec = {"y_true": ("y_true", "first"), "p_pos": ("p_pos", "mean"), "n_bags": ("p_pos", "size")}
    if "label_idx" in bags:
        spec["label_idx"] = ("label_idx", "first")
    for c in sorted((c for c in bags.columns if c.startswith("p_") and c[2:].isdigit()), key=lambda c: int(c[2:])):
        spec[c] = (c, "mean")
    agg = bags.groupby("patient_id", sort=True).agg(**spec)
    consistent = bags.groupby("patient_id")["y_true"].nunique().max() == 1
    if "label_idx" in bags:
        consistent = consistent and bags.groupby("patient_id")["label_idx"].nunique().max() == 1
    if not consistent:
        raise ValueError("a patient has bags with different labels")
    return agg.reset_index()


def choose_threshold(y_val, p_val, rule: str, fixed: float) -> float:
    if rule == "fixed":
        return float(fixed)
    if rule != "youden":
        raise ValueError(f"evaluation.threshold must be youden or fixed, got {rule!r}")
    y_val, p_val = np.asarray(y_val), np.asarray(p_val)
    if len(np.unique(y_val)) < 2:
        return float(fixed)
    fpr, tpr, thr = roc_curve(y_val, p_val)
    j = tpr - fpr
    best = int(np.argmax(j))
    t = thr[best]
    return float(min(t, 1.0)) if np.isfinite(t) else float(fixed)


def binary_metrics(y_true, p_pos, threshold: float) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p_pos, dtype=float)
    pred = (p >= threshold).astype(int)
    two = len(np.unique(y)) == 2
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)), "n_positive": int(y.sum()), "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y, p)) if two else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if two else float("nan"),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if two else float("nan"),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "mcc": float(matthews_corrcoef(y, pred)) if two else float("nan"),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


CI_KEYS = ("roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "f1", "sensitivity", "specificity", "mcc")


def _strat_indices(y, n_boot, seed):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def bootstrap_ci(y_true, p_pos, threshold: float, n_boot: int, seed: int) -> dict:
    y, p = np.asarray(y_true).astype(int), np.asarray(p_pos, float)
    if n_boot <= 0 or len(np.unique(y)) < 2:
        return {}
    vals = {k: [] for k in CI_KEYS}
    for idx in _strat_indices(y, n_boot, seed):
        m = binary_metrics(y[idx], p[idx], threshold)
        for k in CI_KEYS:
            vals[k].append(m[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in vals.items()}


def paired_auc_difference(y_true, p_a, p_b, n_boot: int, seed: int) -> dict:
    """AUC(a) - AUC(b) on the same patients; two-sided bootstrap p-value of 'no difference'."""
    y = np.asarray(y_true).astype(int)
    a, b = np.asarray(p_a, float), np.asarray(p_b, float)
    delta = roc_auc_score(y, a) - roc_auc_score(y, b)
    d = np.array([roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]) for i in _strat_indices(y, n_boot, seed)])
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return {"delta_auc": float(delta), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_value": float(p)}


def holm(pvalues) -> np.ndarray:
    p = np.asarray(pvalues, float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok], kind="stable")]
    m = len(order)
    out[order] = np.minimum(np.maximum.accumulate((m - np.arange(m)) * p[order]), 1.0)
    return out


def age_only_baseline(split_df: pd.DataFrame, positive_idx: int) -> pd.DataFrame | None:
    """Reference 'model' that only knows the age: logistic regression fitted on TRAIN patients."""
    from sklearn.linear_model import LogisticRegression
    if split_df["age"].isna().any():
        return None
    tr = split_df[split_df["split"] == TRAIN]
    clf = LogisticRegression().fit(tr[["age"]].to_numpy(float), (tr["label_idx"] == positive_idx).astype(int))
    out = split_df[["patient_id", "split", "age"]].copy()
    out["y_true"] = (split_df["label_idx"] == positive_idx).astype(int)
    out["p_pos"] = clf.predict_proba(split_df[["age"]].to_numpy(float))[:, 1]
    return out


def residual_age_check(pred: pd.DataFrame, ages: pd.Series) -> dict:
    """Is the model score still tied to age INSIDE each class? (Spearman per class, Mann-Whitney of ages)."""
    df = pred.merge(ages.rename("age"), left_on="patient_id", right_index=True, how="left").dropna(subset=["age"])
    out = {}
    for cls, g in df.groupby("y_true"):
        if len(g) >= 3 and g["age"].nunique() > 1:
            rho, p = spearmanr(g["p_pos"], g["age"])
            # the asymptotic p-value of Spearman is meaningless for tiny groups (n = 3 and rho = 1 gives p = 0)
            out[f"class_{int(cls)}"] = {"n": int(len(g)), "spearman_score_vs_age": float(rho),
                                        "p_value": float(p) if len(g) >= 10 else None}
    if df["y_true"].nunique() == 2:
        a, b = df.loc[df["y_true"] == 1, "age"], df.loc[df["y_true"] == 0, "age"]
        out["age_difference_between_classes"] = {"mean_pos": float(a.mean()), "mean_neg": float(b.mean()),
                                                 "mannwhitney_p": float(mannwhitneyu(a, b).pvalue)}
    return out
