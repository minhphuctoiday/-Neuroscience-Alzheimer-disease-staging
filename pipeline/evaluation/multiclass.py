"""Patient-level evaluation with K >= 3 ORDERED classes (e.g. CDR 0 / 0.5 / >= 1).

Every model gives one probability vector p = (p_0 .. p_{K-1}) per PATIENT (MIL: mean over the patient's scan bags;
XGBoost: one prediction from the pooled features). Fixed before any result was seen:

  decision      argmax_k p_k. No threshold is tuned: a validation fold holds ~5 patients of the smallest class, so
                tuned cut-offs would fit noise. Class-weighted training already balances the classes;
  primary       balanced accuracy (mean recall over the K classes; chance = 1/K) and quadratic weighted kappa
                (agreement on the ordered scale; chance = 0, errors of two steps cost 4 times one step);
  secondary     macro-F1, accuracy, mean absolute error in steps, recall per class, confusion matrix;
                cumulative AUCs: P(y >= k) against y >= k, k = 1..K-1 ("any dementia" for k = 1);
                adjacent AUCs: class k against class k+1 only, scored by P(y >= k+1);
                macro one-vs-rest AUC;
  age           an age-only reference (multinomial logistic regression on the TRAIN patients' age, balanced class
                weights) scored with the same functions; the age-adjusted "any dementia" AUC (pairs compared inside
                one age bin); the Spearman correlation of the severity score E[y] = sum_k k p_k with age inside
                each class;
  uncertainty   95 % CIs by a bootstrap over patients stratified by class; paired bootstrap differences (same
                resampled patients) between every two runs and against the age-only reference, Holm-corrected per
                metric.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             roc_auc_score)

from pipeline.constants import TRAIN

AGE_ONLY = "age_only (reference)"
PRIMARY = ("balanced_accuracy", "qwk", "auc_any")          # metrics compared between runs (paired bootstrap)
CI_KEYS = ("balanced_accuracy", "qwk", "macro_f1", "accuracy", "mae", "auc_any", "auc_top", "macro_auc_ovr",
           "sensitivity_any", "specificity_any", "auc_any_age_adjusted")


def prob_columns(k: int) -> list[str]:
    return [f"p_{i}" for i in range(k)]


def probs_of(df: pd.DataFrame, k: int) -> np.ndarray:
    return df[prob_columns(k)].to_numpy(float)


def cumulative(P: np.ndarray) -> np.ndarray:
    """(n, K-1): P(y >= k) for k = 1..K-1."""
    return np.flip(np.cumsum(np.flip(P, 1), 1), 1)[:, 1:]


def severity(P: np.ndarray) -> np.ndarray:
    return P @ np.arange(P.shape[1])


def _auc(y_bin, score) -> float:
    y_bin = np.asarray(y_bin).astype(int)
    return float(roc_auc_score(y_bin, score)) if 0 < y_bin.sum() < len(y_bin) else float("nan")


def cumulative_auc(y, P) -> float:
    """Mean over k of AUC(y >= k, P(y >= k)); with 2 classes this is the ordinary AUC. NaN if none is defined."""
    y, C = np.asarray(y).astype(int), cumulative(np.asarray(P, float))
    vals = [_auc(y >= k, C[:, k - 1]) for k in range(1, C.shape[1] + 1)]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def within_bin_auc(y_bin, score, bins) -> float:
    """AUC over the (positive, negative) pairs that share an age bin (NaN without such pairs)."""
    y, p, bins = np.asarray(y_bin).astype(int), np.asarray(score, float), np.asarray(bins)
    num = den = 0.0
    for b in np.unique(bins):
        m = bins == b
        n_pos, n_neg = int(y[m].sum()), int((1 - y[m]).sum())
        if n_pos and n_neg:
            num += roc_auc_score(y[m], p[m]) * n_pos * n_neg
            den += n_pos * n_neg
    return num / den if den else float("nan")


def metrics(y, P, bins=None) -> dict:
    """Every metric of the module docstring for true classes y (n,) and probabilities P (n, K)."""
    y, P = np.asarray(y).astype(int), np.asarray(P, float)
    k = P.shape[1]
    labels = list(range(k))
    pred = P.argmax(1)
    C = cumulative(P)
    present = np.unique(y)
    out = {"n": int(len(y)), "n_per_class": np.bincount(y, minlength=k).tolist(),
           "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
           "accuracy": float(accuracy_score(y, pred)),
           "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
           "qwk": float(cohen_kappa_score(y, pred, labels=labels, weights="quadratic"))
           if len(present) > 1 else float("nan"),
           "mae": float(np.abs(pred - y).mean()),
           "recall_per_class": [float((pred[y == c] == c).mean()) if (y == c).any() else float("nan")
                                for c in labels],
           "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
           "auc_any": _auc(y >= 1, C[:, 0]), "auc_top": _auc(y >= k - 1, C[:, -1]),
           "auc_cumulative": [_auc(y >= c, C[:, c - 1]) for c in range(1, k)],
           "auc_adjacent": [_auc(y[(y == c) | (y == c + 1)] == c + 1, C[(y == c) | (y == c + 1), c])
                            for c in range(k - 1)],
           "macro_auc_ovr": float(np.mean([_auc(y == c, P[:, c]) for c in labels]))   # = sklearn's macro OvR
           if len(present) == k else float("nan"),
           "sensitivity_any": float((pred[y >= 1] >= 1).mean()) if (y >= 1).any() else float("nan"),
           "specificity_any": float((pred[y == 0] == 0).mean()) if (y == 0).any() else float("nan")}
    out["auc_any_age_adjusted"] = within_bin_auc(y >= 1, C[:, 0], bins) if bins is not None else float("nan")
    return out


def _strat_indices(y, n_boot: int, seed: int):
    """Bootstrap resamples of the patients, stratified by class (every class keeps its size)."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == c) for c in np.unique(y)]
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(g, len(g)) for g in groups])


def bootstrap(y, probs: dict, bins, n_boot: int, seed: int) -> dict:
    """{run: {metric: array (n_boot,)}} on the SAME resampled patients for every run (paired)."""
    y = np.asarray(y).astype(int)
    out = {r: {m: [] for m in CI_KEYS} for r in probs}
    if n_boot <= 0 or len(np.unique(y)) < 2:
        return {r: {m: np.array([]) for m in CI_KEYS} for r in probs}
    for idx in _strat_indices(y, n_boot, seed):
        for r, P in probs.items():
            m = metrics(y[idx], P[idx], None if bins is None else bins[idx])
            for key in CI_KEYS:
                out[r][key].append(m[key])
    return {r: {m: np.asarray(v, float) for m, v in d.items()} for r, d in out.items()}


def ci95(values: np.ndarray):
    v = values[np.isfinite(values)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None


def holm(pvalues) -> np.ndarray:
    p = np.asarray(pvalues, float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok], kind="stable")]
    m = len(order)
    out[order] = np.minimum(np.maximum.accumulate((m - np.arange(m)) * p[order]), 1.0)
    return out


def paired_differences(point: dict, boot: dict, runs: list, reference: str | None) -> list:
    """Run pairs (every two runs; reference included) x PRIMARY metrics: delta, CI, two-sided p, Holm per metric."""
    rows = []
    for a, b in itertools.combinations(runs, 2):
        if reference is not None and a == reference:
            a, b = b, a                                  # always "model minus reference"
        for m in PRIMARY:
            d = boot[a][m] - boot[b][m]
            d = d[np.isfinite(d)]
            if not len(d):
                continue
            p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
            rows.append({"a": a, "b": b, "metric": m, "delta": float(point[a][m] - point[b][m]),
                         "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "p_value": p})
    for m in PRIMARY:
        sel = [r for r in rows if r["metric"] == m]
        for r, ph in zip(sel, holm([r["p_value"] for r in sel])):
            r["p_holm"] = float(ph)
    return rows


def age_only_probs(split_df: pd.DataFrame, k: int) -> pd.DataFrame | None:
    """Reference 'model' that only knows the age: multinomial logistic regression fitted on TRAIN patients."""
    from sklearn.linear_model import LogisticRegression
    if split_df["age"].isna().any():
        return None
    tr = split_df[split_df["split"] == TRAIN]
    clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(tr[["age"]].to_numpy(float),
                                                                         tr["label_idx"].to_numpy(int))
    P = np.zeros((len(split_df), k))
    P[:, clf.classes_] = clf.predict_proba(split_df[["age"]].to_numpy(float))
    out = split_df[["patient_id", "split", "age"]].copy()
    out["y_true"] = split_df["label_idx"].to_numpy(int)
    for i in range(k):
        out[f"p_{i}"] = P[:, i]
    return out


def residual_age(y, P, age) -> dict:
    """Spearman of the severity score E[y] with age inside each class (p-value only with >= 10 patients)."""
    y, s, age = np.asarray(y).astype(int), severity(np.asarray(P, float)), np.asarray(age, float)
    out = {}
    for c in np.unique(y):
        m = (y == c) & np.isfinite(age)
        if m.sum() >= 3 and len(np.unique(age[m])) > 1:
            rho, p = spearmanr(s[m], age[m])
            out[f"class_{int(c)}"] = {"n": int(m.sum()), "spearman_severity_vs_age": float(rho),
                                      "p_value": float(p) if m.sum() >= 10 else None}
    return out


def summarize(y, probs: dict, age, bins, n_boot: int, seed: int, reference: str | None) -> dict:
    """Point metrics, CIs, paired differences and age checks for several runs scored on the same patients."""
    y = np.asarray(y).astype(int)
    runs = list(probs)
    point = {r: metrics(y, probs[r], bins) for r in runs}
    boot = bootstrap(y, probs, bins, n_boot, seed)
    res = {}
    for r in runs:
        res[r] = {"run": r, "metrics": point[r], "ci95": {m: ci95(boot[r][m]) for m in CI_KEYS}}
        if r != reference and age is not None:
            res[r]["residual_age"] = residual_age(y, probs[r], age)
    return {"n_patients": int(len(y)), "n_per_class": np.bincount(y, minlength=next(iter(probs.values())).shape[1])
            .tolist(), "runs": res, "paired": paired_differences(point, boot, runs, reference) if n_boot > 0 else []}


# ---------------------------------------------------------------------------------------------------- report
def _f(v, fmt=".3f"):
    return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, fmt)


def _ci(c):
    return "" if not c else f"[{c[0]:.3f}, {c[1]:.3f}]"


def table(summary: dict, classes: list) -> pd.DataFrame:
    rows = []
    for r, d in summary["runs"].items():
        m, ci = d["metrics"], d["ci95"]
        row = {"run": r}
        for key in ("balanced_accuracy", "qwk", "macro_f1", "auc_any", "auc_top", "macro_auc_ovr", "mae",
                    "auc_any_age_adjusted"):
            row[key] = round(m[key], 4) if np.isfinite(m[key]) else None
            row[f"{key}_ci95"] = _ci(ci.get(key))
        for c, v in zip(classes, m["recall_per_class"]):
            row[f"recall_{c}"] = round(v, 4) if np.isfinite(v) else None
        row["n"] = m["n"]
        rows.append(row)
    return pd.DataFrame(rows)


def markdown(summary: dict, classes: list, title: str, intro: str = "") -> str:
    k = len(classes)
    L = [f"# {title}", "", f"{summary['n_patients']} patients: " +
         ", ".join(f"{c} {n}" for c, n in zip(classes, summary["n_per_class"])) + ".", ""]
    if intro:
        L += [intro, ""]
    L += [f"Decision = most probable class (no tuned threshold). Chance: balanced accuracy {1 / k:.3f}, kappa 0, "
          "AUC 0.5.", "",
          "| run | balanced acc. [95% CI] | QWK [95% CI] | macro-F1 | AUC any dementia [95% CI] | "
          f"AUC {classes[-1]} vs rest | AUC any, age-adjusted [95% CI] | " +
          " | ".join(f"recall {c}" for c in classes) + " |",
          "|---|---|---|---|---|---|---|" + "---|" * k]
    for r, d in summary["runs"].items():
        m, ci = d["metrics"], d["ci95"]
        L.append(f"| {r} | {_f(m['balanced_accuracy'])} {_ci(ci['balanced_accuracy'])} | {_f(m['qwk'])} "
                 f"{_ci(ci['qwk'])} | {_f(m['macro_f1'])} | {_f(m['auc_any'])} {_ci(ci['auc_any'])} | "
                 f"{_f(m['auc_top'])} | {_f(m['auc_any_age_adjusted'])} {_ci(ci['auc_any_age_adjusted'])} | " +
                 " | ".join(_f(v) for v in m["recall_per_class"]) + " |")
    L += ["", "## Adjacent classes (AUC of class k+1 against class k only)", "",
          "| run | " + " | ".join(f"{classes[c]} vs {classes[c + 1]}" for c in range(k - 1)) + " |",
          "|---|" + "---|" * (k - 1)]
    for r, d in summary["runs"].items():
        L.append(f"| {r} | " + " | ".join(_f(v) for v in d["metrics"]["auc_adjacent"]) + " |")
    L += ["", "## Confusion matrices (rows = true, columns = predicted: " + ", ".join(classes) + ")", ""]
    for r, d in summary["runs"].items():
        L.append(f"- {r}: {d['metrics']['confusion']}")
    if summary["paired"]:
        L += ["", "## Paired bootstrap differences (a minus b; Holm-adjusted per metric)", "",
              "| a | b | metric | delta | 95% CI | p (Holm) |", "|---|---|---|---|---|---|"]
        for p in summary["paired"]:
            L.append(f"| {p['a']} | {p['b']} | {p['metric']} | {p['delta']:+.3f} | {_ci(p['ci95'])} | "
                     f"{p['p_holm']:.3f} |")
    rows = [(r, d["residual_age"]) for r, d in summary["runs"].items() if d.get("residual_age")]
    if rows:
        L += ["", "## Severity score E[y] vs age inside each class (Spearman rho, p)", "",
              "| run | " + " | ".join(classes) + " |", "|---|" + "---|" * k]
        for r, ra in rows:
            cells = []
            for c in range(k):
                v = ra.get(f"class_{c}")
                cells.append("" if not v else f"{v['spearman_severity_vs_age']:+.2f} "
                             f"({'n/a' if v['p_value'] is None else format(v['p_value'], '.3g')})")
            L.append(f"| {r} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"
