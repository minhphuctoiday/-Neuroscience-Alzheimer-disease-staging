"""Logistic probes, Platt calibration and the two-member fusion. Rows are PATIENTS, so plain folds are patient folds.

A fitted probe is collapsed to one linear map (impute -> standardise -> weights), stored as plain arrays: no pickle,
readable with numpy alone, and equal to the scikit-learn pipeline it comes from (tests/pipeline_test.py).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def sigmoid(x):
    x = np.asarray(x, float)
    return np.where(x >= 0, 1 / (1 + np.exp(-np.abs(x))), np.exp(-np.abs(x)) / (1 + np.exp(-np.abs(x))))


def impute(X, fill):
    return np.where(np.isfinite(X), X, fill)


def column_medians(X) -> np.ndarray:
    """Median of the finite values of every column (0 for a column without any)."""
    return np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0.0 for c in np.asarray(X, float).T])


@dataclass
class LinearProbe:
    fill: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    bias: float

    def decision(self, X) -> np.ndarray:
        """Logit of P(positive class)."""
        return (impute(np.asarray(X, float), self.fill) - self.mean) / self.scale @ self.weight + self.bias

    def arrays(self, prefix: str = "") -> dict:
        return {prefix + k: np.asarray(getattr(self, k)) for k in ("fill", "mean", "scale", "weight", "bias")}

    @classmethod
    def from_arrays(cls, z, prefix: str = "") -> "LinearProbe":
        return cls(**{k: z[prefix + k] for k in ("fill", "mean", "scale", "weight")}, bias=float(z[prefix + "bias"]))


def inner_cv(y, n_splits: int, seed: int) -> StratifiedKFold:
    smallest = int(np.bincount(np.asarray(y, int), minlength=2).min())
    if smallest < 2:
        raise ValueError(f"the smallest class has {smallest} TRAIN patients: too few for an inner cross-validation")
    return StratifiedKFold(min(int(n_splits), smallest), shuffle=True, random_state=seed)


def fit_probe(X, y, C_grid, n_splits: int, seed: int, n_pca: int = 0) -> tuple[LinearProbe, np.ndarray, dict]:
    """(probe, out-of-fold decision values of the TRAIN patients, report). C: best inner-CV AUC, the strongest
    regularisation on ties."""
    y = np.asarray(y, int)
    cv = inner_cv(y, n_splits, seed)
    fill = column_medians(X)
    Xf = impute(np.asarray(X, float), fill)
    steps = [StandardScaler()]
    if n_pca:
        largest = min(Xf.shape[1], int(len(y) * (1 - 1 / cv.n_splits)) - 1)     # what an inner training fold allows
        steps.append(PCA(min(int(n_pca), largest), svd_solver="full"))
    steps.append(LogisticRegression(class_weight="balanced", max_iter=5000))
    grid = GridSearchCV(make_pipeline(*steps), {"logisticregression__C": sorted(float(c) for c in C_grid)},
                        scoring="roc_auc", cv=cv).fit(Xf, y)
    best = grid.best_estimator_
    oof = cross_val_predict(best, Xf, y, cv=cv, method="decision_function")
    scaler, lr = best[0], best[-1]
    weight, bias = lr.coef_[0], float(lr.intercept_[0])
    if n_pca:
        pca = best[1]
        weight, bias = pca.components_.T @ weight, bias - float(pca.mean_ @ pca.components_.T @ weight)
    report = {"C": float(grid.best_params_["logisticregression__C"]), "inner_auc": float(grid.best_score_),
              "inner_auc_per_C": {str(c): float(a) for c, a in zip(grid.cv_results_["param_logisticregression__C"],
                                                                   grid.cv_results_["mean_test_score"])},
              "inner_folds": cv.n_splits, "n_train": len(y), "n_features": int(Xf.shape[1])}
    return LinearProbe(fill, scaler.mean_, scaler.scale_, weight, bias), oof, report


# ------------------------------------------------------------------------------------------------ fusion
def platt(decision, y) -> tuple[float, float]:
    """(slope, intercept) of P(y) = sigmoid(slope * decision + intercept), balanced classes. A member whose
    out-of-fold ranking is no better than chance gets slope 0 (it says nothing), never a negative one."""
    lr = LogisticRegression(C=1e6, class_weight="balanced", max_iter=5000).fit(np.asarray(decision)[:, None], y)
    slope = float(lr.coef_[0, 0])
    return (slope, float(lr.intercept_[0])) if slope > 0 else (0.0, 0.0)


@dataclass
class Fusion:
    slopes: np.ndarray           # (2,)
    intercepts: np.ndarray       # (2,)
    w: float                     # share of the first member

    def decision(self, first, second) -> np.ndarray:
        a = self.slopes[0] * np.asarray(first) + self.intercepts[0]
        b = self.slopes[1] * np.asarray(second) + self.intercepts[1]
        return self.w * a + (1 - self.w) * b


def balanced_log_loss(decision, y) -> float:
    y = np.asarray(y, int)
    loss = np.logaddexp(0, -(2 * y - 1) * np.asarray(decision, float))
    return float((loss[y == 1].mean() + loss[y == 0].mean()) / 2)


def fit_fusion(oof_first, oof_second, y, weight_range, weight_steps: int) -> tuple[Fusion, dict]:
    """Calibrate both members and choose w in `weight_range`, all on out-of-fold predictions of TRAIN patients."""
    cal = [platt(oof_first, y), platt(oof_second, y)]
    slopes, intercepts = np.array([c[0] for c in cal]), np.array([c[1] for c in cal])
    grid = np.linspace(float(weight_range[0]), float(weight_range[1]), int(weight_steps))
    losses = [balanced_log_loss(Fusion(slopes, intercepts, w).decision(oof_first, oof_second), y) for w in grid]
    best = int(np.argmin(losses))
    report = {"w_first": float(grid[best]), "train_oof_log_loss": losses[best], "slopes": slopes.tolist(),
              "intercepts": intercepts.tolist(), "at_bound": bool(len(grid) > 1 and best in (0, len(grid) - 1))}
    return Fusion(slopes, intercepts, float(grid[best])), report
