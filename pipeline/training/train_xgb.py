"""Model 1: frozen ImageNet ResNet50 features -> patient embedding -> XGBoost (two stages, no backprop into ResNet50).

    python -m pipeline train-xgb --config configs/oasis1.yaml [--set preprocessing.use_clahe=true]

Shapes: every manifest slice x (3, S, S) -> ResNet50 up to xgb.feature_stage (layer4: 2048 x S/32 x S/32) -> GAP
(2048,) -> per patient, pooled over ALL its manifest slices (every scan and session) with xgb.feature_pool
(mean -> 2048, mean+max -> 4096) -> X (patients, F) -> XGBoost -> p(positive) per patient.
Hyper-parameters are chosen on VALIDATION patients (AUC, then log-loss); training uses balanced sample weights from
the TRAIN patients. Features come from pipeline/probes/features.py, cached per patient under cache_dir (shared by the
folds).
"""
from __future__ import annotations

import datetime
import itertools

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

from pipeline.config import Cfg, positive_index, run_name, save_resolved, section_hash
from pipeline.constants import TRAIN, VAL
from pipeline.data.prepare import load_prepared
from pipeline.models.factory import XGB_ARCH
from pipeline.probes.features import patient_features
from pipeline.seed import seed_everything
from pipeline.utils import environment, resolve_device, write_json


def predict_booster(booster: xgb.Booster, X: np.ndarray, n_classes: int) -> np.ndarray:
    p = booster.predict(xgb.DMatrix(X))
    return np.stack([1 - p, p], axis=1) if n_classes == 2 else p


def train_xgb(cfg: Cfg, log=print):
    seed_everything(cfg.seed, cfg.train.deterministic)
    device = resolve_device(cfg.train.device)
    classes = list(cfg.data.classes)
    pos, k = positive_index(cfg), len(classes)
    name = run_name(cfg, XGB_ARCH)
    run_dir = cfg.path("output_dir") / "runs" / name
    save_resolved(cfg, run_dir / "config.yaml")
    prepared = load_prepared(cfg)
    _, Xtr, ytr = patient_features(cfg, prepared, TRAIN, device)
    _, Xva, yva = patient_features(cfg, prepared, VAL, device)
    log(f"[{name}] patient features: train {Xtr.shape}, val {Xva.shape}")
    w_tr, w_va = compute_sample_weight("balanced", ytr), compute_sample_weight("balanced", yva)
    x = cfg.xgb
    common = dict(n_estimators=x.n_estimators, early_stopping_rounds=x.early_stopping_rounds, subsample=x.subsample,
                  colsample_bytree=x.colsample_bytree, tree_method="hist", random_state=cfg.seed, n_jobs=-1,
                  objective="binary:logistic" if k == 2 else "multi:softprob",
                  eval_metric="logloss" if k == 2 else "mlogloss")
    grid = x.grid.to_dict()
    results, best = [], None
    for values in itertools.product(*grid.values()):
        params = dict(zip(grid.keys(), values))
        clf = xgb.XGBClassifier(**common, **params)
        clf.fit(Xtr, ytr, sample_weight=w_tr, eval_set=[(Xva, yva)], sample_weight_eval_set=[w_va], verbose=False)
        p = clf.predict_proba(Xva)
        if k == 2:
            auc = roc_auc_score((yva == pos).astype(int), p[:, pos]) if len(np.unique(yva)) > 1 else float("nan")
        else:  # ordered classes: mean cumulative AUC, as for the MIL models
            from pipeline.evaluation.multiclass import cumulative_auc
            auc = cumulative_auc(yva, p)
        row = {**params, "best_iteration": int(clf.best_iteration), "val_auc": float(auc),
               "val_logloss": float(log_loss(yva, p, labels=list(range(k))))}
        results.append(row)
        key = (np.nan_to_num(row["val_auc"], nan=-1.0), -row["val_logloss"])
        if best is None or key > best[0]:
            best = (key, clf, row)
    _, clf, row = best
    booster = clf.get_booster()[: clf.best_iteration + 1]  # keep the trees up to the best validation round
    path = cfg.path("weights_dir") / f"{name}.ubj"
    path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path))
    pd.DataFrame(results).to_csv(run_dir / "grid.csv", index=False)
    meta = {"run": name, "kind": "xgb", "model": XGB_ARCH, "classes": classes,
            "positive_class": cfg.data.positive_class, "label_scheme": cfg.data.label_scheme, "seed": cfg.seed,
            "split_md5": prepared.split_md5,
            "manifest_md5": prepared.manifest_md5, "preprocessing_hash": section_hash(cfg, "preprocessing"),
            "use_clahe": bool(cfg.preprocessing.use_clahe), "best_params": row, "n_features": int(Xtr.shape[1]),
            "env": environment(), "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "checkpoint": path.name, "config": cfg.to_dict()}
    write_json(path.with_suffix(".meta.json"), meta)
    log(f"[{name}] best {row}; saved {path}")
    return path
