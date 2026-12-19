"""Model 1: frozen ImageNet ResNet50 features -> patient embedding -> XGBoost (two stages, no backprop into ResNet50).

    python -m pipeline train-xgb --config configs/oasis1.yaml [--set preprocessing.use_clahe=true]

Shapes: every manifest slice x (3, S, S) -> ResNet50 up to xgb.feature_stage (layer4: 2048 x S/32 x S/32) -> GAP
(2048,) -> per patient, pooled over ALL its manifest slices (every scan and session) with xgb.feature_pool
(mean -> 2048, mean+max -> 4096) -> X (patients, F) -> XGBoost -> p(positive) per patient.
Hyper-parameters are chosen on VALIDATION patients (AUC, then log-loss); training uses balanced sample weights from
the TRAIN patients. Features are cached under cache_dir (key: split, manifest, preprocessing, backbone, split name).
"""
from __future__ import annotations

import datetime
import hashlib
import itertools
import json

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
from torch.utils.data import DataLoader

from pipeline.config import Cfg, positive_index, run_name, save_resolved, section_hash
from pipeline.constants import TRAIN, VAL
from pipeline.data.datasets import SliceDataset
from pipeline.data.prepare import Prepared, load_prepared
from pipeline.models.factory import XGB_ARCH, build_trunk
from pipeline.models.heads import gap
from pipeline.seed import make_generator, seed_everything, worker_init_fn
from pipeline.utils import amp_enabled, environment, resolve_device, write_json


def _feature_key(cfg: Cfg, prepared: Prepared, split: str) -> str:
    payload = json.dumps([prepared.split_md5, prepared.manifest_md5, split,
                          section_hash(cfg, "preprocessing", "model.backbone", "model.pretrained",
                                       "model.pretrained_weights", "model.pretrained_path", "xgb.feature_stage")])
    return hashlib.md5(payload.encode()).hexdigest()[:16]


@torch.no_grad()
def slice_features(cfg: Cfg, prepared: Prepared, split: str, device) -> tuple:
    """(manifest rows of `split`, features (rows, C)) with a frozen pretrained trunk; cached."""
    path = cfg.path("cache_dir") / "features" / f"{split}_{_feature_key(cfg, prepared, split)}.npz"
    ds = SliceDataset(cfg, split, prepared.manifest)  # also checks the test guard
    if path.exists():
        return ds.rows, np.load(path)["F"]
    with torch.random.fork_rng(devices=[]):  # same trunk at training and evaluation, even without pretrained weights
        torch.manual_seed(cfg.seed)
        trunk = build_trunk(cfg, freeze=()).to(device).eval()
    for p in trunk.parameters():
        p.requires_grad_(False)
    stage = cfg.xgb.feature_stage
    use_amp = amp_enabled(cfg.train.amp, device)
    loader = DataLoader(ds, batch_size=cfg.xgb.extract_batch, shuffle=False, num_workers=cfg.train.num_workers,
                        worker_init_fn=worker_init_fn, generator=make_generator(cfg.seed))
    feats = []
    for x, _ in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            f = gap(trunk(x.to(device), taps=(stage,))[stage])
        feats.append(f.float().cpu().numpy())
    F = np.concatenate(feats)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, F=F)
    return ds.rows, F


def patient_features(cfg: Cfg, prepared: Prepared, split: str, device) -> tuple:
    """(patient_ids, X (patients, F), label_idx (patients,)) pooled over every manifest slice of each patient."""
    rows, F = slice_features(cfg, prepared, split, device)
    pools = list(cfg.xgb.feature_pool)
    bad = sorted(set(pools) - {"mean", "max"})
    if bad:
        raise ValueError(f"xgb.feature_pool: unknown {bad} (use mean and/or max)")
    ids, X, y = [], [], []
    for pid, idx in rows.groupby("patient_id", sort=True).indices.items():
        parts = [F[idx].mean(0) if p == "mean" else F[idx].max(0) for p in pools]
        ids.append(pid)
        X.append(np.concatenate(parts))
        y.append(int(rows.at[idx[0], "label_idx"]))
    return ids, np.stack(X), np.array(y)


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
