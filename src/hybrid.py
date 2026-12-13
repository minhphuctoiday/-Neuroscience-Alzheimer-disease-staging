"""Hybrid CNN + XGBoost helpers.

Fixes for the original hybrid notebook: the CNN was never trained, the "features" were its 4 softmax outputs,
features came from a shuffled + augmented generator while labels came from `.classes` (misaligned), images were
divided by 255 twice and 58 samples were dropped by a hard-coded permutation(5700).
Here: a TRAINED CNN (weights/cnn.keras), its penultimate layer "features", unshuffled & unaugmented passes with
labels taken in the same pass, XGBoost fitted on train with balanced sample weights and tuned on val.
"""
import itertools

import numpy as np
import tensorflow as tf
import xgboost as xgb
from sklearn.metrics import f1_score, log_loss
from sklearn.utils.class_weight import compute_sample_weight

from src.config import CLASS_NAMES, SEED

FEATURE_LAYER = "features"
XGB_GRID = {"max_depth": [3, 4, 6], "learning_rate": [0.05, 0.1]}


def feature_model(cnn: tf.keras.Model, layer: str = FEATURE_LAYER) -> tf.keras.Model:
    return tf.keras.Model(cnn.input, cnn.get_layer(layer).output, name="cnn_features")


def extract_features(fmodel: tf.keras.Model, ds):
    """(features (N, d), labels (N,)) from ONE pass over an unshuffled, unaugmented dataset."""
    fs, ys = [], []
    for x, y in ds:
        fs.append(np.asarray(fmodel(x, training=False)).reshape(len(y), -1))
        ys.append(y.numpy())
    return np.concatenate(fs), np.concatenate(ys)


def make_xgb(**params) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=1000, early_stopping_rounds=50, subsample=0.8, colsample_bytree=0.8,
        objective="multi:softprob", eval_metric="mlogloss", tree_method="hist",
        random_state=SEED, n_jobs=-1, **params)


def train_xgb(F_train, y_train, F_val, y_val, grid: dict = None):
    """Small grid search scored on the VALIDATION split (never on test). Returns (best model, results table)."""
    grid = grid or XGB_GRID
    w_train = compute_sample_weight("balanced", y_train)
    w_val = compute_sample_weight("balanced", y_val)
    labels = list(range(len(CLASS_NAMES)))
    results, best = [], None
    for values in itertools.product(*grid.values()):
        params = dict(zip(grid.keys(), values))
        clf = make_xgb(**params)
        clf.fit(F_train, y_train, sample_weight=w_train, eval_set=[(F_val, y_val)],
                sample_weight_eval_set=[w_val], verbose=False)
        p = clf.predict_proba(F_val)
        row = {**params, "best_iteration": int(clf.best_iteration),
               "val_macro_f1": float(f1_score(y_val, p.argmax(1), labels=labels, average="macro", zero_division=0)),
               "val_balanced_logloss": float(log_loss(y_val, p, sample_weight=w_val, labels=labels))}
        results.append(row)
        if best is None or (row["val_macro_f1"], -row["val_balanced_logloss"]) > (
                best[1]["val_macro_f1"], -best[1]["val_balanced_logloss"]):
            best = (clf, row)
    return best[0], results
