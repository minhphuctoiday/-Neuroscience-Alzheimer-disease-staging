"""Patient-level k-fold: train and evaluate every model on each fold, then pool the out-of-fold predictions.

    python -m pipeline cv --config configs/oasis1.yaml [--folds 0 1 2] [--check-leakage] [--force]
    python -m pipeline cv-evaluate --config configs/oasis1.yaml        # only the pooled step

Per fold k (split.method = kfold, split.fold = k):
  split          one split file per fold (paths.split_csv_kfold), written once, reused and verified;
  train          every model of evaluation.models, weights in weights_dir/cv<K>/fold<k>/;
  evaluate       the usual patient-level evaluation on the fold's test patients (outputs_dir/cv<K>/fold<k>/);
then, once every fold is evaluated, pipeline/evaluation/cv_pool.py pools the K test sets (the whole cohort).

A fold whose evaluation/comparison.json exists is skipped (so an interrupted session can be resumed), unless --force.
Grad-CAM is not part of this loop; run `gradcam` on a fold by passing --set split.method=kfold --set split.fold=k.
"""
from __future__ import annotations

from pipeline.config import load_config
from pipeline.evaluation.cv_pool import comparison_path, cv_evaluate, fold_configs


def run_cv(files, overrides=(), folds=None, log=print, regenerate=False, check_leakage=False, force=False):
    from pipeline.data.prepare import prepare_split
    from pipeline.evaluation.compare import evaluate_runs
    from pipeline.training.dispatch import train_named

    cfgs = fold_configs(files, overrides)
    n = len(cfgs)
    chosen = list(range(n)) if not folds else sorted(set(folds))
    bad = [k for k in chosen if not 0 <= k < n]
    if bad:
        raise ValueError(f"--folds {bad}: folds are numbered 0..{n - 1} (split.n_folds={n})")
    for k in chosen:
        cfg = cfgs[k]
        if comparison_path(cfg).exists() and not force:
            log(f"fold {k}: already evaluated ({comparison_path(cfg)}), skipped (--force to redo)")
            continue
        log(f"===== fold {k} of {n} =====")
        rep = prepare_split(cfg, regenerate=regenerate)
        log(f"fold {k}: split {rep['split_file']['action']} (md5 {rep['split_file']['md5']}), patients "
            f"{rep['leakage_checks']['patients']} by label {rep['leakage_checks']['patients_by_label']}")
        if check_leakage:
            from pipeline.data.leakage import run_leakage_checks
            run_leakage_checks(cfg, log)
        sets = list(overrides) + ["split.method=kfold", f"split.fold={k}"]
        for name in cfg.evaluation.models:
            train_named(files, sets, name, log)
        evaluate_runs(cfg, log)
    missing = [c.split.fold for c in cfgs if not comparison_path(c).exists()]
    if missing:
        log(f"pooled evaluation waits for the folds {missing}: `python -m pipeline cv --folds {' '.join(map(str, missing))}`")
        return None
    return cv_evaluate(files, overrides, log)
