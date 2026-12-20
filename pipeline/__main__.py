"""Command line of the OASIS-1 pipeline.

    python -m pipeline <command> [--config FILE ...] [--set key=value ...] [command options]

Commands, in the order of a full run:
    audit           raw data audit (folders, regex, classes, sizes, duplicates, metadata)   -> outputs/.../data/audit.*
    split           patient-level split (written once, then reused and verified)  [--regenerate]
    check-leakage   A1-A6 anti-leakage checks of the split                                   -> .../leakage_report.json
    train-xgb       model 1: frozen ResNet50 features + XGBoost
    train           one model: --model mean_mil | attn_mil | attention_ms | xgb, and with 2 classes
                    frozen_lr | frozen_lr_dim | atrophy | fusion (linear models, no GPU needed)
    evaluate        patient-level comparison of every trained run on the same test patients
    gradcam         Grad-CAM / Grad-CAM++ heatmaps of the MIL runs (layer4) + attention top-k slices
    memprobe        peak GPU memory / time of one training step per MIL model (random data)
    cv              patient-level k-fold: split + train + evaluate every fold [--folds ...], then pool them
    cv-evaluate     pool the out-of-fold predictions of the evaluated folds (CIs, age-adjusted comparison)
    all             audit, split, check-leakage, every model of evaluation.models, evaluate, gradcam

--config may be repeated (later files override earlier ones, e.g. configs/oasis1.yaml then configs/kaggle.yaml);
without --config, configs/oasis1.yaml is used. --set overrides one key (e.g. --set preprocessing.use_clahe=true).
"""
from __future__ import annotations

import argparse
import sys
import time

from pipeline.config import REPO_ROOT, load_config

DEFAULT_CONFIG = REPO_ROOT / "configs" / "oasis1.yaml"


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", action="append", default=[], help="YAML file (repeatable)")
    common.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override one configuration key (repeatable)")
    p = argparse.ArgumentParser(prog="python -m pipeline", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("audit", parents=[common], help="audit the raw image set")
    sp = sub.add_parser("split", parents=[common], help="make or verify the patient-level split")
    sp.add_argument("--regenerate", action="store_true", help="overwrite an existing split file on purpose")
    sub.add_parser("check-leakage", parents=[common], help="anti-leakage checks A1-A6")
    sub.add_parser("train-xgb", parents=[common], help="train the ResNet50 + XGBoost model")
    tp = sub.add_parser("train", parents=[common], help="train one model")
    tp.add_argument("--model", help="mean_mil | attn_mil | attention_ms | xgb | frozen_lr | frozen_lr_dim | atrophy | "
                                      "fusion (default: model.name)")
    sub.add_parser("evaluate", parents=[common], help="compare every trained run at patient level")
    sub.add_parser("gradcam", parents=[common], help="export Grad-CAM / Grad-CAM++ heatmaps")
    mp = sub.add_parser("memprobe", parents=[common], help="peak memory of one training step per model")
    mp.add_argument("--models", nargs="*", help="subset of the MIL models (default: all three)")
    mp.add_argument("--steps", type=int, default=2)
    cp = sub.add_parser("cv", parents=[common], help="k-fold on patients: every fold, then the pooled evaluation")
    cp.add_argument("--folds", nargs="*", type=int, help="folds to run (default: all, e.g. --folds 0 1)")
    cp.add_argument("--regenerate", action="store_true", help="overwrite existing fold split files on purpose")
    cp.add_argument("--check-leakage", action="store_true", help="also run the A1-A6 checks on every fold (slow)")
    cp.add_argument("--force", action="store_true", help="redo folds that are already evaluated")
    sub.add_parser("cv-evaluate", parents=[common], help="pool the out-of-fold predictions of all folds")
    ap = sub.add_parser("all", parents=[common], help="the whole pipeline")
    ap.add_argument("--regenerate", action="store_true", help="overwrite an existing split file on purpose")
    return p


def _train(cfg_files, overrides, model_name):
    from pipeline.training.dispatch import train_named
    return train_named(cfg_files, overrides, model_name, log)


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    files = args.config or [DEFAULT_CONFIG]
    cfg = load_config(files, args.overrides)
    cmd = args.command
    if cmd == "cv":
        from pipeline.cv import run_cv
        run_cv(files, args.overrides, args.folds, log, args.regenerate, args.check_leakage, args.force)
        return 0
    if cmd == "cv-evaluate":
        from pipeline.evaluation.cv_pool import cv_evaluate
        cv_evaluate(files, args.overrides, log)
        return 0
    if cmd in ("audit", "all"):
        from pipeline.data.audit import run_audit
        run_audit(cfg, log)
    if cmd in ("split", "all"):
        from pipeline.data.prepare import prepare_split
        rep = prepare_split(cfg, regenerate=args.regenerate)
        log(f"split {rep['split_file']['action']}: {rep['split_file']['path']} (md5 {rep['split_file']['md5']})")
        log(f"patients {rep['leakage_checks']['patients']} by label {rep['leakage_checks']['patients_by_label']}")
        for w in rep["leakage_checks"].get("warnings", []):
            log("WARNING", w)
    if cmd in ("check-leakage", "all"):
        from pipeline.data.leakage import run_leakage_checks
        run_leakage_checks(cfg, log)
    if cmd == "train-xgb":
        _train(files, args.overrides, "xgb")
    if cmd == "train":
        _train(files, args.overrides, args.model)
    if cmd == "all":
        for name in cfg.evaluation.models:
            _train(files, args.overrides, name)
    if cmd in ("evaluate", "all"):
        from pipeline.evaluation.compare import evaluate_runs
        evaluate_runs(cfg, log)
    if cmd in ("gradcam", "all"):
        from pipeline.explainability.run_gradcam import run_gradcam
        run_gradcam(cfg, log)
    if cmd == "memprobe":
        from pipeline.training.memprobe import run_memprobe
        run_memprobe(files, args.overrides, args.models, args.steps, log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
