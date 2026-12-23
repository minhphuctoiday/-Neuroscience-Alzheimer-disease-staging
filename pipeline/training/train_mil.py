"""Train one MIL model (mean_mil | attn_mil | attention_ms), end-to-end with the ResNet backbone.

    python -m pipeline train --config configs/oasis1.yaml --model attn_mil [--set preprocessing.use_clahe=true]

Uses TRAIN patients to fit and VALIDATION patients for early stopping (patient-level AUC; with 3+ ordered
classes the mean of the cumulative AUCs P(y >= k)). The test split is never
opened here (the guard would raise). Output: weights_dir/<run>.pt (+ .meta.json) and output_dir/runs/<run>/.
"""
from __future__ import annotations

import datetime
import math
import time

import numpy as np
import pandas as pd
import torch

from pipeline.config import Cfg, positive_index, run_name, save_resolved, section_hash
from pipeline.constants import TRAIN, VAL
from pipeline.data.datasets import BagDataset
from pipeline.data.prepare import load_prepared
from pipeline.evaluation import multiclass as mc
from pipeline.evaluation.patient_eval import aggregate_bags, binary_metrics
from pipeline.models.factory import build_mil_model, is_mil
from pipeline.seed import seed_everything
from pipeline.training.engine import (bag_log_loss, class_weight_tensor, make_loader, make_optimizer,
                                      make_scheduler, predict_bags, save_checkpoint, train_one_epoch)
from pipeline.utils import amp_enabled, environment, resolve_device, write_json


def train_mil(cfg: Cfg, log=print):
    if not is_mil(cfg.model.name):
        raise ValueError(f"train_mil: {cfg.model.name!r} is not a MIL model (use train-xgb for xgb)")
    seed_everything(cfg.seed, cfg.train.deterministic)
    device = resolve_device(cfg.train.device)
    use_amp = amp_enabled(cfg.train.amp, device)
    classes = list(cfg.data.classes)
    pos = positive_index(cfg)
    name = run_name(cfg)
    run_dir = cfg.path("output_dir") / "runs" / name
    ckpt_path = cfg.path("weights_dir") / f"{name}.pt"
    save_resolved(cfg, run_dir / "config.yaml")

    prepared = load_prepared(cfg)
    train_ds = BagDataset(cfg, TRAIN, train=True, slices=prepared.slices)
    val_ds = BagDataset(cfg, VAL, train=False, manifest=prepared.manifest)
    train_loader = make_loader(train_ds, cfg.train.batch_bags, True, cfg)
    val_loader = make_loader(val_ds, cfg.train.batch_bags, False, cfg)

    model = build_mil_model(cfg, len(classes)).to(device)
    train_labels = prepared.split.loc[prepared.split["split"] == TRAIN, "label_idx"].to_numpy()
    class_w = class_weight_tensor(train_labels, len(classes), cfg.train.class_weighting)
    class_w = class_w.to(device) if class_w is not None else None
    optimizer = make_optimizer(model, cfg.train)
    accum = max(int(cfg.train.grad_accum), 1)
    steps_per_epoch = math.ceil(len(train_loader) / accum)
    total_steps = steps_per_epoch * cfg.train.epochs
    if cfg.train.max_train_steps:
        total_steps = min(total_steps, cfg.train.max_train_steps)
    scheduler = make_scheduler(optimizer, total_steps, int(cfg.train.warmup_epochs * steps_per_epoch))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[{name}] device={device} amp={use_amp} params={n_params / 1e6:.1f}M trainable={n_train / 1e6:.1f}M "
        f"train patients={len(train_ds)} val bags={len(val_ds)} class weights={class_w}")

    base_meta = {"run": name, "kind": "mil", "model": cfg.model.name, "classes": classes,
                 "positive_class": cfg.data.positive_class, "label_scheme": cfg.data.label_scheme,
                 "head": cfg.model.head, "seed": cfg.seed, "split_md5": prepared.split_md5,
                 "manifest_md5": prepared.manifest_md5, "preprocessing_hash": section_hash(cfg, "preprocessing"),
                 "use_clahe": bool(cfg.preprocessing.use_clahe), "amp": use_amp, "params": n_params,
                 "trainable_params": n_train, "env": environment()}
    best, best_epoch, bad, done, history = -np.inf, 0, 0, 0, []
    for epoch in range(1, cfg.train.epochs + 1):
        t0 = time.perf_counter()
        tr = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, class_w, device, use_amp, accum,
                             cfg.train.grad_clip, cfg.train.max_train_steps, done)
        done += tr["steps"]
        bags = predict_bags(model, val_loader, device, use_amp, len(classes), pos)
        pat = aggregate_bags(bags)
        val_loss = bag_log_loss(bags, len(classes))
        if len(classes) == 2:
            val = binary_metrics(pat["y_true"], pat["p_pos"], 0.5)
            val_auc, extra = val["roc_auc"], {"val_bal_acc@0.5": val["balanced_accuracy"]}
        else:  # ordered classes: mean cumulative AUC (smooth, threshold-free), argmax metrics for the record
            val = mc.metrics(pat["label_idx"], mc.probs_of(pat, len(classes)))
            val_auc = mc.cumulative_auc(pat["label_idx"], mc.probs_of(pat, len(classes)))
            extra = {"val_bal_acc": val["balanced_accuracy"], "val_qwk": val["qwk"]}
        monitor = val_auc if np.isfinite(val_auc) else -val_loss
        improved = monitor > best + 1e-6
        row = {"epoch": epoch, "train_loss": tr["loss"], "val_bag_loss": val_loss, "val_auc": val_auc, **extra,
               "lr_head": optimizer.param_groups[0]["lr"], "seconds": round(time.perf_counter() - t0, 1),
               "best": improved}
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        log(f"[{name}] epoch {epoch}: train_loss={tr['loss']:.4f} val_loss={val_loss:.4f} "
            f"val_auc={val_auc:.4f} ({row['seconds']}s){' *' if improved else ''}")
        if improved:
            best, best_epoch, bad = monitor, epoch, 0
            meta = {**base_meta, "epoch": epoch, "val_patient_metrics": val, "val_monitor": val_auc,
                    "val_bag_loss": val_loss,
                    "created": datetime.datetime.now().isoformat(timespec="seconds")}
            save_checkpoint(ckpt_path, model, cfg.to_dict(), meta)
            write_json(ckpt_path.with_suffix(".meta.json"), {**meta, "config": cfg.to_dict(),
                                                              "checkpoint": ckpt_path.name})
        else:
            bad += 1
        if bad >= cfg.train.early_stopping.patience:
            log(f"[{name}] early stopping at epoch {epoch} (best epoch {best_epoch})")
            break
        if cfg.train.max_train_steps and done >= cfg.train.max_train_steps:
            log(f"[{name}] reached train.max_train_steps={cfg.train.max_train_steps}")
            break
    log(f"[{name}] best epoch {best_epoch}, checkpoint {ckpt_path}")
    return ckpt_path
