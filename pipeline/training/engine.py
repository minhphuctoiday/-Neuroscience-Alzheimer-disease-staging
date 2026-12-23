"""Training / inference loops shared by the MIL models.

- Loss: cross-entropy weighted by the class of each bag (weights from the TRAIN patients), averaged over the bags of
  the micro-batch and divided by grad_accum. With equal micro-batch sizes, accumulating k micro-batches gives exactly
  the gradient of one batch k times larger (tests/pipeline_test.py checks it).
- AMP (CUDA only): fp16 autocast + GradScaler; gradients are unscaled before clipping.
- Inference: eval mode, no gradient, optional autocast; probabilities from softmax of fp32 logits.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from pipeline.data.datasets import collate_bags
from pipeline.seed import make_generator, worker_init_fn
from pipeline.utils import to_jsonable


def class_weight_tensor(labels, n_classes: int, mode: str) -> torch.Tensor | None:
    if mode == "none":
        return None
    if mode != "balanced":
        raise ValueError(f"train.class_weighting must be balanced or none, got {mode!r}")
    counts = np.bincount(np.asarray(labels, int), minlength=n_classes).astype(float)
    if (counts == 0).any():
        raise ValueError(f"a class has no training patient: counts {counts.tolist()}")
    return torch.tensor(counts.sum() / (n_classes * counts), dtype=torch.float32)


def weighted_ce(logits: torch.Tensor, y: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    per = F.cross_entropy(logits.float(), y, reduction="none")
    if weight is not None:
        per = per * weight[y]
    return per.mean()


def make_loader(ds, batch_size: int, shuffle: bool, cfg, collate=collate_bags) -> DataLoader:
    workers = int(cfg.train.num_workers)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, num_workers=workers,
                      worker_init_fn=worker_init_fn, generator=make_generator(cfg.seed),
                      persistent_workers=workers > 0, pin_memory=torch.cuda.is_available())


def make_optimizer(model, tcfg) -> torch.optim.Optimizer:
    """AdamW: head (lr_head), backbone (lr_backbone), and the cut-points of an ordinal head (lr_cutpoints, no weight
    decay: they are class offsets, like biases; see heads.OrdinalHead)."""
    backbone, head = model.param_groups()
    cut = model.cutpoint_parameters() if hasattr(model, "cutpoint_parameters") else []
    cut_ids = {id(p) for p in cut}
    groups = [{"params": [p for p in head if id(p) not in cut_ids], "lr": tcfg.lr_head, "name": "head"}]
    if backbone:
        groups.append({"params": backbone, "lr": tcfg.lr_backbone, "name": "backbone"})
    if cut:
        groups.append({"params": cut, "lr": tcfg.lr_cutpoints, "weight_decay": 0.0, "name": "cutpoints"})
    return torch.optim.AdamW(groups, weight_decay=tcfg.weight_decay)


def make_scheduler(optimizer, total_steps: int, warmup_steps: int):
    total_steps, warmup_steps = max(total_steps, 1), max(warmup_steps, 0)

    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(0.01, 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def autocast(device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)


def train_one_epoch(model, loader, optimizer, scheduler, scaler, class_w, device, use_amp: bool, accum: int,
                    grad_clip: float, max_steps: int = 0, done_steps: int = 0) -> dict:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses, steps, n_micro = [], 0, len(loader)
    for i, batch in enumerate(loader):
        images = batch["images"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        with autocast(device, use_amp):
            out = model(images, mask)
        loss = weighted_ce(out["logits"], y, class_w) / accum
        scaler.scale(loss).backward()
        losses.append(float(loss.detach()) * accum)
        if (i + 1) % accum == 0 or (i + 1) == n_micro:
            scaler.unscale_(optimizer)
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            steps += 1
            if max_steps and done_steps + steps >= max_steps:
                break
    return {"loss": float(np.mean(losses)) if losses else float("nan"), "steps": steps}


@torch.no_grad()
def predict_bags(model, loader, device, use_amp: bool, n_classes: int, positive_idx: int) -> pd.DataFrame:
    model.eval()
    rows = []
    for batch in loader:
        with autocast(device, use_amp):
            out = model(batch["images"].to(device), batch["mask"].to(device))
        probs = torch.softmax(out["logits"].float(), dim=1).cpu().numpy()
        att = out["attention"]
        for j in range(len(batch["bag_id"])):
            n = int(batch["mask"][j].sum())
            row = {"bag_id": batch["bag_id"][j], "patient_id": batch["patient_id"][j],
                   "label_idx": int(batch["label"][j]), "y_true": int(batch["label"][j] == positive_idx),
                   "p_pos": float(probs[j, positive_idx]),
                   "slices": " ".join(map(str, batch["slices"][j]))}
            row.update({f"p_{k}": float(probs[j, k]) for k in range(n_classes)})
            if att is not None:
                row["attention"] = " ".join(f"{v:.5f}" for v in att[j, :n].float().cpu().numpy())
            rows.append(row)
    return pd.DataFrame(rows)


def bag_log_loss(bags: pd.DataFrame, n_classes: int) -> float:
    p_true = np.array([row[f"p_{int(row['label_idx'])}"] for _, row in bags.iterrows()])
    return float(-np.log(np.clip(p_true, 1e-7, 1.0)).mean())


def save_checkpoint(path: Path, model, cfg_dict: dict, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": to_jsonable(cfg_dict), "meta": to_jsonable(meta)}, path)
