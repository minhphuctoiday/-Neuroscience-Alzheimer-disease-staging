"""Frozen per-slice measurements, cached PER PATIENT so the folds of a k-fold run share them.

Nothing here is fitted: an ImageNet ResNet50 (never trained on MRI) and the brain measures of one scan at a time. A
cache file therefore does not depend on the split, and a patient that is TRAIN in one fold and TEST in another is
computed once. The test guard still applies: asking for the TEST split outside open_test() raises, cached or not.

    slice_features    (manifest rows of a split, ResNet50 stage features after GAP);  variant "raw" | "dim"
    patient_features  (patient ids, pooled features, label index): one row per patient
    scan_measures     per scan: slice numbers, white-matter level, brain measures, thumbnails
Cache: cache_dir/features/<key>/<patient>_<md5 of its slice paths>.npz and cache_dir/brain/<key>/<scan>_<md5>.npz.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from pipeline.config import Cfg, section_hash
from pipeline.data.datasets import ScanMeasureDataset, SliceDataset, first_item
from pipeline.data.guard import check_split_access
from pipeline.data.prepare import Prepared
from pipeline.models.factory import build_trunk
from pipeline.models.heads import gap
from pipeline.seed import make_generator, worker_init_fn
from pipeline.utils import amp_enabled

RAW, DIM = "raw", "dim"


def _md5(payload) -> str:
    return hashlib.md5(json.dumps(payload).encode()).hexdigest()


def _save(path, **arrays) -> None:
    """Write next to the target, then rename: an interrupted run never leaves half a cache file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + f".tmp{os.getpid()}.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _split_rows(table: pd.DataFrame, split: str) -> pd.DataFrame:
    check_split_access(split)
    return table[table["split"] == split].reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ ResNet50 features
def _feature_dir(cfg: Cfg, variant: str, use_amp: bool):
    sections = ["preprocessing", "model.backbone", "model.pretrained", "model.pretrained_weights",
                "model.pretrained_path", "xgb.feature_stage"] + (["brain", "frozen.dim"] if variant == DIM else [])
    # without pretrained weights the trunk is random and depends on the seed
    seed = None if cfg.model.pretrained else cfg.seed
    key = _md5([str(cfg.path("data_root")), variant, use_amp, seed, section_hash(cfg, *sections)])[:16]
    return cfg.path("cache_dir") / "features" / key


@torch.no_grad()
def _extract(cfg: Cfg, ds: SliceDataset, device, use_amp: bool):
    """Yield the features (batch, C) of the dataset's slices, in order."""
    with torch.random.fork_rng(devices=[]):  # same trunk at training and evaluation, even without pretrained weights
        torch.manual_seed(cfg.seed)
        trunk = build_trunk(cfg, freeze=()).to(device).eval()
    for p in trunk.parameters():
        p.requires_grad_(False)
    stage = cfg.xgb.feature_stage
    loader = DataLoader(ds, batch_size=cfg.xgb.extract_batch, shuffle=False, num_workers=cfg.train.num_workers,
                        worker_init_fn=worker_init_fn, generator=make_generator(cfg.seed))
    for x, _ in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            f = gap(trunk(x.to(device), taps=(stage,))[stage])
        yield f.float().cpu().numpy()


def slice_features(cfg: Cfg, prepared: Prepared, split: str, device, variant: str = RAW) -> tuple:
    """(manifest rows of `split`, features (rows, C)) with a frozen pretrained trunk; cached per patient."""
    if variant not in (RAW, DIM):
        raise ValueError(f"unknown feature variant {variant!r}")
    rows = _split_rows(prepared.manifest, split)
    use_amp = amp_enabled(cfg.train.amp, device)
    folder = _feature_dir(cfg, variant, use_amp)
    groups = rows.groupby("patient_id", sort=True).indices
    files = {pid: folder / f"{pid}_{_md5(rows['path'].iloc[idx].tolist())[:10]}.npz" for pid, idx in groups.items()}
    todo = [pid for pid in groups if not files[pid].exists()]
    if todo:
        levels = None
        if variant == DIM:
            levels = {s["bag_id"]: s["wm"] for s in scan_measures(cfg, prepared, split, thumbnails=False)}
        sub = pd.concat([rows.iloc[groups[pid]] for pid in todo], ignore_index=True)
        ends = np.cumsum([len(groups[pid]) for pid in todo])
        ds = SliceDataset(cfg, split, sub, levels)
        pending, done, k = [], 0, 0
        for f in _extract(cfg, ds, device, use_amp):
            pending.append(f)
            while k < len(todo) and done + sum(map(len, pending)) >= ends[k]:   # patient k is complete
                block = np.concatenate(pending)
                n = int(ends[k] - done)
                _save(files[todo[k]], F=block[:n])
                pending, done, k = [block[n:]], int(ends[k]), k + 1
    F = None
    for pid, idx in groups.items():
        with np.load(files[pid]) as z:
            f = z["F"]
        if F is None:
            F = np.zeros((len(rows), f.shape[1]), np.float32)
        F[idx] = f
    return rows, F


def patient_features(cfg: Cfg, prepared: Prepared, split: str, device, variant: str = RAW) -> tuple:
    """(patient_ids, X (patients, F), label_idx (patients,)) pooled over every manifest slice of each patient."""
    rows, F = slice_features(cfg, prepared, split, device, variant)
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


# ------------------------------------------------------------------------------------------------ brain measures
def scan_measures(cfg: Cfg, prepared: Prepared, split: str, thumbnails: bool = True) -> list[dict]:
    """One dict per scan of `split` (sorted by patient, session, scan): bag_id, patient_id, label_idx, slices (n,),
    wm, M (n, len(MEASURES)), T (n, w * h). Reads EVERY slice of the scan, whatever bags.eval_slices: a scan can only
    be aligned, and its white-matter level only be estimated, on its full slice range."""
    rows = _split_rows(prepared.slices, split)
    key = _md5([str(cfg.path("data_root")), section_hash(cfg, "brain", "atrophy.thumbnail")])[:16]
    folder = cfg.path("cache_dir") / "brain" / key
    ds = ScanMeasureDataset(cfg, split, rows)
    files = [folder / f"{it['bag_id'].replace('|', '_')}_{_md5(it['paths'])[:10]}.npz" for it in ds.items]
    todo = [i for i, f in enumerate(files) if not f.exists()]
    if todo:
        loader = DataLoader(torch.utils.data.Subset(ds, todo), batch_size=1, shuffle=False, collate_fn=first_item,
                            num_workers=cfg.train.num_workers, worker_init_fn=worker_init_fn,
                            generator=make_generator(cfg.seed))
        for i, item in zip(todo, loader):
            _save(files[i], wm=item["wm"], M=item["M"], T=item["T"].astype(np.float16))
    out = []
    for it, f in zip(ds.items, files):
        with np.load(f) as z:
            row = {"bag_id": it["bag_id"], "patient_id": it["patient_id"], "label_idx": it["label"],
                   "slices": np.asarray(it["slices"], int), "wm": float(z["wm"]), "M": z["M"], "paths": it["paths"]}
            if thumbnails:
                row["T"] = z["T"].astype(np.float32)
        out.append(row)
    return out
