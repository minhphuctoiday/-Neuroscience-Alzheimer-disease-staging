"""PyTorch datasets. Images are read and preprocessed HERE, one slice at a time, after the split.

- BagDataset(train=True):  one bag per PATIENT per epoch: one scan of the patient (random or first), then
  bags.train_slices slices, one drawn at random in each of that many equal-width bins of the scan (covers the whole
  slice range every time). Augmentation (train only) uses the same parameters for every slice of the bag.
- BagDataset(train=False): one bag per SCAN of the evaluation manifest (deterministic slices, no augmentation).
  Patient-level scores average the bags of a patient (pipeline/evaluation/patient_eval.py).
- SliceDataset: the manifest slices one by one (frozen feature extraction), optionally dimmed outside the brain.
- ScanMeasureDataset: the brain measures and thumbnails of every slice of one scan (pipeline/preprocessing/brain.py).
Every dataset checks the test-access guard when it is built.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from pipeline.config import Cfg
from pipeline.data.guard import check_split_access
from pipeline.preprocessing import brain
from pipeline.preprocessing.transforms import BagAugmenter, SlicePreprocessor, read_gray, to_model_tensor


class _Base(Dataset):
    def __init__(self, cfg: Cfg, split: str):
        check_split_access(split)
        self.split = split
        self.root = cfg.path("data_root")
        self.pre = SlicePreprocessor(cfg.preprocessing)
        self.mean = list(cfg.preprocessing.normalize.mean)
        self.std = list(cfg.preprocessing.normalize.std)

    def _load(self, rel_paths):
        imgs, geos, grays = [], [], []
        for rel in rel_paths:
            gray = read_gray(self.root / rel)
            img, geo = self.pre(gray)
            imgs.append(img)
            geos.append(geo)
            grays.append(gray)
        return np.stack(imgs), geos, grays


class BagDataset(_Base):
    def __init__(self, cfg: Cfg, split: str, train: bool, slices: pd.DataFrame = None, manifest: pd.DataFrame = None,
                 return_raw: bool = False):
        super().__init__(cfg, split)
        self.train = train
        self.return_raw = return_raw
        self.aug = BagAugmenter(cfg.augmentation) if (train and cfg.augmentation.enabled) else None
        self.k = int(cfg.bags.train_slices)
        self.scan_mode = cfg.bags.train_scan
        self.items = []
        if train:
            rows = slices[slices["split"] == split]
            for pid, g in rows.groupby("patient_id", sort=True):
                scans = [s.sort_values("slice") for _, s in g.groupby(["session", "scan"], sort=True)]
                self.items.append({"patient_id": pid, "label": int(g["label_idx"].iloc[0]),
                                   "scans": [(s["path"].tolist(), s["slice"].tolist()) for s in scans],
                                   "bag_ids": [f"{pid}|{s['session'].iloc[0]}|{s['scan'].iloc[0]}" for s in scans]})
        else:
            rows = manifest[manifest["split"] == split]
            for bag_id, g in rows.groupby("bag_id", sort=True):
                g = g.sort_values("slice")
                self.items.append({"patient_id": g["patient_id"].iloc[0], "label": int(g["label_idx"].iloc[0]),
                                   "scans": [(g["path"].tolist(), g["slice"].tolist())], "bag_ids": [bag_id]})
        if not self.items:
            raise ValueError(f"no bag for split {split!r}")

    def __len__(self):
        return len(self.items)

    def _pick_slices(self, n: int) -> list:
        if n <= self.k:
            return list(range(n))
        edges = np.floor(np.linspace(0, n, self.k + 1)).astype(int)
        return [int(torch.randint(lo, max(hi, lo + 1), ()).item()) for lo, hi in zip(edges[:-1], edges[1:])]

    def __getitem__(self, i):
        item = self.items[i]
        if self.train:
            s = int(torch.randint(len(item["scans"]), ()).item()) if self.scan_mode == "random" else 0
            paths, slice_ids = item["scans"][s]
            pick = self._pick_slices(len(paths))
            paths, slice_ids = [paths[j] for j in pick], [slice_ids[j] for j in pick]
            bag_id = item["bag_ids"][s]
        else:
            (paths, slice_ids), bag_id = item["scans"][0], item["bag_ids"][0]
        imgs, geos, grays = self._load(paths)
        x = torch.from_numpy(imgs).unsqueeze(1)  # uint8 (n, 1, S, S)
        if self.aug is not None:
            x = self.aug(x)
        out = {"images": to_model_tensor(x, self.mean, self.std), "label": item["label"],
               "patient_id": item["patient_id"], "bag_id": bag_id, "slices": slice_ids}
        if self.return_raw:
            out.update(geometry=geos, gray=grays, model_input_u8=x[:, 0].numpy())
        return out


class SliceDataset(_Base):
    def __init__(self, cfg: Cfg, split: str, manifest: pd.DataFrame, white_matter: dict = None):
        """white_matter: {bag_id: white-matter level of the scan}; when given, every slice is dimmed outside the brain
        (frozen.dim) before the usual preprocessing."""
        super().__init__(cfg, split)
        self.rows = manifest[manifest["split"] == split].reset_index(drop=True)
        self.white_matter = white_matter
        self.brain_cfg, self.dim_cfg = cfg.brain, cfg.frozen.dim

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        rel = self.rows.at[i, "path"]
        if self.white_matter is None:
            imgs, _, _ = self._load([rel])
        else:
            gray = read_gray(self.root / rel)
            gray = brain.dim_outside(gray, self.white_matter[self.rows.at[i, "bag_id"]], self.brain_cfg, self.dim_cfg)
            imgs = self.pre(gray)[0][None]
        return to_model_tensor(imgs, self.mean, self.std)[0], i


class ScanMeasureDataset(Dataset):
    """One item per scan: white-matter level, brain measures (n, len(MEASURES)) and thumbnails (n, w * h)."""

    def __init__(self, cfg: Cfg, split: str, slices: pd.DataFrame):
        check_split_access(split)
        self.root = cfg.path("data_root")
        self.brain_cfg = cfg.brain
        self.size = tuple(cfg.atrophy.thumbnail)
        self.items = []
        rows = slices[slices["split"] == split]
        for (pid, session, scan), g in rows.groupby(["patient_id", "session", "scan"], sort=True):
            g = g.sort_values("slice")
            self.items.append({"bag_id": f"{pid}|{session}|{scan}", "patient_id": pid,
                               "label": int(g["label_idx"].iloc[0]), "paths": g["path"].tolist(),
                               "slices": g["slice"].tolist()})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        grays = [read_gray(self.root / rel) for rel in self.items[i]["paths"]]
        b = self.brain_cfg
        wm = brain.white_matter_level(grays, b)
        return {"wm": wm, "M": np.stack([brain.measure_slice(g, wm, b) for g in grays]),
                "T": np.stack([brain.thumbnail(g, wm, b, self.size) for g in grays])}


def first_item(batch: list):
    return batch[0]


def collate_bags(batch: list) -> dict:
    n_max = max(b["images"].shape[0] for b in batch)
    _, c, h, w = batch[0]["images"].shape
    images = torch.zeros(len(batch), n_max, c, h, w)
    mask = torch.zeros(len(batch), n_max, dtype=torch.bool)
    for i, b in enumerate(batch):
        n = b["images"].shape[0]
        images[i, :n] = b["images"]
        mask[i, :n] = True
    return {"images": images, "mask": mask, "label": torch.tensor([b["label"] for b in batch]),
            "patient_id": [b["patient_id"] for b in batch], "bag_id": [b["bag_id"] for b in batch],
            "slices": [b["slices"] for b in batch]}
