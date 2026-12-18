"""PyTorch datasets. Images are read and preprocessed HERE, one slice at a time, after the split.

- BagDataset(train=True):  one bag per PATIENT per epoch: one scan of the patient (random or first), then
  bags.train_slices slices, one drawn at random in each of that many equal-width bins of the scan (covers the whole
  slice range every time). Augmentation (train only) uses the same parameters for every slice of the bag.
- BagDataset(train=False): one bag per SCAN of the evaluation manifest (deterministic slices, no augmentation).
  Patient-level scores average the bags of a patient (pipeline/evaluation/patient_eval.py).
- SliceDataset: the manifest slices one by one (frozen feature extraction for the XGBoost model).
Every dataset checks the test-access guard when it is built.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from pipeline.config import Cfg
from pipeline.data.guard import check_split_access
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
    def __init__(self, cfg: Cfg, split: str, manifest: pd.DataFrame):
        super().__init__(cfg, split)
        self.rows = manifest[manifest["split"] == split].reset_index(drop=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        imgs, _, _ = self._load([self.rows.at[i, "path"]])
        return to_model_tensor(imgs, self.mean, self.std)[0], i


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
