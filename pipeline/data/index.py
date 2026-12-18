"""Slice index built from FILE NAMES only (no pixel is read): one row per image with its patient, session, scan and
slice number, the raw class folder and the model label.

The patient id comes from the named group `data.group_key` of `data.filename_regex`. Session (MR1/MR2) and scan
(mpr-k) are kept as separate columns and are NOT part of the patient id, so every image of a person shares one id.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from pipeline.config import Cfg

COLUMNS = ["path", "raw_class", "label", "label_idx", "patient_id", "session", "scan", "slice"]


class DataFormatError(ValueError):
    pass


@dataclass
class IndexResult:
    slices: pd.DataFrame
    unmatched: list = field(default_factory=list)
    missing_folders: list = field(default_factory=list)
    extra_folders: list = field(default_factory=list)
    multi_label_patients: dict = field(default_factory=dict)


def _images_under(folder: Path, extensions) -> list[Path]:
    exts = {e.lower() for e in extensions}
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def scan_index(cfg: Cfg) -> IndexResult:
    """Everything found, problems included (used by the audit). build_index() raises on problems instead."""
    root = cfg.path("data_root")
    if not root.is_dir():
        raise FileNotFoundError(f"paths.data_root does not exist: {root}")
    d = cfg.data
    class_map = d.class_map.to_dict()
    classes = list(d.classes)
    regex = re.compile(d.filename_regex)
    if d.group_key not in regex.groupindex:
        raise DataFormatError(f"data.filename_regex has no named group {d.group_key!r}")

    children = sorted(p for p in root.iterdir() if p.is_dir())
    missing = [name for name in class_map if not (root / name).is_dir()]
    extra = [c.name for c in children if c.name not in class_map and _images_under(c, d.image_extensions)]

    rows, unmatched = [], []
    for raw_class, label in class_map.items():
        folder = root / raw_class
        if not folder.is_dir():
            continue
        for p in _images_under(folder, d.image_extensions):
            m = regex.match(p.stem)
            if m is None:
                unmatched.append(str(p.relative_to(root).as_posix()))
                continue
            g = m.groupdict()
            rows.append({
                "path": p.relative_to(root).as_posix(),
                "raw_class": raw_class,
                "label": label,
                "label_idx": classes.index(label),
                "patient_id": g[d.group_key],
                "session": g.get("session") or "session",
                "scan": g.get("scan") or "scan",
                "slice": int(g["slice"]) if g.get("slice") is not None else -1,
            })
    df = pd.DataFrame(rows, columns=COLUMNS)
    if len(df) and (df["slice"] < 0).any():  # no slice group: number the images of each scan in name order
        df = df.sort_values(["patient_id", "session", "scan", "path"]).reset_index(drop=True)
        df["slice"] = df.groupby(["patient_id", "session", "scan"]).cumcount()
    df = df.sort_values(["patient_id", "session", "scan", "slice", "path"]).reset_index(drop=True)
    per_patient = df.groupby("patient_id")["raw_class"].unique() if len(df) else pd.Series(dtype=object)
    multi = {pid: sorted(v) for pid, v in per_patient.items() if len(v) > 1}
    return IndexResult(df, unmatched, missing, extra, multi)


def build_index(cfg: Cfg) -> pd.DataFrame:
    """The slice index; raises DataFormatError when the dataset does not match the configuration."""
    res = scan_index(cfg)
    problems = []
    if res.missing_folders:
        problems.append(f"class folders listed in data.class_map but missing: {res.missing_folders}")
    if res.extra_folders and cfg.data.strict_folders:
        problems.append(f"folders with images that are not in data.class_map: {res.extra_folders}")
    if res.unmatched:
        problems.append(f"{len(res.unmatched)} file names do not match data.filename_regex, e.g. {res.unmatched[:5]}")
    if res.multi_label_patients:
        sample = dict(list(res.multi_label_patients.items())[:5])
        problems.append(f"{len(res.multi_label_patients)} patients appear in several class folders, e.g. {sample}")
    if len(res.slices) == 0:
        problems.append("no image found")
    if problems:
        raise DataFormatError("dataset does not match the configuration:\n  - " + "\n  - ".join(problems))
    return res.slices
