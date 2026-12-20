"""Linear models of version 4 (2 classes): frozen_lr, frozen_lr_dim, atrophy, fusion. No backprop, no GPU needed.

    python -m pipeline train --model frozen_lr --config configs/oasis1.yaml --config configs/age60.yaml

  frozen_lr      frozen ImageNet ResNet50 features of the raw slices, mean over all slices of the patient
                 -> standardise -> logistic regression (the features of "xgb", a linear classifier instead of trees)
  frozen_lr_dim  the same on slices cropped to the head and dimmed outside the brain (comparison)
  atrophy        brain measures per aligned slice level (pipeline/probes/align.py) -> PCA -> logistic regression
  fusion         two of them (fusion.members), calibrated and mixed on out-of-fold TRAIN predictions

Everything that is fitted (slice template, medians, scaling, PCA, weights, C, calibration, mixing weight) uses the
TRAIN patients of the fold only. Validation patients are predicted for the log, they choose nothing.
Checkpoint: weights_dir/<run>.npz (plain arrays) + <run>.meta.json.
"""
from __future__ import annotations

import datetime

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pipeline.config import Cfg, ConfigError, positive_index, run_name, save_resolved, section_hash
from pipeline.constants import TRAIN, VAL
from pipeline.data.prepare import Prepared, load_prepared
from pipeline.models.factory import ATROPHY, FROZEN_VARIANTS, FUSION
from pipeline.preprocessing.brain import brain_mask
from pipeline.preprocessing.transforms import read_gray
from pipeline.probes.align import (Template, band_feature_names, band_features, fit_template, one_scan_each,
                                   scan_shifts)
from pipeline.probes.features import patient_features, scan_measures
from pipeline.probes.linear import Fusion, LinearProbe, fit_fusion, fit_probe, sigmoid
from pipeline.seed import seed_everything
from pipeline.utils import environment, resolve_device, write_json


def _members(cfg: Cfg, model: str) -> list[str]:
    return list(cfg.fusion.members) if model == FUSION else [model]


def _matrix(cfg: Cfg, prepared: Prepared, split: str, device, member: str, template: Template | None):
    """(patient_ids, X, label_idx) of one member model; the atrophy template must already be fitted."""
    if member == ATROPHY:
        scans = scan_measures(cfg, prepared, split)
        return band_features(scans, scan_shifts(scans, template), cfg.atrophy.bands)
    return patient_features(cfg, prepared, split, device, FROZEN_VARIANTS[member])


def _alignment_picture(cfg: Cfg, scans: list, shifts, path) -> None:
    """One row per TRAIN patient, one column per slice level, brain mask outlined: the levels of a column should look
    alike, and the outline should follow the brain. Black = the scan does not reach that level."""
    bands = cfg.atrophy.bands
    levels = np.linspace(bands[0], bands[-1] - 1, 5).round().astype(int)
    pick = np.unique(np.linspace(0, len(scans) - 1, min(int(cfg.atrophy.qc_patients), len(scans))).round().astype(int))
    rows = []
    for i in pick:
        scan, cells, shape = scans[i], {}, None
        for rel, level in zip(scan["paths"], scan["slices"] + shifts[i]):
            if level in levels:
                gray = read_gray(cfg.path("data_root") / rel)
                contours, _ = cv2.findContours(brain_mask(gray, scan["wm"], cfg.brain).astype(np.uint8),
                                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                cv2.drawContours(color, contours, -1, (0, 0, 255), max(1, min(gray.shape) // 120))
                cells[int(level)], shape = color, color.shape
        if shape is not None:
            rows.append(np.hstack([cells.get(int(v), np.zeros(shape, np.uint8)) for v in levels]))
    if rows:
        width = max(r.shape[1] for r in rows)
        rows = [cv2.copyMakeBorder(r, 0, 2, 0, width - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
        path.write_bytes(cv2.imencode(".png", np.vstack(rows))[1].tobytes())


def _fit_template(cfg: Cfg, prepared: Prepared, run_dir) -> tuple[Template | None, dict]:
    scans = scan_measures(cfg, prepared, TRAIN)
    template, info = (None, {"align": False})
    if cfg.atrophy.align:
        template, info = fit_template(scans, cfg.atrophy)
    shifts = scan_shifts(scans, template)
    pd.DataFrame({"bag_id": [s["bag_id"] for s in scans], "patient_id": [s["patient_id"] for s in scans],
                  "shift": shifts}).to_csv(run_dir / "train_shifts.csv", index=False)
    first = {s["bag_id"] for s in one_scan_each(scans)}
    keep = [i for i, s in enumerate(scans) if s["bag_id"] in first]
    _alignment_picture(cfg, [scans[i] for i in keep], shifts[keep], run_dir / "alignment_check.png")
    return template, info


def save_probe(path, probes: dict, template: Template | None, fusion: Fusion | None) -> None:
    arrays = {}
    for member, probe in probes.items():
        arrays.update(probe.arrays(f"{member}/"))
    if template is not None:
        arrays.update({"template/levels": template.levels, "template/mean": template.mean,
                       "template/used": template.used, "template/max_shift": np.asarray(template.max_shift),
                       "template/min_overlap": np.asarray(template.min_overlap)})
    if fusion is not None:
        arrays.update({"fusion/slopes": fusion.slopes, "fusion/intercepts": fusion.intercepts,
                       "fusion/w": np.asarray(fusion.w)})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def load_probe(path, members: list[str]) -> tuple[dict, Template | None, Fusion | None]:
    with np.load(path, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    probes = {m: LinearProbe.from_arrays(z, f"{m}/") for m in members}
    template = None
    if "template/mean" in z:
        template = Template(z["template/levels"], z["template/mean"], z["template/used"],
                            int(z["template/max_shift"]), int(z["template/min_overlap"]))
    fusion = None
    if "fusion/w" in z:
        fusion = Fusion(z["fusion/slopes"], z["fusion/intercepts"], float(z["fusion/w"]))
    return probes, template, fusion


def predict_patients(cfg: Cfg, prepared: Prepared, split: str, device, model: str, probes, template, fusion):
    """(patient_ids, P(positive class), label_idx) for every patient of `split`."""
    ids, y, decisions = None, None, []
    for member in _members(cfg, model):
        m_ids, X, m_y = _matrix(cfg, prepared, split, device, member, template)
        if ids is not None and list(ids) != list(m_ids):
            raise RuntimeError(f"{member}: patients differ from the other fusion member")
        ids, y = m_ids, m_y
        decisions.append(probes[member].decision(X))
    return ids, sigmoid(decisions[0] if fusion is None else fusion.decision(*decisions)), y


def train_probe(cfg: Cfg, log=print):
    seed_everything(cfg.seed, cfg.train.deterministic)
    device = resolve_device(cfg.train.device)
    classes, model = list(cfg.data.classes), cfg.model.name
    if len(classes) != 2:
        raise ConfigError(f"{model} is a 2-class model, data.classes has {len(classes)}: add configs/age60.yaml "
                          "(or configs/binary.yaml) after the base configuration")
    pos = positive_index(cfg)
    name = run_name(cfg)
    run_dir = cfg.path("output_dir") / "runs" / name
    save_resolved(cfg, run_dir / "config.yaml")
    prepared = load_prepared(cfg)
    members = _members(cfg, model)
    report, template, probes, oof, ref = {}, None, {}, [], None
    for member in members:
        if member == ATROPHY:
            template, report["alignment"] = _fit_template(cfg, prepared, run_dir)
            log(f"[{name}] slice alignment {report['alignment']}")
        ids, X, label = _matrix(cfg, prepared, TRAIN, device, member, template)
        if ref is not None and ref != list(ids):
            raise RuntimeError(f"{member}: TRAIN patients differ from the other fusion member")
        ref, y = list(ids), (label == pos).astype(int)
        section = cfg.atrophy if member == ATROPHY else cfg.frozen
        probes[member], member_oof, rep = fit_probe(X, y, section.C, cfg.frozen.inner_folds, cfg.seed,
                                                    n_pca=int(cfg.atrophy.pca) if member == ATROPHY else 0)
        oof.append(member_oof)
        rep["train_oof_auc"] = float(roc_auc_score(y, member_oof))
        if member == ATROPHY:
            rep["feature_names"] = band_feature_names(cfg.atrophy.bands)
            rep["missing_share"] = float(np.isnan(X).mean())
        report[member] = rep
        log(f"[{name}] {member}: {rep['n_train']} TRAIN patients x {rep['n_features']} features, C={rep['C']:g}, "
            f"out-of-fold TRAIN AUC={rep['train_oof_auc']:.3f}")
    fusion = None
    if model == FUSION:
        f = cfg.fusion
        fusion, report["fusion"] = fit_fusion(oof[0], oof[1], y, f.weight_range, f.weight_steps)
        log(f"[{name}] w({members[0]})={fusion.w:.2f}, slopes {np.round(fusion.slopes, 3).tolist()}")
    _, p_val, y_val = predict_patients(cfg, prepared, VAL, device, model, probes, template, fusion)
    two = len(np.unique(y_val)) == 2
    report["val_auc"] = float(roc_auc_score(y_val == pos, p_val)) if two else float("nan")
    path = cfg.path("weights_dir") / f"{name}.npz"
    save_probe(path, probes, template, fusion)
    write_json(run_dir / "probe.json", report)
    meta = {"run": name, "kind": "probe", "model": model, "members": members, "classes": classes,
            "positive_class": cfg.data.positive_class, "label_scheme": cfg.data.label_scheme, "seed": cfg.seed,
            "split_md5": prepared.split_md5, "manifest_md5": prepared.manifest_md5,
            "preprocessing_hash": section_hash(cfg, "preprocessing"), "use_clahe": bool(cfg.preprocessing.use_clahe),
            "report": report, "env": environment(),
            "created": datetime.datetime.now().isoformat(timespec="seconds"), "checkpoint": path.name,
            "config": cfg.to_dict()}
    write_json(path.with_suffix(".meta.json"), meta)
    log(f"[{name}] val AUC={report['val_auc']:.3f} (not used to choose anything); saved {path}")
    return path
