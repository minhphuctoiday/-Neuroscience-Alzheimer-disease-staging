"""Export Grad-CAM / Grad-CAM++ heatmaps of the trained MIL models.

    python -m pipeline gradcam --config configs/oasis1.yaml

For explain.n_patients patients (balanced over the true classes, chosen with `seed`) of explain.split: their first
evaluation bag, maps for the PREDICTED class at explain.target_layer, the top-k slices (by attention weight for the
attention models, by map mass for mean pooling) drawn on the ORIGINAL slice (crop / pad / resize undone), plus the
attention profile over the slices. Also saved: raw maps (npz) and, for attention models, the rank agreement between
attention and map mass (Spearman). Heatmaps show where the method ESTIMATES the model looks; they are not lesions.
"""
from __future__ import annotations

import contextlib

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from pipeline.config import Cfg
from pipeline.constants import TEST
from pipeline.data.datasets import BagDataset
from pipeline.data.guard import open_test
from pipeline.data.prepare import load_prepared
from pipeline.evaluation.compare import discover_runs, run_manifest
from pipeline.explainability.gradcam_mil import bag_cams, cam_mass, normalise, overlay, upsample_to
from pipeline.utils import resolve_device, write_json


def _pick_patients(ds: BagDataset, n: int, seed: int) -> list:
    """Index of the first bag of n patients, balanced over the labels, deterministic."""
    first = {}
    for i, item in enumerate(ds.items):
        first.setdefault(item["patient_id"], (i, item["label"]))
    by_label = {}
    for pid in sorted(first):
        by_label.setdefault(first[pid][1], []).append(first[pid][0])
    rng = np.random.default_rng(seed)
    per = max(1, n // max(len(by_label), 1))
    picked = []
    for label in sorted(by_label):
        idx = by_label[label]
        picked += sorted(rng.choice(idx, size=min(per, len(idx)), replace=False).tolist())
    return picked[:n] if n else picked


def _figure(path, item, res, top, classes, methods, run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    has_att = res["attention"] is not None
    rows = len(top) + (1 if has_att else 0)
    fig, axes = plt.subplots(rows, 1 + len(methods), figsize=(3.0 * (1 + len(methods)), 3.0 * rows), squeeze=False)
    size = item["images"].shape[-1]
    for r, j in enumerate(top):
        gray, geo = item["gray"][j], item["geometry"][j]
        axes[r, 0].imshow(gray, cmap="gray")
        title = f"slice {item['slices'][j]}"
        if has_att:
            title += f"  attention {res['attention'][j]:.3f}"
        axes[r, 0].set_title(title, fontsize=8)
        for k, m in enumerate(methods, start=1):
            heat = normalise(geo.to_original(upsample_to(res["maps"][m][j], size)))
            axes[r, k].imshow(overlay(gray, heat))
            axes[r, k].set_title(f"{m} -> {classes[res['class']]}", fontsize=8)
    if has_att:
        ax = axes[-1, 0]
        for a in axes[-1, 1:]:
            a.remove()
        ax.bar(range(len(res["attention"])), res["attention"])
        ax.set_title("attention over the bag's slices", fontsize=8)
        ax.set_xlabel("slice position in bag")
    for a in axes.flat:
        if a.get_title() and "attention over" not in a.get_title():
            a.axis("off")
    fig.suptitle(f"{run} | {item['patient_id']} | true {classes[item['label']]} | "
                 f"p = {np.round(res['probs'], 3).tolist()}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_gradcam(cfg: Cfg, log=print) -> list:
    from pipeline.models.factory import load_mil_checkpoint
    device = resolve_device(cfg.train.device)
    prepared = load_prepared(cfg)
    e = cfg.explain
    methods = list(e.methods)
    rows = []
    ctx = open_test("heatmap export") if e.split == TEST else contextlib.nullcontext()
    with ctx:
        for meta in discover_runs(cfg):
            if meta["kind"] != "mil":
                continue
            model, _, run_cfg = load_mil_checkpoint(cfg.path("weights_dir") / meta["checkpoint"], cfg, device)
            manifest, _ = run_manifest(prepared, run_cfg)
            ds = BagDataset(run_cfg, e.split, train=False, manifest=manifest, return_raw=True)
            classes = list(run_cfg.data.classes)
            out_dir = cfg.path("output_dir") / "gradcam" / meta["run"]
            out_dir.mkdir(parents=True, exist_ok=True)
            for i in _pick_patients(ds, e.n_patients, cfg.seed):
                item = ds[i]
                res = bag_cams(model, item["images"], None, e.target_layer)
                mass = cam_mass(res["maps"]["Grad-CAM++"])
                score = res["attention"] if res["attention"] is not None else mass
                top = np.argsort(-score, kind="stable")[: e.top_k_slices].tolist()
                pid = item["patient_id"]
                _figure(out_dir / f"{pid}.png", item, res, top, classes, methods, meta["run"])
                np.savez_compressed(out_dir / f"{pid}.npz", slices=np.array(item["slices"]),
                                    attention=res["attention"] if res["attention"] is not None else np.array([]),
                                    probs=res["probs"], **{m: res["maps"][m] for m in methods})
                rho = (float(spearmanr(res["attention"], mass)[0])
                       if res["attention"] is not None and len(mass) > 2 and np.ptp(mass) > 0 else None)
                rows.append({"run": meta["run"], "patient_id": pid, "true": classes[item["label"]],
                             "predicted": classes[res["class"]], "p_predicted": float(res["probs"][res["class"]]),
                             "map_size": "x".join(map(str, res["maps"]["Grad-CAM"].shape[1:])),
                             "top_slices": " ".join(str(item["slices"][j]) for j in top),
                             "spearman_attention_vs_cam_mass": rho})
            log(f"[{meta['run']}] heatmaps -> {out_dir}")
    summary_dir = cfg.path("output_dir") / "gradcam"
    pd.DataFrame(rows).to_csv(summary_dir / "summary.csv", index=False)
    write_json(summary_dir / "summary.json", rows)
    return rows
