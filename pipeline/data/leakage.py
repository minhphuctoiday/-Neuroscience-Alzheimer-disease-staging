"""Anti-leakage audit of the current split: `python -m pipeline check-leakage --config configs/oasis1.yaml`.

  A1  train / val / test patient sets disjoint and complete              (split.assert_no_leakage, raises)
  A2  every slice, and every slice of the evaluation manifest, carries its patient's split          (raises)
  A3  no identical image file (md5) in two different splits; blank slices (no tissue) are reported apart because
      identical empty frames say nothing about a person                                             (raises)
  A4  identity probe: does a val/test patient look like the SAME PERSON as a train patient? Each patient becomes one
      vector (leakage.probe_slices evenly spaced slices of a scan, padded to a square, downsampled to probe_size,
      z-scored). Reference = correlation between two scans of the same person (patients with >= 2 scans); a val/test
      patient whose nearest train patient is at least as close as the 5th percentile of that same-person
      distribution is flagged                                        (leakage.probe_action: warn | error)
      Also reported: accuracy / AUC of copying the label of the nearest train patient (a raw-pixel 1-NN classifier);
      it is a reference for how much raw similarity carries the label, not a leakage test by itself.
  A5  every trained run in weights_dir was trained on this split file (md5)               (reported, see evaluate)
  A6  the test guard refuses a test dataset outside open_test()                                     (raises)
Writes output_dir/data/leakage_report.json.
"""
from __future__ import annotations

import hashlib

import cv2
import numpy as np
import pandas as pd

from pipeline.config import Cfg
from pipeline.constants import SPLITS, TEST, TRAIN
from pipeline.data.guard import LeakageError, check_split_access, open_test
from pipeline.data.prepare import load_prepared
from pipeline.preprocessing.transforms import read_gray
from pipeline.utils import read_json, write_json


def probe_vector(gray: np.ndarray, size: int) -> np.ndarray:
    """Slice -> zero-padded square -> size x size (area interpolation) -> flattened float32."""
    h, w = gray.shape
    side = max(h, w)
    canvas = np.zeros((side, side), np.uint8)
    canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = gray
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA).astype("float32").ravel()


def _zscore(v: np.ndarray) -> np.ndarray:
    v = v - v.mean(axis=-1, keepdims=True)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 0, n, 1.0)


def scan_vectors(root, slices: pd.DataFrame, k: int, size: int) -> dict:
    """{(patient, session, scan): vector} from k evenly spaced slices of each scan (same relative positions)."""
    out = {}
    for key, g in slices.groupby(["patient_id", "session", "scan"], sort=True):
        g = g.sort_values("slice")
        pick = np.unique(np.round(np.linspace(0, len(g) - 1, min(k, len(g))))).astype(int)
        if len(pick) < k:  # very short scan: repeat the last slice so every vector has the same length
            pick = np.concatenate([pick, np.full(k - len(pick), pick[-1])])
        vec = np.concatenate([probe_vector(read_gray(root / p), size) for p in g["path"].iloc[pick]])
        out[key] = vec
    return out


def identity_probe(root, slices: pd.DataFrame, k: int, size: int) -> dict:
    """Same-person reference vs nearest-train-patient similarity for every val / test patient."""
    keys = slices[["patient_id", "session", "scan"]].drop_duplicates().sort_values(["patient_id", "session", "scan"])
    first = keys.groupby("patient_id").head(1)
    second = keys.groupby("patient_id").nth(1)  # second scan of patients that have one (same-person reference)
    sel = slices.merge(pd.concat([first, second]), on=["patient_id", "session", "scan"])
    vecs = scan_vectors(root, sel, k, size)

    per_patient = slices.drop_duplicates("patient_id").set_index("patient_id")
    first_key = {r[0]: tuple(r) for r in first.itertuples(index=False)}
    pids = np.array(sorted(first_key))
    P = _zscore(np.stack([vecs[first_key[pid]] for pid in pids]))
    split_of = per_patient.loc[pids, "split"].to_numpy()
    label = per_patient["label_idx"]

    same = np.array([float(_zscore(vecs[first_key[r[0]]]) @ _zscore(vecs[tuple(r)]))
                     for r in second.itertuples(index=False)])

    tr = split_of == TRAIN
    sim = P @ P[tr].T  # (all patients, train patients)
    rows = []
    train_ids, train_lab = pids[tr], label.loc[pids[tr]].to_numpy()
    for i, pid in enumerate(pids):
        if split_of[i] == TRAIN:
            continue
        j = int(np.argmax(sim[i]))
        rows.append({"patient_id": pid, "split": split_of[i], "nearest_train": train_ids[j],
                     "corr": float(sim[i, j]), "label": int(label.loc[pid]), "nearest_label": int(train_lab[j])})
    nn = pd.DataFrame(rows)
    between_train = (P[tr] @ P[tr].T)[np.triu_indices(int(tr.sum()), 1)]
    thr = float(np.quantile(same, 0.05)) if len(same) >= 5 else None
    flagged = nn[nn["corr"] >= thr] if thr is not None else nn.iloc[:0]
    out = {"probe_slices": k, "probe_size": size,
           "same_person_corr": _quant(same), "train_vs_train_corr": _quant(between_train),
           "nearest_train_corr": {s: _quant(nn.loc[nn["split"] == s, "corr"].to_numpy()) for s in SPLITS if s != TRAIN},
           "threshold_same_person_p05": thr,
           "flagged": flagged.to_dict("records")}
    if thr is None:
        out["note"] = "fewer than 5 patients with 2 scans: no same-person reference, nothing flagged"
    from sklearn.metrics import balanced_accuracy_score
    for s in SPLITS:
        if s == TRAIN:
            continue
        part = nn[nn["split"] == s]
        if len(part) and part["label"].nunique() >= 2:     # any number of classes; chance = 1 / n_classes
            out[f"copy_nearest_label_{s}"] = {
                "accuracy": float((part["label"] == part["nearest_label"]).mean()),
                "balanced_accuracy": float(balanced_accuracy_score(part["label"], part["nearest_label"]))}
    return out


def _quant(x) -> dict:
    x = np.asarray(x, float)
    if x.size == 0:
        return {"n": 0}
    q = np.quantile(x, [0, 0.05, 0.5, 0.95, 1])
    return {"n": int(x.size), "min": float(q[0]), "p05": float(q[1]), "median": float(q[2]), "p95": float(q[3]),
            "max": float(q[4])}


def md5_across_splits(root, slices: pd.DataFrame, blank_threshold: float) -> dict:
    d = slices[["path", "patient_id", "split"]].copy()
    d["md5"] = [hashlib.md5((root / p).read_bytes()).hexdigest() for p in d["path"]]
    n_split = d.groupby("md5")["split"].nunique()
    shared = d[d["md5"].isin(n_split.index[n_split > 1])]
    blank, real = [], []
    for md5, g in shared.groupby("md5"):
        empty = not (read_gray(root / g["path"].iloc[0]) > blank_threshold).any()
        entry = {"md5": md5, "splits": sorted(g["split"].unique()), "files": sorted(g["path"].tolist())[:6]}
        (blank if empty else real).append(entry)
    return {"images": int(len(d)), "groups_shared_between_splits": len(blank) + len(real),
            "blank_groups": len(blank), "tissue_groups": real[:50], "n_tissue_groups": len(real)}


def run_leakage_checks(cfg: Cfg, log=print) -> dict:
    root = cfg.path("data_root")
    lk = cfg.leakage
    with open_test("leakage audit"):
        prepared = load_prepared(cfg)  # A1, A2 (raise on failure)
        report = {"split_file": str(cfg.path("split_csv")), "split_md5": prepared.split_md5,
                  "A1_A2": prepared.leakage_report}
        man_split = prepared.manifest["patient_id"].map(prepared.split.set_index("patient_id")["split"])
        if not (man_split == prepared.manifest["split"]).all():
            raise LeakageError("A2 violated: an evaluation-manifest slice does not carry its patient's split")
        report["A2_manifest"] = True
        a3 = md5_across_splits(root, prepared.slices, cfg.audit.foreground_threshold)
        report["A3_md5"] = a3
        if a3["n_tissue_groups"]:
            raise LeakageError(f"A3 violated: {a3['n_tissue_groups']} identical images (with tissue) are in "
                               f"different splits, e.g. {a3['tissue_groups'][:3]}")
        a4 = identity_probe(root, prepared.slices, int(lk.probe_slices), int(lk.probe_size))
        report["A4_identity_probe"] = a4
    try:
        check_split_access(TEST)
        raise LeakageError("A6 violated: the test guard let a test dataset be built outside open_test()")
    except LeakageError as e:
        if "A6 violated" in str(e):
            raise
        report["A6_guard"] = True
    runs = []
    for p in sorted(cfg.path("weights_dir").glob("*.meta.json")):
        m = read_json(p)
        runs.append({"run": m.get("run"), "same_split": m.get("split_md5") == prepared.split_md5})
    report["A5_runs"] = runs
    write_json(cfg.path("output_dir") / "data" / "leakage_report.json", report)

    n_flag = len(a4["flagged"])
    log(f"A1/A2 ok: patients {report['A1_A2']['patients']}, slices {report['A1_A2']['slices']}")
    log(f"A3 ok: {a3['groups_shared_between_splits']} identical-file groups across splits, all blank "
        f"({a3['blank_groups']})" if a3["groups_shared_between_splits"] else "A3 ok: no identical file across splits")
    log(f"A4 same-person corr {a4['same_person_corr']}; nearest-train corr {a4['nearest_train_corr']}; "
        f"flagged {n_flag}")
    bad_runs = [r["run"] for r in runs if not r["same_split"]]
    if bad_runs:
        log(f"A5 warning: runs trained on another split file: {bad_runs} (evaluate will refuse them)")
    if n_flag:
        msg = (f"A4: {n_flag} val/test patients are as close to a train patient as two scans of one person "
               f"(threshold {a4['threshold_same_person_p05']:.4f}): {a4['flagged'][:5]}")
        if lk.probe_action == "error":
            raise LeakageError(msg)
        log("WARNING " + msg)
    log(f"leakage report -> {cfg.path('output_dir') / 'data' / 'leakage_report.json'}")
    return report
