"""Final, patient-level comparison of every trained run on the SAME test patients.

    python -m pipeline evaluate --config configs/oasis1.yaml

For each run (weights_dir/*.meta.json, or evaluation.runs): predictions on VALIDATION patients (to choose the
threshold), then, inside open_test(), on TEST patients. Fairness checks (assertions):
  - every run was trained on the current split file (same md5);
  - every run evaluates the same slices (same evaluation-manifest md5);
  - the test patients are the same, in the same order, for every run;
  - one metric function, one threshold rule, one bootstrap seed for all.
Outputs in output_dir/evaluation/: comparison.csv / .json / .md and per-run patient predictions.

With 3+ ordered classes (data.classes, e.g. CDR 0 / 0.5 / >= 1) no threshold is chosen: the decision is the most
probable class and the metrics are those of pipeline.evaluation.multiclass (balanced accuracy, weighted kappa,
cumulative AUCs, age-only reference). The predictions then hold y_true = class index and p_0..p_{K-1}.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from pipeline.config import Cfg, positive_index, with_sections
from pipeline.constants import TEST, VAL
from pipeline.data.datasets import BagDataset
from pipeline.data.guard import open_test
from pipeline.data.prepare import Prepared, eval_manifest, load_prepared
from pipeline.evaluation import multiclass as mc
from pipeline.evaluation.patient_eval import (age_only_baseline, aggregate_bags, binary_metrics, bootstrap_ci,
                                              choose_threshold, holm, paired_auc_difference, residual_age_check)
from pipeline.utils import amp_enabled, frame_md5, read_json, resolve_device, write_json


class FairnessError(RuntimeError):
    pass


def _require(ok: bool, message: str) -> None:
    """Explicit check (not `assert`, which `python -O` removes)."""
    if not ok:
        raise FairnessError(message)


def discover_runs(cfg: Cfg) -> list[dict]:
    wdir = cfg.path("weights_dir")
    names = list(cfg.evaluation.runs) or sorted(p.name[: -len(".meta.json")] for p in wdir.glob("*.meta.json"))
    if not names:
        raise FileNotFoundError(f"no trained run in {wdir}")
    return [read_json(wdir / f"{n}.meta.json") for n in names]


def run_manifest(prepared: Prepared, run_cfg: Cfg):
    man = eval_manifest(prepared.slices, run_cfg.bags.eval_slices)
    return man, frame_md5(man[["bag_id", "slice", "path", "split"]])


def predict_run(meta: dict, cfg: Cfg, prepared: Prepared, split: str, device) -> pd.DataFrame:
    """One row per patient of `split`: patient_id, y_true (1 = positive class), p_pos; with 3+ classes:
    patient_id, y_true (class index), p_0..p_{K-1}."""
    run_cfg = with_sections(cfg, meta["config"])
    manifest, md5 = run_manifest(prepared, run_cfg)
    _require(md5 == meta["manifest_md5"], f"{meta['run']}: evaluation slices differ from those used at training")
    classes = list(run_cfg.data.classes)
    k = len(classes)
    pos = positive_index(run_cfg)
    if meta["kind"] == "xgb":
        import xgboost as xgb
        from pipeline.training.train_xgb import patient_features, predict_booster
        booster = xgb.Booster()
        booster.load_model(str(cfg.path("weights_dir") / meta["checkpoint"]))
        ids, X, y = patient_features(run_cfg, Prepared(prepared.slices, prepared.split, prepared.split_md5,
                                                       manifest, md5, prepared.leakage_report), split, device)
        P = predict_booster(booster, X, k)
        if k > 2:
            return pd.DataFrame({"patient_id": ids, "y_true": y, **{f"p_{i}": P[:, i] for i in range(k)}})
        return pd.DataFrame({"patient_id": ids, "y_true": (y == pos).astype(int), "p_pos": P[:, pos]})
    if meta["kind"] == "probe":
        from pipeline.training.train_probe import load_probe, predict_patients
        probes, template, fusion = load_probe(cfg.path("weights_dir") / meta["checkpoint"], meta["members"])
        ids, p, y = predict_patients(run_cfg, Prepared(prepared.slices, prepared.split, prepared.split_md5, manifest,
                                                       md5, prepared.leakage_report), split, device, meta["model"],
                                     probes, template, fusion)
        return pd.DataFrame({"patient_id": ids, "y_true": (y == pos).astype(int), "p_pos": p})
    from pipeline.models.factory import load_mil_checkpoint
    from pipeline.training.engine import make_loader, predict_bags
    model, _, run_cfg = load_mil_checkpoint(cfg.path("weights_dir") / meta["checkpoint"], cfg, device)
    ds = BagDataset(run_cfg, split, train=False, manifest=manifest)
    loader = make_loader(ds, run_cfg.train.batch_bags, False, run_cfg)
    bags = predict_bags(model, loader, device, amp_enabled(run_cfg.train.amp, device), len(classes), pos)
    pat = aggregate_bags(bags)
    if k > 2:
        return pat[["patient_id", "label_idx"] + mc.prob_columns(k)].rename(columns={"label_idx": "y_true"})
    return pat[["patient_id", "y_true", "p_pos"]]


def _check_same_patients(test_preds: dict, manifests: dict) -> list:
    """fairness: same slices, same patients in the same order, same labels. Returns the patient order."""
    _require(len(set(manifests.values())) == 1, f"runs evaluated different slices: {manifests}")
    ref_name = next(iter(test_preds))
    ref = test_preds[ref_name]["patient_id"].tolist()
    for name, df in test_preds.items():
        _require(df["patient_id"].tolist() == ref, f"{name}: test patients differ from {ref_name}")
        _require(bool((df["y_true"].to_numpy() == test_preds[ref_name]["y_true"].to_numpy()).all()),
                 f"{name}: test labels differ from {ref_name}")
    return ref


def evaluate_runs(cfg: Cfg, log=print) -> dict:
    if len(cfg.data.classes) > 2:
        return evaluate_runs_multiclass(cfg, log)
    device = resolve_device(cfg.train.device)
    prepared = load_prepared(cfg)
    runs = discover_runs(cfg)
    out_dir = cfg.path("output_dir") / "evaluation"
    e = cfg.evaluation
    results, test_preds, manifests = {}, {}, {}
    for meta in runs:
        name = meta["run"]
        _check_run(meta, cfg, prepared)
        manifests[name] = meta["manifest_md5"]
        val = predict_run(meta, cfg, prepared, VAL, device)
        with open_test("final evaluation"):
            test = predict_run(meta, cfg, prepared, TEST, device)
        thr = choose_threshold(val["y_true"], val["p_pos"], e.threshold, e.fixed_threshold)
        res = {"run": name, "model": meta["model"], "use_clahe": meta.get("use_clahe"), "seed": meta["seed"],
               "threshold_from_val": thr, "val": binary_metrics(val["y_true"], val["p_pos"], thr),
               "test": binary_metrics(test["y_true"], test["p_pos"], thr),
               "test_ci95": bootstrap_ci(test["y_true"], test["p_pos"], thr, e.bootstrap, cfg.seed)}
        ages = prepared.split.set_index("patient_id")["age"]
        if ages.notna().any():
            res["residual_age_test"] = residual_age_check(test, ages)
        results[name] = res
        test_preds[name] = test
        pred_dir = out_dir / "predictions"
        pred_dir.mkdir(parents=True, exist_ok=True)
        for split_name, df in ((VAL, val), (TEST, test)):
            df.assign(threshold=thr).to_csv(pred_dir / f"{name}_{split_name}.csv", index=False)
        log(f"[{name}] test AUC={res['test']['roc_auc']:.3f} bal.acc={res['test']['balanced_accuracy']:.3f} "
            f"sens={res['test']['sensitivity']:.3f} spec={res['test']['specificity']:.3f} (threshold {thr:.3f})")

    ref = _check_same_patients(test_preds, manifests)
    ref_name = next(iter(test_preds))

    pairs = []
    y = test_preds[ref_name]["y_true"].to_numpy()
    if len(np.unique(y)) == 2:
        for a, b in itertools.combinations(test_preds, 2):
            d = paired_auc_difference(y, test_preds[a]["p_pos"], test_preds[b]["p_pos"], e.bootstrap, cfg.seed)
            pairs.append({"a": a, "b": b, **d})
        for row, p in zip(pairs, holm([r["p_value"] for r in pairs])):
            row["p_holm"] = float(p)

    baseline = None
    pos_idx = list(cfg.data.classes).index(cfg.data.positive_class)
    age_pred = age_only_baseline(prepared.split, pos_idx)
    if age_pred is not None:
        v, t = age_pred[age_pred["split"] == VAL], age_pred[age_pred["split"] == TEST]
        thr = choose_threshold(v["y_true"], v["p_pos"], e.threshold, e.fixed_threshold)
        t = t.set_index("patient_id").loc[ref].reset_index()
        baseline = {"run": "age_only (reference)", "threshold_from_val": thr,
                    "test": binary_metrics(t["y_true"], t["p_pos"], thr),
                    "test_ci95": bootstrap_ci(t["y_true"], t["p_pos"], thr, e.bootstrap, cfg.seed)}

    summary = {"split_md5": prepared.split_md5, "manifest_md5": next(iter(manifests.values())),
               "n_test_patients": len(ref), "runs": results, "pairwise_auc": pairs, "age_only_baseline": baseline}
    write_json(out_dir / "comparison.json", summary)
    table = _table(results, baseline)
    table.to_csv(out_dir / "comparison.csv", index=False)
    (out_dir / "comparison.md").write_text(_markdown(table, pairs), encoding="utf-8")
    log(f"saved {out_dir / 'comparison.csv'}")
    return summary


def _check_run(meta: dict, cfg: Cfg, prepared: Prepared) -> None:
    name = meta["run"]
    _require(meta["split_md5"] == prepared.split_md5,
             f"{name} was trained on split {meta['split_md5']}, the current split is {prepared.split_md5}")
    _require(list(meta["classes"]) == list(cfg.data.classes),
             f"{name} was trained for classes {meta['classes']}, the config has {list(cfg.data.classes)}")


def evaluate_runs_multiclass(cfg: Cfg, log=print) -> dict:
    """3+ ordered classes: argmax decisions, multiclass.summarize on the test patients (age-only reference)."""
    classes = list(cfg.data.classes)
    k = len(classes)
    device = resolve_device(cfg.train.device)
    prepared = load_prepared(cfg)
    runs = discover_runs(cfg)
    out_dir = cfg.path("output_dir") / "evaluation"
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    e = cfg.evaluation
    test_preds, manifests, val_metrics, info = {}, {}, {}, {}
    for meta in runs:
        name = meta["run"]
        _check_run(meta, cfg, prepared)
        manifests[name] = meta["manifest_md5"]
        val = predict_run(meta, cfg, prepared, VAL, device)
        with open_test("final evaluation"):
            test = predict_run(meta, cfg, prepared, TEST, device)
        val_metrics[name] = mc.metrics(val["y_true"], mc.probs_of(val, k))
        info[name] = {"model": meta["model"], "use_clahe": meta.get("use_clahe"), "seed": meta["seed"],
                      "head": meta.get("head")}
        test_preds[name] = test
        for split_name, df in ((VAL, val), (TEST, test)):
            df.to_csv(pred_dir / f"{name}_{split_name}.csv", index=False)
    ref = _check_same_patients(test_preds, manifests)

    split = prepared.split.set_index("patient_id")
    y = split.loc[ref, "label_idx"].to_numpy(int)
    _require(bool((next(iter(test_preds.values()))["y_true"].to_numpy() == y).all()),
             "test labels differ from the split file")
    probs = {n: mc.probs_of(df, k) for n, df in test_preds.items()}
    reference = None
    age_pred = mc.age_only_probs(prepared.split, k)
    if age_pred is not None:
        reference = mc.AGE_ONLY
        probs[reference] = mc.probs_of(age_pred.set_index("patient_id").loc[ref], k)
    age = split.loc[ref, "age"].to_numpy(float) if split["age"].notna().all() else None
    bins = split.loc[ref, "age_bin"].astype(str).to_numpy() if age is not None else None
    summary = mc.summarize(y, probs, age, bins, e.bootstrap, cfg.seed, reference)
    for n in test_preds:
        summary["runs"][n].update(info[n], val=val_metrics[n])
    summary.update({"split_md5": prepared.split_md5, "manifest_md5": next(iter(manifests.values())),
                    "n_test_patients": len(ref), "classes": classes, "label_scheme": cfg.data.label_scheme,
                    "decision": "argmax", "models": list(test_preds), "reference": reference})
    write_json(out_dir / "comparison.json", summary)
    mc.table(summary, classes).to_csv(out_dir / "comparison.csv", index=False)
    (out_dir / "comparison.md").write_text(mc.markdown(summary, classes, "Patient-level test results"),
                                           encoding="utf-8")
    for n, d in summary["runs"].items():
        m = d["metrics"]
        log(f"[{n}] test bal.acc={m['balanced_accuracy']:.3f} QWK={m['qwk']:.3f} AUC(any)={m['auc_any']:.3f} "
            f"recall per class={[round(v, 2) for v in m['recall_per_class']]}")
    log(f"saved {out_dir / 'comparison.csv'}")
    return summary


def _table(results: dict, baseline) -> pd.DataFrame:
    rows = []
    for res in list(results.values()) + ([baseline] if baseline else []):
        t, ci = res["test"], res.get("test_ci95", {})
        row = {"run": res["run"], "threshold": round(res["threshold_from_val"], 4)}
        for k in ("roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "f1", "sensitivity", "specificity", "mcc"):
            row[k] = round(t[k], 4) if np.isfinite(t[k]) else None
            if k in ci:
                row[f"{k}_ci95"] = f"[{ci[k][0]:.3f}, {ci[k][1]:.3f}]"
        row["n_test"] = t["n"]
        rows.append(row)
    return pd.DataFrame(rows)


def _markdown(table: pd.DataFrame, pairs: list) -> str:
    cols = ["run", "roc_auc", "roc_auc_ci95", "balanced_accuracy", "sensitivity", "specificity", "f1", "mcc",
            "threshold", "n_test"]
    cols = [c for c in cols if c in table.columns]
    lines = ["# Patient-level test results", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in table.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(r[c]) else str(r[c]) for c in cols) + " |")
    if pairs:
        lines += ["", "## Paired bootstrap of the AUC difference (Holm-adjusted)", "",
                  "| a | b | delta AUC | 95% CI | p (Holm) |", "|---|---|---|---|---|"]
        for p in pairs:
            lines.append(f"| {p['a']} | {p['b']} | {p['delta_auc']:+.3f} | [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] "
                         f"| {p['p_holm']:.3f} |")
    return "\n".join(lines) + "\n"
