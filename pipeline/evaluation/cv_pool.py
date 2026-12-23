"""Pooled out-of-fold evaluation of a patient-level k-fold run.

    python -m pipeline cv-evaluate --config configs/oasis1.yaml

Why: one train/val/test split of 225 patients leaves a test set of 45 (16 with dementia), so every confidence
interval is wide and no model can be told apart from the age-only baseline. With k folds every patient is a TEST
patient exactly once (by a model that never saw them), so the pooled test set is the whole cohort.

Each fold is a run of its own (python -m pipeline cv): own split file, own weights, own `evaluate` output, with the
threshold chosen on that fold's VALIDATION patients only. This module only reads their predictions:

  integrity   the fold files describe one partition of the cohort (same cv_fold column), the test patients of the
              folds are disjoint and cover the cohort, every run was trained on its fold's split (md5), every fold
              has the same runs;
  pooled      ROC-AUC / PR-AUC of the pooled scores, threshold metrics from each patient's own fold threshold,
              95 % CIs by a bootstrap over patients stratified by class; per-fold AUCs shown next to the pooled one;
  vs. models  paired bootstrap of the AUC difference for every pair (age-only baseline included), Holm-corrected;
  vs. age     the age-only baseline (logistic regression on the fold's TRAIN patients) is scored the same way, plus
              - the score-vs-age Spearman inside each class,
              - an age-ADJUSTED AUC: patient pairs (one with, one without dementia) are compared only inside the same
                age bin (split.stratify_age_bins), so age alone cannot separate them (age-only gives ~0.5),
              - the AUC restricted to the age range where both classes exist.
These age analyses are fixed here, before any fold has been run; they are not tuned on the results.

With 3+ ordered classes there is no threshold: each patient's decision is its most probable class, and the pooled
statistics are those of pipeline.evaluation.multiclass (balanced accuracy, weighted kappa, cumulative / adjacent AUCs,
age-adjusted "any dementia" AUC, paired differences against the age-only reference), plus their per-fold values.

Outputs in paths.cv_summary_dir: cv_comparison.json / .csv / .md and predictions/<run>.csv (one row per patient,
with its fold).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from pipeline.config import Cfg, load_config
from pipeline.data.split import read_split
from pipeline.evaluation import multiclass as mc
from pipeline.evaluation.multiclass import AGE_ONLY
from pipeline.evaluation.patient_eval import (CI_KEYS, _strat_indices, age_only_baseline, binary_metrics,
                                              choose_threshold, holm, paired_auc_difference, residual_age_check)
from pipeline.utils import file_md5, read_json, write_json


class CVError(RuntimeError):
    pass


def _require(ok: bool, message: str) -> None:
    """Explicit check (not `assert`, which `python -O` removes)."""
    if not ok:
        raise CVError(message)


# ---------------------------------------------------------------------------------------------------- loading
def fold_configs(files, overrides=()) -> list[Cfg]:
    base = load_config(files, list(overrides) + ["split.method=kfold"])
    return [load_config(files, list(overrides) + ["split.method=kfold", f"split.fold={k}"])
            for k in range(base.split.n_folds)]


def comparison_path(cfg: Cfg):
    return cfg.path("output_dir") / "evaluation" / "comparison.json"


def load_fold(cfg: Cfg) -> dict:
    """Split table, md5 and the TEST predictions (with their val-chosen threshold) of every run of one fold."""
    k = cfg.split.fold
    _require(comparison_path(cfg).exists(),
             f"fold {k} is not evaluated yet ({comparison_path(cfg)}): run `python -m pipeline cv --folds {k}`")
    split_df = read_split(cfg.path("split_csv"))
    summary = read_json(comparison_path(cfg))
    _require(summary["split_md5"] == file_md5(cfg.path("split_csv")),
             f"fold {k}: the runs were evaluated on another split file than the current one")
    pred_dir = cfg.path("output_dir") / "evaluation" / "predictions"
    k_classes = len(cfg.data.classes)
    if k_classes > 2:
        _require(summary.get("classes") == list(cfg.data.classes),
                 f"fold {k}: evaluated for classes {summary.get('classes')}, the config has {list(cfg.data.classes)}")
        preds = {name: pd.read_csv(pred_dir / f"{name}_test.csv", dtype={"patient_id": str})
                 for name in summary["models"]}
        age = mc.age_only_probs(split_df, k_classes)
        if age is not None:
            preds[AGE_ONLY] = (age[age["split"] == "test"][["patient_id", "y_true"] + mc.prob_columns(k_classes)]
                               .reset_index(drop=True))
        return {"fold": k, "split": split_df, "preds": preds}
    pos = list(cfg.data.classes).index(cfg.data.positive_class)
    preds = {}
    for name, res in summary["runs"].items():
        df = pd.read_csv(pred_dir / f"{name}_test.csv", dtype={"patient_id": str})
        preds[name] = df.assign(threshold=float(res["threshold_from_val"]))
    age = age_only_baseline(split_df, pos)
    if age is not None:
        e = cfg.evaluation
        val, test = age[age["split"] == "val"], age[age["split"] == "test"]
        thr = choose_threshold(val["y_true"], val["p_pos"], e.threshold, e.fixed_threshold)
        preds[AGE_ONLY] = test[["patient_id", "y_true", "p_pos"]].assign(threshold=thr).reset_index(drop=True)
    return {"fold": k, "split": split_df, "preds": preds}


def pool_folds(folds: list[dict]) -> tuple[dict, pd.DataFrame]:
    """Integrity checks, then {run: one row per patient (patient_id, fold, y_true, p_pos, threshold, pred, age)}."""
    n = len(folds)
    ref = folds[0]["split"].sort_values("patient_id").reset_index(drop=True)
    for f in folds[1:]:
        cur = f["split"].sort_values("patient_id").reset_index(drop=True)
        _require(cur["patient_id"].equals(ref["patient_id"]) and cur["cv_fold"].equals(ref["cv_fold"]),
                 f"fold {f['fold']}: the split file does not describe the same partition as fold {folds[0]['fold']}")
    _require(sorted(ref["cv_fold"].unique()) == list(range(n)), f"cv_fold must be 0..{n - 1}, got "
             f"{sorted(ref['cv_fold'].unique())}: was the split made with split.n_folds={n}?")
    runs = [set(f["preds"]) for f in folds]
    _require(all(r == runs[0] for r in runs), f"folds do not have the same runs: {[sorted(r) for r in runs]}")
    pos = ref.set_index("patient_id")
    fold_of, label = pos["cv_fold"], pos["label_idx"]
    pooled, tests = {}, []
    for f in folds:
        test_ids = set(f["split"].loc[f["split"]["split"] == "test", "patient_id"])
        _require(test_ids == set(fold_of.index[fold_of == f["fold"]]),
                 f"fold {f['fold']}: its test patients are not the patients with cv_fold == {f['fold']}")
        tests.append(test_ids)
    for i, j in itertools.combinations(range(n), 2):
        both = tests[i] & tests[j]
        _require(not both, f"folds {folds[i]['fold']} and {folds[j]['fold']} share test patients: {sorted(both)[:5]}")
    _require(set().union(*tests) == set(ref["patient_id"]), "the test sets of the folds do not cover the cohort")
    for name in sorted(runs[0], key=lambda s: (s == AGE_ONLY, s)):
        parts = []
        for f in folds:
            d = f["preds"][name].copy()
            _require(set(d["patient_id"]) == set(f["split"].loc[f["split"]["split"] == "test", "patient_id"]),
                     f"fold {f['fold']}, {name}: predictions are not for exactly the test patients")
            parts.append(d.assign(fold=f["fold"]))
        df = pd.concat(parts, ignore_index=True).sort_values("patient_id").reset_index(drop=True)
        _require(df["patient_id"].is_unique, f"{name}: a patient is predicted in several folds")
        if "threshold" in df:     # 2 classes: y_true = 1 for the positive class, decision from the fold's threshold
            _require(set(df["y_true"]) <= {0, 1}, f"{name}: y_true must be 0/1")
            df["pred"] = (df["p_pos"] >= df["threshold"]).astype(int)
        else:                     # 3+ ordered classes: y_true = class index, decision = most probable class
            _require(bool((df["y_true"].to_numpy() == df["patient_id"].map(label).to_numpy()).all()),
                     f"{name}: y_true differs from the class index of the split file")
            df["pred"] = df[sorted((c for c in df if c.startswith("p_") and c[2:].isdigit()),
                                   key=lambda c: int(c[2:]))].to_numpy().argmax(1)
        df["age"] = df["patient_id"].map(pos["age"])
        pooled[name] = df
    first = next(iter(pooled.values()))
    for name, df in pooled.items():
        _require(df["patient_id"].tolist() == first["patient_id"].tolist(), f"{name}: patients differ from the others")
        _require(bool((df["y_true"].to_numpy() == first["y_true"].to_numpy()).all()), f"{name}: labels differ")
    return pooled, ref


# ---------------------------------------------------------------------------------------------------- statistics
def _metrics(y, p, pred) -> dict:
    """Threshold metrics from the patients' own decisions `pred`, AUCs from the scores `p`."""
    m = binary_metrics(y, pred.astype(float), 0.5)
    m.pop("threshold")
    m["roc_auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    m["pr_auc"] = float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    return m


def pooled_ci(y, p, pred, n_boot: int, seed: int) -> dict:
    if n_boot <= 0 or len(np.unique(y)) < 2:
        return {}
    vals = {k: [] for k in CI_KEYS}
    for idx in _strat_indices(y, n_boot, seed):
        m = _metrics(y[idx], p[idx], pred[idx])
        for k in CI_KEYS:
            vals[k].append(m[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in vals.items()}


def within_bin_auc(y, p, bins) -> tuple[float, float]:
    """AUC over the (dementia, healthy) pairs that share an age bin: (value, number of pairs). NaN without pairs."""
    y, p, bins = np.asarray(y).astype(int), np.asarray(p, float), np.asarray(bins)
    num = den = 0.0
    for b in np.unique(bins):
        m = bins == b
        n_pos, n_neg = int(y[m].sum()), int((1 - y[m]).sum())
        if n_pos and n_neg:
            num += roc_auc_score(y[m], p[m]) * n_pos * n_neg
            den += n_pos * n_neg
    return (num / den if den else float("nan")), den


def _bootstrap_within_bin(y, p_a, p_b, bins, n_boot: int, seed: int) -> dict:
    """Age-adjusted AUC of a (CI) and, when p_b is given, the paired difference a - b (CI, two-sided p)."""
    a_vals, d_vals = [], []
    for idx in _strat_indices(y, n_boot, seed):
        a = within_bin_auc(y[idx], p_a[idx], bins[idx])[0]
        a_vals.append(a)
        if p_b is not None:
            d_vals.append(a - within_bin_auc(y[idx], p_b[idx], bins[idx])[0])
    out = {"auc_ci95": [float(np.nanpercentile(a_vals, 2.5)), float(np.nanpercentile(a_vals, 97.5))]}
    if p_b is not None:
        d = np.asarray(d_vals)
        d = d[~np.isnan(d)]
        out["delta_vs_age_only_ci95"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        out["p_value_vs_age_only"] = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return out


def pooled_summary(pooled: dict, split_ref: pd.DataFrame, cfg: Cfg) -> dict:
    """All statistics of the pooled out-of-fold predictions (see the module docstring)."""
    e, seed = cfg.evaluation, cfg.seed
    names = list(pooled)
    first = pooled[names[0]]
    y = first["y_true"].to_numpy().astype(int)
    age = first["age"].to_numpy(float)
    bins = split_ref.set_index("patient_id").loc[first["patient_id"], "age_bin"].astype(str).to_numpy()
    scores = {n: pooled[n]["p_pos"].to_numpy(float) for n in names}
    has_age = AGE_ONLY in pooled and not np.isnan(age).any()

    runs = {}
    for n in names:
        d = pooled[n]
        res = {"run": n, "pooled": _metrics(y, scores[n], d["pred"].to_numpy()),
               "pooled_ci95": pooled_ci(y, scores[n], d["pred"].to_numpy(), e.bootstrap, seed)}
        per_fold = {}
        for k, g in d.groupby("fold"):
            if g["y_true"].nunique() == 2:
                per_fold[int(k)] = float(roc_auc_score(g["y_true"], g["p_pos"]))
        vals = np.array(list(per_fold.values()))
        res["auc_per_fold"] = per_fold
        res["auc_fold_mean"] = float(vals.mean()) if len(vals) else float("nan")
        res["auc_fold_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
        if n != AGE_ONLY and has_age:
            res["residual_age"] = residual_age_check(d[["patient_id", "y_true", "p_pos"]],
                                                     d.set_index("patient_id")["age"])
        runs[n] = res

    pairs = []
    if len(np.unique(y)) == 2:
        for a, b in itertools.combinations(names, 2):
            pairs.append({"a": a, "b": b, **paired_auc_difference(y, scores[a], scores[b], e.bootstrap, seed)})
        for row, p in zip(pairs, holm([r["p_value"] for r in pairs])):
            row["p_holm"] = float(p)

    out = {"n_patients": int(len(y)), "n_positive": int(y.sum()), "runs": runs, "pairwise_auc": pairs}
    if has_age:
        models = [n for n in names if n != AGE_ONLY]
        adj = {}
        for n in names:
            value, n_pairs = within_bin_auc(y, scores[n], bins)
            boot = _bootstrap_within_bin(y, scores[n], None if n == AGE_ONLY else scores[AGE_ONLY], bins,
                                         e.bootstrap, seed)
            adj[n] = {"auc": value, "pairs": n_pairs, **boot}
        for n in models:
            adj[n]["delta_vs_age_only"] = adj[n]["auc"] - adj[AGE_ONLY]["auc"]
        for n, p in zip(models, holm([adj[n]["p_value_vs_age_only"] for n in models])):
            adj[n]["p_holm_vs_age_only"] = float(p)
        out["age_adjusted"] = {"bins": sorted(set(bins.tolist())), "per_run": adj}

        lo = max(age[y == 1].min(), age[y == 0].min())
        hi = min(age[y == 1].max(), age[y == 0].max())
        m = (age >= lo) & (age <= hi)
        region = {"age_from": float(lo), "age_to": float(hi), "n": int(m.sum()), "n_positive": int(y[m].sum()),
                  "per_run": {}}
        if len(np.unique(y[m])) == 2:
            for n in names:
                ci = pooled_ci(y[m], scores[n][m], pooled[n]["pred"].to_numpy()[m], e.bootstrap, seed)
                row = {"auc": float(roc_auc_score(y[m], scores[n][m])), "auc_ci95": ci.get("roc_auc")}
                if n != AGE_ONLY:
                    row["delta_vs_age_only"] = paired_auc_difference(y[m], scores[n][m], scores[AGE_ONLY][m],
                                                                     e.bootstrap, seed)
                region["per_run"][n] = row
        out["age_overlap_region"] = region
    return out


def pooled_summary_multiclass(pooled: dict, split_ref: pd.DataFrame, cfg: Cfg) -> dict:
    """3+ ordered classes: multiclass.summarize on the pooled patients, plus the primary metrics of every fold."""
    classes = list(cfg.data.classes)
    k = len(classes)
    first = next(iter(pooled.values()))
    y = first["y_true"].to_numpy(int)
    age = first["age"].to_numpy(float)
    has_age = not np.isnan(age).any()
    bins = (split_ref.set_index("patient_id").loc[first["patient_id"], "age_bin"].astype(str).to_numpy()
            if has_age else None)
    probs = {n: mc.probs_of(df, k) for n, df in pooled.items()}
    reference = AGE_ONLY if AGE_ONLY in pooled else None
    out = mc.summarize(y, probs, age if has_age else None, bins, cfg.evaluation.bootstrap, cfg.seed, reference)
    for n, df in pooled.items():
        per_fold = {}
        for f, g in df.groupby("fold"):
            m = mc.metrics(g["y_true"], mc.probs_of(g, k))
            per_fold[int(f)] = {key: m[key] for key in mc.PRIMARY}
        vals = {key: np.array([v[key] for v in per_fold.values()], float) for key in mc.PRIMARY}
        out["runs"][n]["per_fold"] = per_fold
        out["runs"][n]["fold_mean"] = {key: float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
                                       for key, v in vals.items()}
        out["runs"][n]["fold_sd"] = {key: float(np.nanstd(v, ddof=1)) if np.isfinite(v).sum() > 1 else float("nan")
                                     for key, v in vals.items()}
    out.update({"classes": classes, "decision": "argmax", "reference": reference})
    return out


def _markdown_multiclass(summary: dict, n_folds: int) -> str:
    classes = summary["classes"]
    intro = ("Every patient is scored once, by a model that never saw them (pooled out-of-fold predictions). "
             "The age-only reference is a logistic regression on each fold's TRAIN ages.")
    text = mc.markdown(summary, classes, f"Pooled out-of-fold results ({n_folds} folds)", intro)
    L = ["", "## Per fold (mean +- SD over folds; each fold's test set is small, so these vary a lot)", "",
         "| run | " + " | ".join(f"{m} mean +- SD" for m in mc.PRIMARY) + " | " +
         " | ".join(f"fold {f}" for f in sorted(next(iter(summary["runs"].values()))["per_fold"])) + " |",
         "|---|" + "---|" * (len(mc.PRIMARY) + len(next(iter(summary["runs"].values()))["per_fold"]))]
    for n, r in summary["runs"].items():
        mean, sd = r["fold_mean"], r["fold_sd"]
        cells = [f"{mean[m]:.3f} +- {sd[m]:.3f}" for m in mc.PRIMARY]
        folds = [f"BA {v['balanced_accuracy']:.2f} / QWK {v['qwk']:.2f}" for _, v in sorted(r["per_fold"].items())]
        L.append(f"| {n} | " + " | ".join(cells + folds) + " |")
    return text + "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------- output
def _table(summary: dict) -> pd.DataFrame:
    rows = []
    for n, r in summary["runs"].items():
        m, ci = r["pooled"], r["pooled_ci95"]
        row = {"run": n, "roc_auc": round(m["roc_auc"], 4)}
        if "roc_auc" in ci:
            row["roc_auc_ci95"] = f"[{ci['roc_auc'][0]:.3f}, {ci['roc_auc'][1]:.3f}]"
        row["auc_per_fold_mean"] = round(r["auc_fold_mean"], 4) if np.isfinite(r["auc_fold_mean"]) else None
        row["auc_per_fold_sd"] = round(r["auc_fold_sd"], 4) if np.isfinite(r["auc_fold_sd"]) else None
        for k in ("balanced_accuracy", "sensitivity", "specificity", "f1", "mcc"):
            row[k] = round(m[k], 4) if np.isfinite(m[k]) else None
        row["n"] = m["n"]
        rows.append(row)
    return pd.DataFrame(rows)


def _fmt_ci(ci) -> str:
    return "" if not ci else f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def _markdown(summary: dict, table: pd.DataFrame, n_folds: int) -> str:
    L = [f"# Pooled out-of-fold results ({n_folds} folds, {summary['n_patients']} patients, "
         f"{summary['n_positive']} with dementia)", "",
         "Every patient is scored once, by a model that never saw them; thresholds come from each fold's own "
         "validation patients.", ""]
    cols = list(table.columns)
    L += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in table.iterrows():
        L.append("| " + " | ".join("" if pd.isna(r[c]) else str(r[c]) for c in cols) + " |")
    if summary["pairwise_auc"]:
        L += ["", "## Paired bootstrap of the AUC difference (Holm-adjusted)", "",
              "| a | b | delta AUC | 95% CI | p (Holm) |", "|---|---|---|---|---|"]
        for p in summary["pairwise_auc"]:
            L.append(f"| {p['a']} | {p['b']} | {p['delta_auc']:+.3f} | {_fmt_ci(p['ci95'])} | {p['p_holm']:.3f} |")
    if "age_adjusted" in summary:
        L += ["", "## Age-adjusted AUC (pairs compared only inside the same age bin)", "",
              f"Age bins: {summary['age_adjusted']['bins']}. The age-only baseline should be close to 0.5 here.", "",
              "| run | AUC | 95% CI | pairs | delta vs age-only | 95% CI | p (Holm) |", "|---|---|---|---|---|---|---|"]
        for n, a in summary["age_adjusted"]["per_run"].items():
            if n == AGE_ONLY:
                L.append(f"| {n} | {a['auc']:.3f} | {_fmt_ci(a['auc_ci95'])} | {a['pairs']:.0f} | | | |")
            else:
                L.append(f"| {n} | {a['auc']:.3f} | {_fmt_ci(a['auc_ci95'])} | {a['pairs']:.0f} | "
                         f"{a['delta_vs_age_only']:+.3f} | {_fmt_ci(a['delta_vs_age_only_ci95'])} | "
                         f"{a['p_holm_vs_age_only']:.3f} |")
        reg = summary.get("age_overlap_region")
        if reg and reg["per_run"]:
            L += ["", f"## AUC where both classes exist (age {reg['age_from']:.0f}-{reg['age_to']:.0f}: {reg['n']} "
                      f"patients, {reg['n_positive']} with dementia)", "",
                  "| run | AUC | 95% CI | delta vs age-only | 95% CI |", "|---|---|---|---|---|"]
            for n, a in reg["per_run"].items():
                d = a.get("delta_vs_age_only")
                L.append(f"| {n} | {a['auc']:.3f} | {_fmt_ci(a['auc_ci95'])} | "
                         f"{'' if not d else format(d['delta_auc'], '+.3f')} | {_fmt_ci(d['ci95']) if d else ''} |")
        L += ["", "## Score vs age inside each class (Spearman)", "",
              "| run | healthy: rho (p) | dementia: rho (p) |", "|---|---|---|"]
        for n, r in summary["runs"].items():
            ra = r.get("residual_age")
            if not ra:
                continue
            cells = []
            for key in ("class_0", "class_1"):
                c = ra.get(key)
                cells.append("" if not c else f"{c['spearman_score_vs_age']:+.2f} "
                             f"({'n/a' if c['p_value'] is None else format(c['p_value'], '.3g')})")
            L.append(f"| {n} | {cells[0]} | {cells[1]} |")
    L += ["", "## AUC per fold", "", "| run | " + " | ".join(f"fold {k}" for k in sorted(
        next(iter(summary["runs"].values()))["auc_per_fold"])) + " |"]
    L.append("|---|" + "---|" * len(next(iter(summary["runs"].values()))["auc_per_fold"]))
    for n, r in summary["runs"].items():
        L.append(f"| {n} | " + " | ".join(f"{v:.3f}" for _, v in sorted(r["auc_per_fold"].items())) + " |")
    return "\n".join(L) + "\n"


def cv_evaluate(files, overrides=(), log=print) -> dict:
    cfgs = fold_configs(files, overrides)
    cfg = cfgs[0]
    folds = [load_fold(c) for c in cfgs]
    pooled, split_ref = pool_folds(folds)
    multiclass = len(cfg.data.classes) > 2
    summary = (pooled_summary_multiclass if multiclass else pooled_summary)(pooled, split_ref, cfg)
    summary["n_folds"] = len(cfgs)
    summary["split_md5_per_fold"] = {c.split.fold: file_md5(c.path("split_csv")) for c in cfgs}
    out_dir = cfg.path("cv_summary_dir")
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    for n, df in pooled.items():
        safe = n.replace(" ", "_").replace("(", "").replace(")", "")
        df.to_csv(out_dir / "predictions" / f"{safe}.csv", index=False)
    if multiclass:
        mc.table(summary, summary["classes"]).to_csv(out_dir / "cv_comparison.csv", index=False)
        write_json(out_dir / "cv_comparison.json", summary)
        (out_dir / "cv_comparison.md").write_text(_markdown_multiclass(summary, len(cfgs)), encoding="utf-8")
        for n, r in summary["runs"].items():
            m, ci = r["metrics"], r["ci95"]
            log(f"[{n}] pooled bal.acc={m['balanced_accuracy']:.3f} {_fmt_ci(ci['balanced_accuracy'])} "
                f"QWK={m['qwk']:.3f} {_fmt_ci(ci['qwk'])} AUC(any)={m['auc_any']:.3f} {_fmt_ci(ci['auc_any'])}")
        log(f"saved {out_dir / 'cv_comparison.md'}")
        return summary
    table = _table(summary)
    table.to_csv(out_dir / "cv_comparison.csv", index=False)
    write_json(out_dir / "cv_comparison.json", summary)
    (out_dir / "cv_comparison.md").write_text(_markdown(summary, table, len(cfgs)), encoding="utf-8")
    for n, r in summary["runs"].items():
        ci = r["pooled_ci95"].get("roc_auc")
        log(f"[{n}] pooled AUC={r['pooled']['roc_auc']:.3f} {_fmt_ci(ci)} "
            f"(per-fold {r['auc_fold_mean']:.3f} +- {r['auc_fold_sd']:.3f})")
    log(f"saved {out_dir / 'cv_comparison.md'}")
    return summary
