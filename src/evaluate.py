"""Evaluation shared by every model.

Fix for the original notebooks: they compared predictions on a SHUFFLED generator with the unshuffled
`.classes`, so every classification report / confusion matrix was wrong (VGG16: evaluate() 0.93 vs report 0.42).
Here labels and predictions are always taken in the same pass, and evaluate_model() cross-checks the result
against model.evaluate().
"""
import json

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score, matthews_corrcoef, roc_auc_score)

from src.config import CLASS_NAMES, ORDINAL_ORDER, OUTPUT_DIR, SEED

ORDINAL_RANK = np.array([ORDINAL_ORDER.index(c) for c in CLASS_NAMES])  # label index -> severity rank


def predict_dataset(model, ds):
    """(y_true, probs) collected batch by batch in ONE pass: aligned even if `ds` is shuffled."""
    ys, ps = [], []
    for x, y in ds:
        ps.append(np.asarray(model(x, training=False)))
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def _bootstrap(y, pred, fn, n_boot=1000):
    rng = np.random.default_rng(SEED)
    vals = [fn(y[i], pred[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def compute_metrics(y_true, probs, n_boot: int = 1000) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(probs).argmax(1)
    labels = list(range(len(CLASS_NAMES)))
    macro_f1 = lambda a, b: f1_score(a, b, labels=labels, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    m = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(macro_f1(y_true, y_pred)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "qwk": float(cohen_kappa_score(ORDINAL_RANK[y_true], ORDINAL_RANK[y_pred], weights="quadratic")),
        "per_class": classification_report(y_true, y_pred, labels=labels, target_names=CLASS_NAMES,
                                           output_dict=True, zero_division=0),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_row_normalized": (cm / np.maximum(cm.sum(1, keepdims=True), 1)).round(4).tolist(),
    }
    try:
        m["roc_auc_ovr_macro"] = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro",
                                                     labels=labels))
    except ValueError:  # a class missing from y_true (tiny smoke-test splits)
        m["roc_auc_ovr_macro"] = None
    if n_boot:
        m["ci95"] = {
            "accuracy": _bootstrap(y_true, y_pred, accuracy_score, n_boot),
            "balanced_accuracy": _bootstrap(y_true, y_pred, balanced_accuracy_score, n_boot),
            "macro_f1": _bootstrap(y_true, y_pred, macro_f1, n_boot),
        }
    return m


def plot_confusion(cm_norm, title: str, path=None):
    cm_norm = np.asarray(cm_norm)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    for i, j in np.ndindex(cm_norm.shape):
        ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                color="white" if cm_norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"), ax.set_ylabel("True"), ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def plot_history(history, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for key, ax in zip(("loss", "accuracy"), axes):
        ax.plot(history.history[key], label="train")
        ax.plot(history.history["val_" + key], label="val")
        ax.set_title(f"{title} - {key}"), ax.set_xlabel("epoch"), ax.legend()
    fig.tight_layout()
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def save_results(name: str, split: str, metrics: dict, y_true, probs) -> None:
    out = OUTPUT_DIR / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}_{split}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    np.savez(out / f"{name}_{split}_predictions.npz", y_true=np.asarray(y_true), probs=np.asarray(probs))
    plot_confusion(metrics["confusion_matrix_row_normalized"], f"{name} - {split} (row-normalised)",
                   out / f"{name}_{split}_confusion.png")


def summary(name: str, m: dict) -> str:
    ci = m.get("ci95", {})
    fmt = lambda k: f"{m[k]:.4f}" + (f" [{ci[k][0]:.3f}-{ci[k][1]:.3f}]" if k in ci else "")
    return (f"{name}: acc={fmt('accuracy')}  bal_acc={fmt('balanced_accuracy')}  macro_f1={fmt('macro_f1')}  "
            f"qwk={m['qwk']:.4f}  mcc={m['mcc']:.4f}  auc={m['roc_auc_ovr_macro']}")


def evaluate_model(model, ds, name: str, split: str = "test", n_boot: int = 1000) -> dict:
    """Predict, compute every metric, cross-check against model.evaluate() if compiled, save, print."""
    y_true, probs = predict_dataset(model, ds)
    m = compute_metrics(y_true, probs, n_boot)
    if getattr(model, "compiled_loss", None) is not None:
        keras_acc = model.evaluate(ds, return_dict=True, verbose=0)["accuracy"]
        assert abs(keras_acc - m["accuracy"]) < 1e-4, f"evaluate()={keras_acc} vs predict()={m['accuracy']}"
        m["keras_evaluate_accuracy"] = float(keras_acc)
    save_results(name, split, m, y_true, probs)
    print(summary(f"{name} [{split}]", m))
    print(classification_report(y_true, probs.argmax(1), labels=range(len(CLASS_NAMES)), target_names=CLASS_NAMES,
                                zero_division=0, digits=4))
    return m


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test: do two models make different errors on the SAME test set?"""
    a_ok, b_ok = np.asarray(pred_a) == y_true, np.asarray(pred_b) == y_true
    b, c = int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": float(p)}
