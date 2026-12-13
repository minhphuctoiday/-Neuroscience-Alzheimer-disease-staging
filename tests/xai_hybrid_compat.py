"""Compatibility check: xai_hybrid/hybrid_xai.ipynb runs on the pipeline's artifacts and reproduces the hybrid
notebook's test predictions. The XAI notebook FILE IS NOT MODIFIED: its CONFIG is overridden in memory.

    .venv/Scripts/python -m tests.xai_hybrid_compat --smoke   # after `tests.run_notebooks --smoke`
    .venv/Scripts/python -m tests.xai_hybrid_compat           # after the real CNN + hybrid notebooks
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
XAI_NB = ROOT / "xai_hybrid" / "hybrid_xai.ipynb"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    smoke = ROOT / ".cache" / "smoke"
    if args.smoke:
        os.environ.update(ALZ_SPLIT_DIR=str(smoke / "Splitted"), ALZ_WEIGHTS_DIR=str(smoke / "nb_weights"),
                          ALZ_OUTPUT_DIR=str(smoke / "nb_outputs"), ALZ_SPLIT_CSV=str(smoke / "split.csv"))
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, str(ROOT))
    import nbformat
    import numpy as np
    from nbclient import NotebookClient
    from src.config import OUTPUT_DIR, SPLIT_DIR, WEIGHTS_DIR

    out_dir = OUTPUT_DIR / "xai_hybrid_compat"
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = nbformat.read(XAI_NB, as_version=4)
    config_idx = next(i for i, c in enumerate(nb.cells) if c.cell_type == "code" and "CNN_PATH" in c.source)
    overrides = "\n".join([
        "# injected by tests/xai_hybrid_compat.py (in memory only)",
        f'CNN_PATH = r"{WEIGHTS_DIR / "cnn.keras"}"',
        f'XGB_PATH = r"{WEIGHTS_DIR / "xgb.json"}"',
        f'TRAIN_DIR = r"{SPLIT_DIR / "train"}"',
        f'TEST_DIR = r"{SPLIT_DIR / "test"}"',
        f'OUT_DIR = r"{out_dir}"',
        "FEATURE_LAYER = None   # keep the notebook's auto-detection: it must find 'features'",
        'PREPROCESS = "raw"',
        f"N_CASES = {4 if args.smoke else 8}",
    ])
    nb.cells.insert(config_idx + 1, nbformat.v4.new_code_cell(overrides))
    nb.cells.append(nbformat.v4.new_code_cell(
        f'np.savez(r"{out_dir / "xai_probs.npz"}", probs=probs, y=y_test, feature_layer=FEATURE_LAYER, kind=KIND)'))
    NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(XAI_NB.parent)}}).execute()

    xai = np.load(out_dir / "xai_probs.npz")
    ref = np.load(OUTPUT_DIR / "metrics" / "cnn_xgb_test_predictions.npz")
    assert str(xai["feature_layer"]) == "features", f"auto-detected {xai['feature_layer']}, expected 'features'"
    assert np.array_equal(xai["y"], ref["y_true"]), "test labels differ"
    diff = float(np.abs(xai["probs"] - ref["probs"]).max())
    assert diff < 1e-4, f"XAI notebook probabilities differ from the hybrid notebook by {diff}"
    print(f"XAI notebook OK: feature layer '{xai['feature_layer']}' ({xai['kind']}), {len(xai['y'])} test images, "
          f"max |prob diff| vs hybrid notebook = {diff:.2e}")


if __name__ == "__main__":
    main()
