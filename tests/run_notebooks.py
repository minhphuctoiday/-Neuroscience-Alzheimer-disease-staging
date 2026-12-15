"""Run the 4 pipeline notebooks (+ the Grad-CAM notebook) top to bottom with the project venv.

    .venv/Scripts/python -m tests.run_notebooks --smoke              # tiny fake data, notebooks NOT overwritten
    .venv/Scripts/python -m tests.run_notebooks cnn hybrid           # real run, executed notebooks saved in place
    .venv/Scripts/python -m tests.run_notebooks resnet50 --stage1-only
    .venv/Scripts/python -m tests.run_notebooks gradcam              # T07/T08 XAI, after resnet50 + vgg16

A real run saves each notebook with its outputs, so the results in the repo always come from one clean,
top-to-bottom execution (the original notebooks had out-of-order and never-executed cells).
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = {
    "cnn": "CNN/alzheimer-detection-cnn (1).ipynb",
    "hybrid": "Hybrid Learning/alzeihmer-cnn-with-xgboost-gnb-svm.ipynb",
    "resnet50": "Transfer Learning/alzheimer-resnet50.ipynb",
    "vgg16": "Transfer Learning/alzeihmer-vgg.ipynb",
    "gradcam": "xai_gradcam/gradcam_resnet50_vgg16.ipynb",  # T07/T08: needs the resnet50 + vgg16 models above
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help=f"any of {list(NOTEBOOKS)}; default: all, in dependency order")
    ap.add_argument("--smoke", action="store_true", help="fake data under .cache/smoke, do not save notebooks")
    ap.add_argument("--stage1-only", action="store_true", help="transfer notebooks: stop after the comparison")
    args = ap.parse_args()
    names = args.names or list(NOTEBOOKS)
    unknown = set(names) - set(NOTEBOOKS)
    if unknown:
        ap.error(f"unknown notebook(s) {sorted(unknown)}; choose from {list(NOTEBOOKS)}")

    if args.smoke:
        smoke = ROOT / ".cache" / "smoke"
        os.environ.update(ALZ_SMOKE="1", MPLBACKEND="Agg", ALZ_SPLIT_CSV=str(smoke / "split.csv"),
                          ALZ_SPLIT_DIR=str(smoke / "Splitted"), ALZ_WEIGHTS_DIR=str(smoke / "nb_weights"),
                          ALZ_OUTPUT_DIR=str(smoke / "nb_outputs"), ALZ_CACHE_DIR=str(smoke / "nb_cache"))
        if not (smoke / "Splitted").exists():
            sys.exit("no smoke data: run `python -m tests.smoke_test` first")
    if args.stage1_only:
        os.environ["ALZ_STAGE2"] = "0"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    import nbformat
    from nbclient import NotebookClient

    for name in names:
        path = ROOT / NOTEBOOKS[name]
        nb = nbformat.read(path, as_version=4)
        t0 = time.perf_counter()
        print(f"--> {name}: {path.relative_to(ROOT)}", flush=True)
        client = NotebookClient(nb, timeout=None, kernel_name="python3",
                                resources={"metadata": {"path": str(path.parent)}})
        try:
            client.execute()
        finally:
            if not args.smoke:
                nbformat.write(nb, path)  # keep the outputs, even of a failed run, for diagnosis
        print(f"    done in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
