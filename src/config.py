"""Shared settings for every model (ResNet50, VGG, CNN, CNN + XGBoost) and the XAI notebooks.

Change values here, not in the notebooks, so every model is trained and tested on the same images.
"""
import os
import random
from pathlib import Path

# ---- Reproducibility ----------------------------------------------------------
SEED = 42  # one seed for the data split AND for training

# ---- Data split -----------------------------------------------------------------
SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
CLASS_NAMES = ["Mild_Demented", "Moderate_Demented", "Non_Demented", "Very_Mild_Demented"]  # label index = position
IMG_SIZE = (128, 128)
IMG_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Disease severity order (for ordinal metrics such as quadratic weighted kappa). Label indices are alphabetical,
# NOT ordinal, so metrics that need an order must map through this list.
ORDINAL_ORDER = ["Non_Demented", "Very_Mild_Demented", "Mild_Demented", "Moderate_Demented"]

# ---- Paths (relative to the repo root) ------------------------------------------
# The ALZ_* environment variables exist only so the smoke tests can write to a temporary folder;
# leave them unset for real runs.
REPO_ROOT = Path(__file__).resolve().parents[1]
SPLIT_CSV = Path(os.environ.get("ALZ_SPLIT_CSV", REPO_ROOT / "splits" / f"split_seed{SEED}.csv"))  # committed to git
SPLIT_DIR = Path(os.environ.get("ALZ_SPLIT_DIR", REPO_ROOT / "data" / "Splitted"))  # data/Splitted/{train,val,test}/<class>/
WEIGHTS_DIR = Path(os.environ.get("ALZ_WEIGHTS_DIR", REPO_ROOT / "weights"))  # trained models (git-ignored, too big)
OUTPUT_DIR = Path(os.environ.get("ALZ_OUTPUT_DIR", REPO_ROOT / "outputs"))  # metrics, logs, figures (git-ignored)
CACHE_DIR = Path(os.environ.get("ALZ_CACHE_DIR", REPO_ROOT / ".cache"))  # cached features, downloads (git-ignored)

# Keep ImageNet weight downloads inside the project (drive D:) instead of ~/.keras on drive C:.
os.environ.setdefault("KERAS_HOME", str(REPO_ROOT / ".cache" / "keras"))

# ---- Training -------------------------------------------------------------------
SMOKE = os.environ.get("ALZ_SMOKE") == "1"  # 1 epoch on a tiny fake dataset: tests the code, not the model
BATCH_SIZE = 32
CLASS_WEIGHT_MODE = "balanced"  # "balanced" = n / (k * n_c); "sqrt" = its square root (gentler); "none"
# Train-split augmentation, chosen on VALIDATION (CNN ablation, outputs/ablation/cnn_ablation.json, log.md):
# val macro-F1 0.996 without augmentation vs 0.603 (balanced) / 0.857 (sqrt weights) with it. The fine-tuning stage
# follows the same evidence; it is kept only if validation improves anyway.
AUGMENT = {"cnn": False, "finetune": False}
EPOCHS = {
    "cnn": 1 if SMOKE else 80,       # best epoch was 47/50 in the ablation: let early stopping decide
    "head": 2 if SMOKE else 60,      # stage 1: head only, on cached backbone features (seconds per epoch)
    "finetune": 1 if SMOKE else 15,  # stage 2: top backbone block unfrozen, with augmentation
}
PATIENCE = {"cnn": 10, "head": 10, "finetune": 5}
LEARNING_RATE = {"cnn": 1e-3, "head": 1e-3, "finetune": 1e-5}


def seed_everything(seed: int = SEED) -> None:
    """Fix Python, NumPy and TensorFlow randomness. Call it at the top of every training notebook/script."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)  # sets python, numpy and tf seeds together
    except ImportError:
        pass
