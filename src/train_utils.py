"""Training callbacks and model saving shared by the notebooks.

Fixes: the original notebooks defined a ModelCheckpoint but never passed it to fit() (VGG), used it only in a
2-steps-per-epoch run and never reloaded it (ResNet50), stopped on val_accuracy without restoring the best epoch,
and saved models with pickle. Here every fit ends on its best epoch and every model is saved as .keras + .h5
with a meta.json describing the contract.
"""
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config import BATCH_SIZE, CACHE_DIR, CLASS_NAMES, IMG_SIZE, OUTPUT_DIR, SEED, SPLIT_CSV, WEIGHTS_DIR
from src.models import copy_weights_by_name


def layer_weights(model) -> dict:
    """{layer name: weights}: a snapshot that does not depend on weight order, and that can also be applied to a
    DIFFERENT model with the same layer names (e.g. a head trained on cached features -> the full model)."""
    return {layer.name: layer.get_weights() for layer in model.layers if layer.weights}


def set_layer_weights(model, weights: dict) -> None:
    for name, w in weights.items():
        model.get_layer(name).set_weights(w)


def cached_features(extractor, ds, key: str):
    """Backbone features of an UNSHUFFLED, unaugmented dataset, cached in .cache/features/ (one forward pass per
    backbone/size; the key includes the split file's md5 so a new split never reuses stale features)."""
    path = CACHE_DIR / "features" / f"{key}_{(file_md5(SPLIT_CSV) or 'nosplit')[:8]}.npz"
    if path.exists():
        d = np.load(path)
        return d["F"], d["y"]
    fs, ys = [], []
    for x, y in ds:
        fs.append(np.asarray(extractor(x, training=False)))
        ys.append(y.numpy())
    F, y = np.concatenate(fs), np.concatenate(ys)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, F=F, y=y)
    return F, y


def fit_best(model, train, val, name: str, epochs: int, patience: int, class_weight: dict = None, verbose=2):
    """fit() with checkpoint + early stopping on val_loss, then ALWAYS reload the best epoch.
    (Keras 2 restore_best_weights only restores when early stopping actually fires.)
    `train` / `val` are tf.data datasets or (x, y) numpy tuples."""
    ckpt = WEIGHTS_DIR / "checkpoints" / f"{name}.weights.h5"
    log = OUTPUT_DIR / "logs" / f"{name}.csv"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True,
                                           save_weights_only=True, verbose=0),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True,
                                         verbose=1),
        tf.keras.callbacks.CSVLogger(str(log)),
    ]
    if isinstance(train, tuple):
        kwargs = dict(x=train[0], y=train[1], batch_size=BATCH_SIZE, shuffle=True, validation_data=val)
    else:
        kwargs = dict(x=train, validation_data=val)
    history = model.fit(epochs=epochs, class_weight=class_weight, callbacks=callbacks, verbose=verbose, **kwargs)
    model.load_weights(str(ckpt))
    best = int(np.argmin(history.history["val_loss"]))
    print(f"[{name}] best epoch {best + 1}/{len(history.history['val_loss'])}, "
          f"val_loss={history.history['val_loss'][best]:.4f}")
    return history


def _keras_version():
    """tf.keras has no __version__ in TF 2.15; the keras package (2.15.x, installed with TF) has."""
    try:
        import keras
        return keras.__version__
    except ImportError:
        return None


def file_md5(path: Path):
    path = Path(path)
    return hashlib.md5(path.read_bytes()).hexdigest() if path.exists() else None


def save_bundle(model: tf.keras.Model, name: str, layers: dict, extra: dict = None) -> dict:
    """Save weights/<name>.keras, weights/<name>.h5 (no optimizer state) and weights/<name>.meta.json."""
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    clean = tf.keras.models.clone_model(model)  # uncompiled copy: no optimizer state in the files
    copy_weights_by_name(model, clean)  # explicit layer-by-layer copy, independent of weight order
    paths = {"keras": WEIGHTS_DIR / f"{name}.keras", "h5": WEIGHTS_DIR / f"{name}.h5"}
    clean.save(paths["keras"])
    clean.save(paths["h5"])
    meta = {
        "name": name,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "tensorflow": tf.__version__,
        "keras": _keras_version(),
        "input": {"layer": "image", "shape": [None, *IMG_SIZE, 3], "dtype": "float32",
                  "format": "RGB, raw pixels 0..255, no external normalisation"},
        "output": {"layer": model.layers[-1].name, "type": "softmax probabilities"},
        "class_names": CLASS_NAMES,
        "layers": layers,
        "seed": SEED,
        "split_csv": SPLIT_CSV.name,
        "split_csv_md5": file_md5(SPLIT_CSV),
        "files": {k: p.name for k, p in paths.items()},
        **(extra or {}),
    }
    (WEIGHTS_DIR / f"{name}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved {paths['keras']} ({paths['keras'].stat().st_size / 1e6:.1f} MB), {paths['h5'].name}, "
          f"{name}.meta.json")
    return meta
