"""One data loader for every notebook.

Contract: images come out as float32 RGB, pixel values 0..255, shape (N, 128, 128, 3), labels as int class indices
in the order of config.CLASS_NAMES. All normalisation happens INSIDE the models, so the App and the XAI notebook can
feed raw pixels.

Fixes from the original notebooks:
- val/test are never shuffled, and helpers return images and labels from the SAME pass (the old code compared
  shuffled predictions with the unshuffled `.classes`).
- the split comes from data/Splitted (made by src/split_data.py), never from splitfolders.
- class weights come from the TRAIN split only and are meant to be passed to fit().
"""
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config import BATCH_SIZE, CLASS_NAMES, CLASS_WEIGHT_MODE, IMG_EXTENSIONS, IMG_SIZE, SEED, SPLIT_DIR

AUTOTUNE = tf.data.AUTOTUNE


def load_split(split: str, batch_size: int = BATCH_SIZE, shuffle: bool = None, split_dir: Path = None):
    """tf.data.Dataset of (image float32 0..255, label int). Only 'train' is shuffled by default."""
    split_dir = Path(split_dir or SPLIT_DIR)
    if shuffle is None:
        shuffle = split == "train"
    ds = tf.keras.utils.image_dataset_from_directory(
        split_dir / split,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,  # explicit order: never depends on folder listing
        color_mode="rgb",         # grayscale MRI -> 3 identical channels
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=SEED,
    )
    assert ds.class_names == CLASS_NAMES, f"class order {ds.class_names} != {CLASS_NAMES}"
    return ds.prefetch(AUTOTUNE)


def make_augmenter():
    """Mild, anatomy-preserving augmentation (no flips: they swap the brain hemispheres). Train split only."""
    fill = dict(fill_mode="constant", fill_value=0.0)  # MRI background is black
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(10 / 360, seed=SEED, **fill),  # +-10 degrees
            tf.keras.layers.RandomZoom(0.1, seed=SEED, **fill),
            tf.keras.layers.RandomTranslation(0.05, 0.05, seed=SEED, **fill),
        ],
        name="augment",
    )


def augment(ds):
    aug = make_augmenter()
    return ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)


def labels_of(ds) -> np.ndarray:
    """Labels in the order the dataset yields them (only meaningful for an unshuffled dataset)."""
    return np.concatenate([y.numpy() for _, y in ds])


def arrays_of(ds):
    """(images uint8, labels) collected in ONE pass, so they always stay aligned."""
    xs, ys = [], []
    for x, y in ds:
        xs.append(np.clip(x.numpy(), 0, 255).astype("uint8"))
        ys.append(y.numpy())
    return np.concatenate(xs), np.concatenate(ys)


def class_counts(split: str = "train", split_dir: Path = None) -> np.ndarray:
    split_dir = Path(split_dir or SPLIT_DIR)
    return np.array([
        sum(1 for p in (split_dir / split / c).iterdir() if p.suffix.lower() in IMG_EXTENSIONS) for c in CLASS_NAMES
    ])


def class_weights(mode: str = CLASS_WEIGHT_MODE, split_dir: Path = None) -> dict:
    """{class index: weight} from the TRAIN split, to pass as fit(class_weight=...)."""
    counts = class_counts("train", split_dir)
    if mode == "none":
        return {i: 1.0 for i in range(len(CLASS_NAMES))}
    w = counts.sum() / (len(CLASS_NAMES) * counts)
    if mode == "sqrt":
        w = np.sqrt(w)
    return {i: float(v) for i, v in enumerate(w)}
