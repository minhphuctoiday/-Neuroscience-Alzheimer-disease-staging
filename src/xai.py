"""Explainability shared by T07/T08 (Grad-CAM, Grad-CAM++ on ResNet50 / VGG16) and T09 (same faithfulness metric
for the hybrid's SHAP-CAM / Eigen-CAM). Pure functions: nothing here trains, saves or changes a model for good
(randomize_layers() returns the snapshot that restores it).

Maps are computed on the "logits" layer (pre-softmax): softmax gradients saturate when p ~ 1, which is most test
images here (see docs/MODEL_CONTRACT.md).

References
- Grad-CAM: Selvaraju et al., ICCV 2017.  Grad-CAM++: Chattopadhay et al., WACV 2018 (exp(score) closed form).
- Deletion / insertion: Petsiuk et al., RISE, BMVC 2018.  Model randomization: Adebayo et al., NeurIPS 2018.
"""
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from scipy import ndimage
from scipy.stats import spearmanr

from src.config import CLASS_NAMES, IMG_SIZE, SEED, SPLIT_CSV, WEIGHTS_DIR
from src.models import conv_and_output_model

METHODS = ("Grad-CAM", "Grad-CAM++")


# ---------------------------------------------------------------------------------------------- models
def load_bundle(name: str, weights_dir: Path = None):
    """(model, meta) saved by train_utils.save_bundle(). Fails if the model was trained on another split."""
    from src.train_utils import file_md5
    weights_dir = Path(weights_dir or WEIGHTS_DIR)
    meta = json.loads((weights_dir / f"{name}.meta.json").read_text(encoding="utf-8"))
    assert meta["class_names"] == CLASS_NAMES, f"{name}: class order {meta['class_names']}"
    current = file_md5(SPLIT_CSV)
    assert meta["split_csv_md5"] == current, (
        f"{name} was trained on split {meta['split_csv_md5']}, the current split is {current}: retrain it")
    model = tf.keras.models.load_model(weights_dir / f"{name}.keras", compile=False)
    return model, meta


def batched_predict(model, X, batch: int = 32) -> np.ndarray:
    return np.concatenate([np.asarray(model(np.asarray(X[i:i + batch], "float32"), training=False))
                           for i in range(0, len(X), batch)])


# ---------------------------------------------------------------------------------------------- CAMs
def compute_cams(grad_model, images, classes, batch: int = 16) -> dict:
    """Grad-CAM and Grad-CAM++ of `classes` (one per image) from ONE forward/backward pass.

    grad_model: conv_and_output_model(model, conv_layer, "logits"). Returns {method: (N, h, w)} at the conv
    layer's resolution, ReLU-ed, NOT normalised (use upsample()).
    Grad-CAM:   w_k = mean_ij dS/dA_ij^k
    Grad-CAM++: w_k = sum_ij a_ij^k relu(dS/dA_ij^k),  a = g^2 / (2 g^2 + sum_ab A_ab^k g^3)
    The closed form of Grad-CAM++ is exact here: after the last conv layer the head is GAP + affine + ReLU, i.e.
    piecewise linear, so the higher derivatives of the score vanish. Only positive gradients matter, so a is set
    to 0 elsewhere (that also avoids dividing by a zero / negative denominator).
    """
    out = {m: [] for m in METHODS}
    for i in range(0, len(images), batch):
        x = tf.convert_to_tensor(np.asarray(images[i:i + batch], "float32"))
        c = tf.convert_to_tensor(np.asarray(classes[i:i + batch], "int32"))
        with tf.GradientTape() as tape:
            A, logits = grad_model(x, training=False)
            # summing over the batch is safe: in inference mode no sample depends on another
            score = tf.reduce_sum(tf.gather(logits, c, axis=1, batch_dims=1))
        g = tape.gradient(score, A).numpy().astype("float64")
        A = A.numpy().astype("float64")

        w = g.mean(axis=(1, 2))
        out["Grad-CAM"].append(np.maximum(np.einsum("nhwk,nk->nhw", A, w), 0))

        pos = g > 0
        g2 = g * g
        denom = 2 * g2 + A.sum(axis=(1, 2), keepdims=True) * g2 * g
        alpha = np.where(pos, g2 / np.where(pos, denom, 1.0), 0.0)
        w_pp = (alpha * np.where(pos, g, 0.0)).sum(axis=(1, 2))
        out["Grad-CAM++"].append(np.maximum(np.einsum("nhwk,nk->nhw", A, w_pp), 0))
    return {m: np.concatenate(v).astype("float32") for m, v in out.items()}


def upsample(cams, size=IMG_SIZE) -> np.ndarray:
    """(N, h, w) -> (N, 128, 128) bilinear, each map scaled to [0, 1] (an all-zero map stays 0).
    The internal resize to 224 px covers the whole image, so the map is simply stretched back to 128 px."""
    up = tf.image.resize(np.asarray(cams, "float32")[..., None], size, method="bilinear").numpy()[..., 0]
    up = np.maximum(up, 0)
    peak = up.max(axis=(1, 2), keepdims=True)
    return np.where(peak > 0, up / np.where(peak > 0, peak, 1), 0).astype("float32")


# ---------------------------------------------------------------------------------------------- anatomy
def brain_mask(images, threshold: float = 10) -> np.ndarray:
    """(N, 128, 128) bool. The MRI background is exactly 0, so brain = smoothed intensity > threshold, holes
    (ventricles, dark sulci) filled."""
    gray = np.asarray(images, "float32")
    gray = gray.mean(-1) if gray.ndim == 4 else gray
    return np.stack([ndimage.binary_fill_holes(ndimage.gaussian_filter(g, 1) > threshold) for g in gray])


def mass_in_mask(maps, masks) -> np.ndarray:
    """Share of each map's (positive) mass that falls inside the brain. Uniform map -> brain area share."""
    maps = np.maximum(np.asarray(maps, "float64"), 0)
    total = maps.sum(axis=(1, 2))
    inside = (maps * masks).sum(axis=(1, 2))
    return np.where(total > 0, inside / np.where(total > 0, total, 1), np.nan)


def random_brain_saliency(masks, seed: int = SEED) -> np.ndarray:
    """Baseline map: brain pixels in random order, then background. Stronger than a fully random map, which wastes
    half its steps on black background pixels whose removal changes nothing."""
    rng = np.random.default_rng(seed)
    return (rng.random(np.shape(masks)) + np.asarray(masks, "float32")).astype("float32")


def brain_first(saliency, masks) -> np.ndarray:
    """Same ranking as `saliency` inside the brain and inside the background, but every brain pixel ranks above
    every background pixel. Apply it to every map compared with random_brain_saliency(): that baseline knows where
    the brain is, so the maps must be given the same knowledge or they lose steps on black background (how much of
    a map spills outside the brain is measured on its own by mass_in_mask())."""
    s = np.asarray(saliency, "float64")
    lo = s.min(axis=(1, 2), keepdims=True)
    span = s.max(axis=(1, 2), keepdims=True) - lo
    s01 = (s - lo) / np.where(span > 0, span, 1)          # [0, 1] per map
    return np.where(np.asarray(masks, bool), 2 + s01, s01).astype("float32")


def random_grid_saliency(masks, grid, seed: int = SEED) -> np.ndarray:
    """Baseline with the spatial structure of a CAM: random values on the CAM's grid (e.g. 7x7), upsampled like a
    CAM, brain first. Random *pixels* scattered over the brain act as salt-and-pepper noise that breaks a CNN
    after ~2 % of the pixels whatever they are, which no smooth map can match; this baseline asks the fair
    question: does the map point at better regions than a random region of the same size?"""
    rng = np.random.default_rng(seed)
    noise = rng.random((len(masks),) + tuple(grid)).astype("float32")
    return brain_first(upsample(noise, np.shape(masks)[1:]), masks)


# ---------------------------------------------------------------------------------------------- faithfulness
# Fractions of the image perturbed at each step: dense at the start, where the curves fall (the brain is ~52 % of
# the image, so with brain_first() maps the brain is done by ~0.5 and the last steps only touch background).
FRACTIONS = (0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)

def _order(saliency, rng):
    """Pixel indices from most to least salient; ties (e.g. the zeros of a ReLU-ed map) broken at random,
    not in raster order."""
    s = np.asarray(saliency, "float64").ravel()
    return np.lexsort((rng.random(s.size), -s))


def _fractions(steps, fractions):
    f = np.linspace(0, 1, steps + 1) if fractions is None else np.asarray(fractions, "float64")
    assert f[0] == 0 and f[-1] == 1 and np.all(np.diff(f) > 0), "fractions must rise from 0 to 1"
    return f


def perturbation_curves(predict_fn, images, saliencies, classes, steps: int = 10, blur_sigma: float = 5.0,
                        seed: int = SEED, fractions=None):
    """Deletion and insertion curves (Petsiuk et al. 2018) of the probability of `classes`.

    Deletion : remove the most salient pixels (set to 0 = MRI background). Faithful map -> the probability drops
               fast -> LOW area under the curve.
    Insertion: start from a blurred copy and put back the most salient pixels first. Faithful map -> the
               probability rises fast -> HIGH area.
    Points: `fractions` of the pixels (e.g. FRACTIONS), or `steps` equal steps if None.
    predict_fn(uint8 images (M, 128, 128, 3)) -> probabilities (M, n_classes).
    Returns (deletion (N, points), insertion (N, points)); pass the same `fractions` to auc().
    """
    rng = np.random.default_rng(seed)
    images = np.asarray(images)
    n, h, w, ch = images.shape
    counts = np.round(_fractions(steps, fractions) * h * w).astype(int)
    batch = []
    for img, sal in zip(images, saliencies):
        order = _order(sal, rng)
        blurred = np.stack([ndimage.gaussian_filter(img[..., k].astype("float32"), blur_sigma)
                            for k in range(ch)], -1)
        flat, flat_blur = img.reshape(-1, ch), blurred.reshape(-1, ch)
        for k in counts:  # deletion
            x = flat.copy()
            x[order[:k]] = 0
            batch.append(x.reshape(h, w, ch))
        for k in counts:  # insertion
            x = flat_blur.copy()
            x[order[:k]] = flat[order[:k]]
            batch.append(x.reshape(h, w, ch))
    probs = np.asarray(predict_fn(np.clip(np.stack(batch), 0, 255).astype("uint8")))
    probs = probs.reshape(n, 2, len(counts), -1)
    picked = probs[np.arange(n), :, :, np.asarray(classes)]  # (n, 2, points)
    return picked[:, 0], picked[:, 1]


def auc(curves, fractions=None) -> np.ndarray:
    """Area under each curve, x = fraction of pixels in [0, 1] (equal steps if `fractions` is None)."""
    curves = np.asarray(curves, "float64")
    x = _fractions(curves.shape[-1] - 1, fractions)
    assert len(x) == curves.shape[-1], "curves were made with other fractions"
    return np.trapz(curves, x=x, axis=-1)


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (family = all the non-NaN values given; NaN stays NaN)."""
    p = np.asarray(pvalues, "float64")
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok], kind="stable")]
    m = len(order)
    out[order] = np.minimum(np.maximum.accumulate((m - np.arange(m)) * p[order]), 1.0)
    return out


# ---------------------------------------------------------------------------------------------- sanity check
def cascade_stages(model, arch: str) -> list:
    """Cascading model randomization (Adebayo et al. 2018), from the top down: (label, layers randomized so far).
    BatchNorm layers keep their statistics; layers with a kernel are re-drawn."""
    has_kernel = [l.name for l in model.layers if any("kernel" in v.name for v in l.weights)]
    head = [n for n in has_kernel if n.startswith("head_")]
    top_conv = {"resnet50": [n for n in has_kernel if n.startswith("conv5_block3_")],
                "vgg16": ["block5_conv3"]}[arch]
    stages, done = [], []
    for label, names in (("logits", ["logits"]), ("+ head", head), ("+ last conv block", top_conv)):
        done = done + names
        stages.append((label, list(done)))
    return stages


def randomize_layers(model, names, seed: int = SEED) -> dict:
    """Re-draw kernels (Glorot uniform) and zero the biases of `names`. Returns the original weights:
    restore with train_utils.set_layer_weights(model, snapshot)."""
    rng = np.random.default_rng(seed)
    snapshot = {}
    for name in names:
        layer = model.get_layer(name)
        weights = layer.get_weights()
        snapshot[name] = weights
        new = []
        for v, arr in zip(layer.weights, weights):
            if "kernel" in v.name:
                receptive = int(np.prod(arr.shape[:-2])) if arr.ndim > 2 else 1
                fan_in, fan_out = arr.shape[-2] * receptive, arr.shape[-1] * receptive
                limit = np.sqrt(6.0 / (fan_in + fan_out))
                new.append(rng.uniform(-limit, limit, arr.shape).astype(arr.dtype))
            else:
                new.append(np.zeros_like(arr))
        layer.set_weights(new)
    return snapshot


def spearman_per_map(a, b) -> np.ndarray:
    """Rank correlation of each pair of maps. A map that became constant (e.g. all zeros) counts as 0."""
    out = []
    for x, y in zip(np.asarray(a), np.asarray(b)):
        x, y = x.ravel(), y.ravel()
        out.append(0.0 if np.ptp(x) == 0 or np.ptp(y) == 0 else float(spearmanr(x, y)[0]))
    return np.array(out)


# ---------------------------------------------------------------------------------------------- display
def overlay(image, cam_up, alpha: float = 0.45) -> np.ndarray:
    """RGB float image in [0, 1]: the MRI with the map in 'jet' on top."""
    import matplotlib
    heat = matplotlib.colormaps["jet"](np.clip(cam_up, 0, 1))[..., :3]
    return np.clip((1 - alpha) * np.asarray(image, "float32") / 255.0 + alpha * heat, 0, 1)


def make_grad_model(model, meta: dict, which: str = "last_conv"):
    """Grad-CAM model on the layer named in meta.json ('last_conv' or 'alt_conv')."""
    return conv_and_output_model(model, meta["layers"][which], meta["layers"]["logits"])
