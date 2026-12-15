"""Tests for src/xai.py (Grad-CAM, Grad-CAM++, deletion / insertion, randomization sanity check).

    .venv/Scripts/python -m tests.xai_test           # maths on tiny models + checks on weights/*.keras if present

Read-only for the project: nothing is written outside the Python process, the real models are only loaded.
"""
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from src import xai  # noqa: E402

L = tf.keras.layers


def tiny_cam_model(seed=0):
    """image -> conv (ReLU) -> GAP -> logits -> softmax: the architecture where Grad-CAM has a closed form."""
    tf.keras.utils.set_random_seed(seed)
    x = L.Input((8, 8, 3), name="image")
    a = L.Conv2D(4, 3, padding="same", activation="relu", name="conv")(x)
    logits = L.Dense(3, name="logits")(L.GlobalAveragePooling2D(name="gap")(a))
    model = tf.keras.Model(x, L.Activation("softmax", name="probs")(logits))
    w, b = model.get_layer("logits").get_weights()
    w[0, 0], w[1, 0] = 0.8, -0.5  # class 0: one positive and one negative channel for sure
    model.get_layer("logits").set_weights([w, b])
    return model


def check_gradcam_closed_form():
    """Conv -> GAP -> Dense: dS_c/dA^k = W[k, c] / (h w) everywhere, so Grad-CAM = relu(sum_k W[k,c] A^k) / (h w)
    and Grad-CAM++ = relu(sum_k [W>0] W[k,c] / (2 + S_k W[k,c]/(h w)) A^k), S_k = sum_ij A^k."""
    model = tiny_cam_model()
    X = np.random.default_rng(1).uniform(0, 255, (5, 8, 8, 3)).astype("float32")
    cls = np.array([0, 1, 2, 0, 1])
    cams = xai.compute_cams(xai.conv_and_output_model(model, "conv", "logits"), X, cls, batch=2)
    A = tf.keras.Model(model.input, model.get_layer("conv").output)(X).numpy().astype("float64")
    W = model.get_layer("logits").get_weights()[0].astype("float64")
    hw = A.shape[1] * A.shape[2]
    for i, c in enumerate(cls):
        g = W[:, c] / hw
        expect_gc = np.maximum((A[i] * g).sum(-1), 0)
        S = A[i].sum(axis=(0, 1))
        w_pp = np.where(g > 0, hw * g / (2 + S * g), 0)
        expect_pp = np.maximum((A[i] * w_pp).sum(-1), 0)
        assert np.allclose(cams["Grad-CAM"][i], expect_gc, rtol=1e-4, atol=1e-6), "Grad-CAM != closed form"
        assert np.allclose(cams["Grad-CAM++"][i], expect_pp, rtol=1e-4, atol=1e-6), "Grad-CAM++ != closed form"
    assert cams["Grad-CAM"][0].max() > 0


def check_batch_independence():
    """Summing the scores over a batch must give each image its own gradient."""
    model = tiny_cam_model(2)
    gm = xai.conv_and_output_model(model, "conv", "logits")
    X = np.random.default_rng(3).uniform(0, 255, (6, 8, 8, 3)).astype("float32")
    cls = np.array([2, 0, 1, 1, 0, 2])
    together = xai.compute_cams(gm, X, cls, batch=6)
    alone = xai.compute_cams(gm, X, cls, batch=1)
    for m in xai.METHODS:
        assert np.allclose(together[m], alone[m], rtol=1e-5, atol=1e-6), m


def check_upsample_and_mask():
    up = xai.upsample(np.array([[[0, 1], [2, 4]], [[0, 0], [0, 0]]], "float32"))
    assert up.shape == (2, 128, 128) and abs(up[0].max() - 1) < 1e-6 and up[1].max() == 0
    yy, xx = np.mgrid[:128, :128]
    ellipse = ((yy - 64) / 50) ** 2 + ((xx - 64) / 40) ** 2 < 1
    img = np.where(ellipse, 100, 0).astype("uint8")
    img[60:68, 60:68] = 0  # a dark "ventricle" inside: must be filled
    mask = xai.brain_mask(np.repeat(img[None, ..., None], 3, -1))[0]
    # the smoothing widens the edge by ~1 px (0.38 -> 0.40 of the image): fine for a "brain region" share
    assert mask[64, 64] and not mask[2, 2] and abs(mask.mean() - ellipse.mean()) < 0.03
    inside = xai.mass_in_mask(np.where(ellipse, 1.0, 0.0)[None], mask[None])[0]
    uniform = xai.mass_in_mask(np.ones((1, 128, 128)), mask[None])[0]
    assert inside > 0.97 and abs(uniform - mask.mean()) < 1e-6


def check_perturbation_curves():
    """Toy model whose score is the texture (std) of the top-left quadrant of a checkerboard: deleting (-> 0) or
    blurring that quadrant kills the score, so the map pointing there must win both tests."""
    def predict(X):
        q = X[:, :64, :64].astype("float64").std(axis=(1, 2, 3)) / 255
        p = 1 / (1 + np.exp(-(q - 0.2) * 10))
        return np.stack([p, 1 - p], 1)

    yy, xx = np.mgrid[:128, :128]
    img = np.repeat((((yy + xx) % 2) * 255).astype("uint8")[None, ..., None], 3, -1)
    good = np.zeros((1, 128, 128)); good[0, :64, :64] = 1
    dele, ins = xai.perturbation_curves(predict, img, good, [0], steps=8)
    dele_bad, ins_bad = xai.perturbation_curves(predict, img, 1 - good, [0], steps=8)
    assert dele.shape == (1, 9) and abs(dele[0, 0] - predict(img)[0, 0]) < 1e-9
    assert xai.auc(dele)[0] < xai.auc(dele_bad)[0] and xai.auc(ins)[0] > xai.auc(ins_bad)[0]
    assert abs(ins[0, -1] - predict(img)[0, 0]) < 1e-9  # everything inserted back = the original image
    assert abs(xai.auc(np.ones((1, 11)))[0] - 1) < 1e-12
    # uneven fractions: same curves as equal steps when they coincide, exact area for a known curve
    even = np.linspace(0, 1, 9)
    dele_f, ins_f = xai.perturbation_curves(predict, img, good, [0], fractions=even)
    assert np.array_equal(dele_f, dele) and np.array_equal(ins_f, ins)
    f = np.asarray(xai.FRACTIONS)
    assert abs(xai.auc(np.ones((1, len(f))), f)[0] - 1) < 1e-12 and abs(xai.auc(f[None], f)[0] - 0.5) < 1e-12
    assert xai.perturbation_curves(predict, img, good, [0], fractions=f)[0].shape == (1, len(f))


def check_brain_first_baselines():
    """brain_first(): every brain pixel outranks the background, order kept on each side. random_grid_saliency():
    brain first and smooth like an upsampled CAM (neighbouring pixels close), unlike random pixels."""
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[:128, :128]
    mask = (((yy - 64) / 50) ** 2 + ((xx - 64) / 40) ** 2 < 1)[None]
    sal = rng.random((1, 128, 128))
    bf = xai.brain_first(sal, mask)[0]
    assert bf[mask[0]].min() > bf[~mask[0]].max()
    for side in (mask[0], ~mask[0]):
        assert np.array_equal(np.argsort(bf[side], kind="stable"), np.argsort(sal[0][side], kind="stable"))
    for name, s in (("grid", xai.random_grid_saliency(mask, (7, 7), seed=1)[0]),
                    ("pixel", xai.random_brain_saliency(mask, seed=1)[0])):
        assert s[mask[0]].min() > s[~mask[0]].max(), name
        jump = np.abs(np.diff(np.where(mask[0], s, np.nan), axis=1))
        jump = np.nanmean(jump)
        assert (jump < 0.05) if name == "grid" else (jump > 0.2), (name, jump)


def check_randomize_restore():
    from src.train_utils import set_layer_weights
    model = tiny_cam_model(4)
    X = np.random.default_rng(5).uniform(0, 1, (3, 8, 8, 3)).astype("float32")  # small inputs: no saturated softmax
    before = model(X).numpy()
    snap = xai.randomize_layers(model, ["logits", "conv"])
    assert not np.allclose(model(X).numpy(), before)
    set_layer_weights(model, snap)
    assert np.array_equal(model(X).numpy(), before), "weights not restored exactly"


def check_spearman():
    a = np.arange(16, dtype="float32").reshape(1, 4, 4)
    assert abs(xai.spearman_per_map(a, a)[0] - 1) < 1e-9
    assert abs(xai.spearman_per_map(a, -a)[0] + 1) < 1e-9
    assert xai.spearman_per_map(a, np.zeros_like(a))[0] == 0


def check_holm():
    # textbook example: p = .01, .04, .03, .005 -> sorted .005*4, .01*3, .03*2, .04*1 -> .02, .03, .06, .06 (monotone)
    adj = xai.holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])
    adj = xai.holm([0.5, np.nan, 0.6])
    assert np.isnan(adj[1]) and np.allclose(adj[[0, 2]], [1.0, 1.0])


def check_real_models():
    """weights/*.keras (if trained): layers named in meta.json, CAM resolution = internal size / 32 (resnet) or
    / 16 (vgg block5), CAMs not all zero, predictions equal the saved test predictions."""
    from src.config import OUTPUT_DIR, WEIGHTS_DIR
    from src.data import arrays_of, load_split
    found = [a for a in ("resnet50", "vgg16") if (WEIGHTS_DIR / f"{a}.keras").exists()]
    if not found:
        print("    (no trained ResNet50 / VGG16 in weights/: skipped)")
        return
    X, y = arrays_of(load_split("test"))
    idx = np.r_[0:8, len(X) - 8:len(X)]
    for arch in found:
        model, meta = xai.load_bundle(arch)
        probs = xai.batched_predict(model, X[idx], 8)
        ref = np.load(OUTPUT_DIR / "metrics" / f"{arch}_test_predictions.npz")
        assert np.array_equal(ref["y_true"], y), "test labels changed since training"
        diff = np.abs(probs - ref["probs"][idx]).max()
        assert diff < 1e-4, f"{arch}: predictions differ from the notebook by {diff}"
        stride = {"resnet50": 32, "vgg16": 16}[arch]
        for which, factor in (("last_conv", 1), ("alt_conv", 2)):
            cams = xai.compute_cams(xai.make_grad_model(model, meta, which), X[idx[:4]], probs[:4].argmax(1))
            side = meta["internal_size"] // stride * factor
            assert cams["Grad-CAM"].shape == (4, side, side), (arch, which, cams["Grad-CAM"].shape)
            assert all(cams[m].reshape(4, -1).max(1).min() > 0 for m in xai.METHODS), f"{arch} {which}: empty map"
        print(f"    {arch}: predictions match (max diff {diff:.1e}), maps {side // 2}x{side // 2} / {side}x{side}")
        del model


CHECKS = [check_gradcam_closed_form, check_batch_independence, check_upsample_and_mask, check_perturbation_curves,
          check_brain_first_baselines, check_randomize_restore, check_spearman, check_holm, check_real_models]


def main():
    failed = 0
    for check in CHECKS:
        try:
            check()
            print(f"PASS {check.__name__}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {check.__name__}")
            traceback.print_exc()
    print(f"{len(CHECKS) - failed}/{len(CHECKS)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
