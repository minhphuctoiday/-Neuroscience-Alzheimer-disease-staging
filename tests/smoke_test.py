"""Smoke tests for the unified pipeline: they check the CODE on a tiny fake dataset, not model quality.

    .venv/Scripts/python -m tests.smoke_test

Everything is written under .cache/smoke/ (git-ignored); the real split, weights and outputs are never touched.
Each check maps to a bug of the original notebooks (see log.md / the fix plan).
"""
import ast
import json
import os
import subprocess
import sys
import textwrap
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / ".cache" / "smoke"
os.environ.update(
    ALZ_SMOKE="1", MPLBACKEND="Agg", TF_CPP_MIN_LOG_LEVEL="2",
    ALZ_SPLIT_CSV=str(SMOKE / "split.csv"), ALZ_SPLIT_DIR=str(SMOKE / "Splitted"),
    ALZ_WEIGHTS_DIR=str(SMOKE / "weights"), ALZ_OUTPUT_DIR=str(SMOKE / "outputs"),
)
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

RAW = SMOKE / "raw" / "Dataset"
RAW_NAMES = {"Mild_Demented": "MildDemented", "Moderate_Demented": "ModerateDemented",  # Kaggle-style names:
             "Non_Demented": "NonDemented", "Very_Mild_Demented": "VeryMildDemented"}  # tests name mapping
PER_CLASS = 20  # -> 16 / 2 / 2


def make_fake_dataset():
    """Grayscale 128x128 JPGs: black background, a brain-like ellipse, a class-dependent bright blob."""
    import shutil
    if SMOKE.exists():
        shutil.rmtree(SMOKE)
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:128, :128]
    brain = ((yy - 64) / 55) ** 2 + ((xx - 64) / 45) ** 2 < 1
    for c, (canonical, raw_name) in enumerate(RAW_NAMES.items()):
        d = RAW / raw_name
        d.mkdir(parents=True)
        for i in range(PER_CLASS):
            img = np.where(brain, 90 + rng.normal(0, 20, (128, 128)), 0)
            cy, cx = 40 + 16 * c, 64
            img[(yy - cy) ** 2 + (xx - cx) ** 2 < 64] = 255
            Image.fromarray(np.clip(img, 0, 255).astype("uint8"), mode="L").save(d / f"{raw_name.lower()}_{i}.jpg")


# ------------------------------------------------------------------------------------------------- checks
def check_split():
    """bug 9: one split for everyone, reproducible, md5-verified, canonical class folder names."""
    cmd = [sys.executable, "-m", "src.split_data", "--data-dir", str(RAW.parent)]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    first = Path(os.environ["ALZ_SPLIT_CSV"]).read_bytes()
    Path(os.environ["ALZ_SPLIT_CSV"]).unlink()
    out = subprocess.run(cmd + ["--csv-only"], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert Path(os.environ["ALZ_SPLIT_CSV"]).read_bytes() == first, "split is not reproducible"
    from src.config import CLASS_NAMES, SPLIT_DIR
    for split, n in {"train": 16, "val": 2, "test": 2}.items():
        assert sorted(p.name for p in (SPLIT_DIR / split).iterdir()) == CLASS_NAMES
        assert all(len(list((SPLIT_DIR / split / c).iterdir())) == n for c in CLASS_NAMES), split


def check_loader():
    """bug 1: val/test unshuffled, class order explicit; class weights from the train split (bug 8)."""
    from src.config import CLASS_NAMES
    from src.data import class_counts, class_weights, labels_of, load_split
    y = labels_of(load_split("test"))
    assert list(y) == sorted(y) and np.bincount(y).tolist() == [2] * 4, y
    counts = class_counts("train")
    w = class_weights("balanced")
    for i, n in enumerate(counts):
        assert abs(w[i] * len(CLASS_NAMES) * n - counts.sum()) < 1e-6
    assert all(abs(v - np.sqrt(w[i])) < 1e-9 for i, v in class_weights("sqrt").items())


def check_cnn_rescale():
    """bug 5: pixels divided by 255 exactly once (inside the model)."""
    import tensorflow as tf
    from src.data import load_split
    from src.models import build_cnn
    cnn = build_cnn()
    x, _ = next(iter(load_split("test")))
    assert float(tf.reduce_max(x)) > 200, "loader must give raw 0..255 pixels"
    r = tf.keras.Model(cnn.input, cnn.get_layer("rescale").output)(x).numpy()
    assert r.min() >= 0 and 0.5 < r.max() <= 1.0, (r.min(), r.max())


def check_transfer(arch):
    """bugs 10 + 12 + ImageNet weights: our flat model == keras' canonical backbone(preprocess_input(x))."""
    import tensorflow as tf
    from src.data import load_split
    from src.models import BACKBONES, build_transfer, conv_and_output_model, feature_extractor
    app = {"resnet50": tf.keras.applications.resnet50, "vgg16": tf.keras.applications.vgg16}[arch]
    model = build_transfer(arch, head="compact", weights="imagenet")
    x, _ = next(iter(load_split("test")))
    x = x.numpy()
    pre = tf.keras.Model(model.input, model.get_layer("imagenet_preprocess").output)(x).numpy()
    assert np.abs(pre - app.preprocess_input(x.copy())).max() < 1e-3, "imagenet_preprocess != preprocess_input"
    ref = BACKBONES[arch]["app"](include_top=False, weights="imagenet", pooling="avg", input_shape=(128, 128, 3))
    ours = feature_extractor(model)(x).numpy()
    canonical = ref(app.preprocess_input(x.copy())).numpy()
    assert np.allclose(ours, canonical, rtol=1e-3, atol=1e-3), np.abs(ours - canonical).max()
    # bug 12: the last conv layer is reachable and differentiable w.r.t. the logits
    grad_model = conv_and_output_model(model, BACKBONES[arch]["last_conv"], "logits")
    with tf.GradientTape() as tape:
        conv, logits = grad_model(x[:2])
        score = logits[:, 0]
    g = tape.gradient(score, conv)
    expected = {"resnet50": (4, 4, 2048), "vgg16": (8, 8, 512)}[arch]
    assert tuple(conv.shape[1:]) == expected and g is not None and float(tf.reduce_max(tf.abs(g))) > 0
    for alt in (BACKBONES[arch]["alt_conv"],):
        model.get_layer(alt)
    # trainable state: backbone frozen, head trainable, preprocessing always frozen
    trainable = {l.name for l in model.layers if l.trainable and l.weights}
    assert trainable == {"head_dense", "logits"}, trainable
    return model


def check_head_cache(model):
    """stage 1 trains the head on cached GAP features: copying it into the full model must be exact."""
    from src.data import load_split
    from src.models import build_head_model, copy_weights_by_name, feature_extractor
    x, _ = next(iter(load_split("test")))
    head = build_head_model(model.get_layer("gap").output.shape[-1], "compact")
    head.get_layer("logits").set_weights([w + 0.1 for w in head.get_layer("logits").get_weights()])
    assert copy_weights_by_name(head, model) == 2
    a = model(x, training=False).numpy()
    b = head(feature_extractor(model)(x, training=False), training=False).numpy()
    assert np.allclose(a, b, atol=1e-5), np.abs(a - b).max()


def check_unfreeze():
    """stage 2 unfreezes only the top block (no BatchNorm), and a by-name snapshot restores stage-1 weights."""
    from src.models import build_transfer, unfreeze_top_block
    from src.train_utils import layer_weights, set_layer_weights
    import tensorflow as tf
    for arch, n in (("resnet50", 10), ("vgg16", 3)):  # conv5: 4 + 3 + 3 convs; block5: 3 convs
        model = build_transfer(arch, weights=None)
        snapshot = layer_weights(model)
        names = unfreeze_top_block(model, arch)
        assert len(names) == n, (arch, names)
        assert not any(isinstance(model.get_layer(nm), tf.keras.layers.BatchNormalization) for nm in names)
        assert not model.get_layer("imagenet_preprocess").trainable
        model.get_layer("logits").set_weights([w * 0 for w in model.get_layer("logits").get_weights()])
        set_layer_weights(model, snapshot)
        restored = layer_weights(model)
        assert all(all(np.array_equal(a, b) for a, b in zip(snapshot[k], restored[k])) for k in snapshot)


def check_train_eval_save():
    """bugs 1, 8, 11: fit with class_weight + best-epoch reload, evaluate()==predict(), .keras/.h5 reload."""
    import tensorflow as tf
    from src.config import EPOCHS, WEIGHTS_DIR
    from src.data import augment, class_weights, load_split
    from src.evaluate import compute_metrics, evaluate_model, predict_dataset
    from src.models import build_cnn
    from src.train_utils import fit_best, save_bundle
    cnn = build_cnn()
    cnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    fit_best(cnn, augment(load_split("train")), load_split("val"), "cnn_smoke", EPOCHS["cnn"], 2,
             class_weight=class_weights(), verbose=0)
    m = evaluate_model(cnn, load_split("test"), "cnn_smoke", n_boot=50)  # asserts evaluate() == predict()
    m_shuffled = compute_metrics(*predict_dataset(cnn, load_split("test", shuffle=True)), n_boot=0)
    assert abs(m["accuracy"] - m_shuffled["accuracy"]) < 1e-9, "same-pass labels must survive shuffling"
    meta = save_bundle(cnn, "cnn_smoke", layers={"features": "features", "last_conv": "last_conv"})
    assert meta["class_names"] and (WEIGHTS_DIR / "cnn_smoke.keras").exists()
    x, _ = next(iter(load_split("test")))
    np.save(SMOKE / "x.npy", x.numpy())
    np.save(SMOKE / "p.npy", cnn(x, training=False).numpy())
    code = textwrap.dedent(f"""
        import numpy as np, tensorflow as tf
        x = np.load(r"{SMOKE / 'x.npy'}"); p = np.load(r"{SMOKE / 'p.npy'}")
        for ext in ("keras", "h5"):
            m = tf.keras.models.load_model(r"{WEIGHTS_DIR}" + "/cnn_smoke." + ext, compile=False)
            d = np.abs(m.predict(x, verbose=0) - p).max()
            assert d < 1e-5, (ext, d)
        print("reload ok")
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)  # FRESH process
    assert out.returncode == 0 and "reload ok" in out.stdout, out.stderr[-2000:]
    return cnn


def check_transfer_save():
    """the flat transfer model (with imagenet_preprocess + Resizing) also round-trips through .keras and .h5."""
    import tensorflow as tf
    from src.config import WEIGHTS_DIR
    from src.models import build_transfer
    from src.train_utils import save_bundle
    model = build_transfer("resnet50", head="original", internal_size=160, weights=None)
    save_bundle(model, "resnet_smoke", layers={"last_conv": "conv5_block3_out", "logits": "logits"})
    x = np.random.default_rng(0).uniform(0, 255, (2, 128, 128, 3)).astype("float32")
    p = model(x, training=False).numpy()
    for ext in ("keras", "h5"):
        m = tf.keras.models.load_model(WEIGHTS_DIR / f"resnet_smoke.{ext}", compile=False)
        assert np.abs(m(x, training=False).numpy() - p).max() < 1e-4, ext
        m.get_layer("conv5_block3_out"), m.get_layer("logits"), m.get_layer("imagenet_preprocess")


def check_hybrid(cnn):
    """bugs 2, 3, 4, 6: trained CNN, penultimate 'features' (not softmax), aligned labels, no hard-coded sizes."""
    import xgboost as xgb
    from src.config import WEIGHTS_DIR
    from src.data import labels_of, load_split
    from src.hybrid import extract_features, feature_model, train_xgb
    fm = feature_model(cnn)
    F_tr, y_tr = extract_features(fm, load_split("train", shuffle=False))
    F_va, y_va = extract_features(fm, load_split("val"))
    assert F_tr.shape == (64, 32), F_tr.shape
    assert np.array_equal(F_tr, extract_features(fm, load_split("train", shuffle=False))[0]), "not deterministic"
    assert np.array_equal(y_tr, labels_of(load_split("train", shuffle=False)))
    clf, table = train_xgb(F_tr, y_tr, F_va, y_va, grid={"max_depth": [2], "learning_rate": [0.3]})
    assert clf.n_features_in_ == 32 and len(table) == 1
    clf.save_model(WEIGHTS_DIR / "xgb_smoke.json")
    clf2 = xgb.XGBClassifier()
    clf2.load_model(WEIGHTS_DIR / "xgb_smoke.json")
    assert np.allclose(clf.predict_proba(F_va), clf2.predict_proba(F_va)) and clf2.n_features_in_ == 32


def check_app_contract(cnn):
    """The App is NOT modified: its own preprocess_image() output must fit the new models' input contract,
    and the original App/model.h5 must still load and predict in this environment."""
    import tensorflow as tf
    src = (ROOT / "App" / "streamlit_app.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "preprocess_image")
    ns = {"np": np, "Image": Image}
    exec(compile(ast.Module([fn], []), "streamlit_app.py", "exec"), ns)
    from src.config import SPLIT_DIR
    img = Image.open(next((SPLIT_DIR / "test" / "Non_Demented").iterdir()))
    arr = ns["preprocess_image"](img)
    assert arr.shape == (1, 128, 128, 3) and arr.max() > 200, (arr.shape, arr.max())
    p_new = cnn.predict(arr.astype("float32"), verbose=0)
    p_app = tf.keras.models.load_model(ROOT / "App" / "model.h5", compile=False).predict(arr, verbose=0)
    assert p_new.shape == p_app.shape == (1, 4) and abs(p_new.sum() - 1) < 1e-4 and abs(p_app.sum() - 1) < 1e-4
    diff = subprocess.run(["git", "diff", "--quiet", "pre-fix-baseline", "--", "App"], cwd=ROOT)
    assert diff.returncode == 0, "App/ changed since pre-fix-baseline"


def main():
    import tensorflow as tf
    assert tf.__version__.startswith("2.15"), tf.__version__
    from src.config import seed_everything
    seed_everything()
    make_fake_dataset()
    checks = [("split (bug 9)", check_split), ("loader + class weights (bugs 1, 8)", check_loader),
              ("CNN rescale once (bug 5)", check_cnn_rescale), ("unfreeze top block", check_unfreeze)]
    state = {}
    checks += [
        ("ResNet50 preprocess/weights/Grad-CAM (bugs 10, 12)", lambda: state.update(resnet=check_transfer("resnet50"))),
        ("VGG16 preprocess/weights/Grad-CAM (bugs 10, 12)", lambda: check_transfer("vgg16")),
        ("cached head == full model", lambda: check_head_cache(state["resnet"])),
        ("train/eval/save/reload (bugs 1, 8, 11)", lambda: state.update(cnn=check_train_eval_save())),
        ("transfer model save/reload", check_transfer_save),
        ("hybrid features + XGBoost (bugs 2-6)", lambda: check_hybrid(state["cnn"])),
        ("App contract, App untouched", lambda: check_app_contract(state["cnn"])),
    ]
    failed = 0
    for name, fn in checks:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception:
            failed += 1
            print(f"FAIL  {name}\n{traceback.format_exc()}")
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
