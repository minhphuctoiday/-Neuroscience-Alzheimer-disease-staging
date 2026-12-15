"""Tests for the Streamlit app (App/app_core.py, App/charts.py, App/streamlit_app.py).

Run in the APP environment (App/requirements.txt), not in .venv:
    .cache/app-venv/Scripts/python -m tests.app_test

Read-only for the project: the real models are only loaded, nothing is written. Checks that need the trained
weights, the split folders or the saved outputs are skipped (and say so) when those files are missing.
"""
import io
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "App"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import app_core as core  # noqa: E402
import charts  # noqa: E402
from src.config import CLASS_NAMES, OUTPUT_DIR, SPLIT_DIR  # noqa: E402


class Skip(Exception):
    pass


def png(arr, mode=None) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(arr, "uint8"), mode).save(buf, format="PNG")
    return buf.getvalue()


_MODELS = {}


def predictor(key):
    if key not in _MODELS:
        _MODELS[key] = core.load_predictor(key)
    return _MODELS[key]


def first_test_batch(n=32):
    """The first n test images in pipeline order (class by class, file names sorted), read by BOTH loaders."""
    from src.data import load_split
    if not (SPLIT_DIR / "test").exists():
        raise Skip("no data/Splitted/test")
    X, y = next(iter(load_split("test", batch_size=n, shuffle=False)))
    first_class = CLASS_NAMES[0]
    files = sorted(p for p in (SPLIT_DIR / "test" / first_class).iterdir() if p.suffix.lower() in
                   core.IMG_EXTENSIONS)[:n]
    assert (np.asarray(y) == 0).all() and len(files) == n, "first batch should be the first class"
    return X.numpy(), files


# ------------------------------------------------------------------------------------------------- images
def check_prepare_image_synthetic():
    rng = np.random.default_rng(0)
    g = rng.integers(0, 256, (128, 128), dtype=np.uint8)
    im = core.prepare_image(png(g), "non_1.png")
    assert im.x.shape == (128, 128, 3) and im.x.dtype == np.float32
    assert np.array_equal(im.x[..., 0], g.astype("float32")) and not im.notes, im.notes
    assert np.array_equal(im.x[..., 0], im.x[..., 2])

    rgba = np.dstack([g, g, g, np.full_like(g, 255)])              # grey with alpha: no visible change
    im = core.prepare_image(png(rgba, "RGBA"), "a.png")
    assert np.array_equal(im.x[..., 0], g.astype("float32")) and not im.notes, im.notes

    colour = np.dstack([g, g // 2, 255 - g])[:100, :90]            # colour + another size
    im = core.prepare_image(png(colour), "photo.png")
    assert im.x.shape == (128, 128, 3) and im.original_size == (90, 100)
    assert np.array_equal(im.x[..., 0], im.x[..., 1]), "colour must be turned to grey"
    assert any("xám" in n for n in im.notes) and any("90×100" in n for n in im.notes), im.notes


def check_prepare_image_matches_pipeline():
    X, files = first_test_batch()
    A = np.stack([core.prepare_image(p.read_bytes(), p.name).x for p in files])
    diff = float(np.abs(A - X).max())
    assert diff == 0.0, f"app pixels differ from the training pipeline by {diff}"


def check_label_from_filename():
    cases = {"non_12.jpg": "Non_Demented", "verymild_3.jpg": "Very_Mild_Demented",
             "very_mild_3.png": "Very_Mild_Demented", "mild_7.jpg": "Mild_Demented",
             "moderate_2.jpg": "Moderate_Demented", "Mild_104.JPG": "Mild_Demented", "scan.png": None}
    for name, cls in cases.items():
        got = core.label_from_filename(name)
        assert got == (CLASS_NAMES.index(cls) if cls else None), (name, got)


def check_sample_test_images():
    if not (SPLIT_DIR / "test").exists():
        raise Skip("no data/Splitted/test")
    a, b = core.sample_test_images(2, 0), core.sample_test_images(2, 0)
    assert [i.name for i in a] == [i.name for i in b], "same seed, other images"
    assert [i.label for i in a] == [c for c in core.ORDER for _ in range(2)]
    assert all(core.label_from_filename(i.name) == i.label for i in a), "label from the folder != file name"


def check_overlay():
    x = np.full((128, 128, 3), 100, "float32")
    cam = np.zeros((128, 128)); cam[0, 0] = 1
    o = core.overlay(x, cam, 1.0)
    assert o.shape == (128, 128, 3) and 0 <= o.min() and o.max() <= 1
    assert np.allclose(o[1, 1], 100 / 255) and np.allclose(o[0, 0], core.HEAT_RGB)


# ------------------------------------------------------------------------------------------------- models
def check_predictions_match_saved():
    avail = core.available_models()
    if not avail:
        raise Skip("no weights")
    X, files = first_test_batch()
    A = np.stack([core.prepare_image(p.read_bytes(), p.name).x for p in files])
    for key in avail:
        p = OUTPUT_DIR / "metrics" / f"{key}_test_predictions.npz"
        if not p.exists():
            print(f"      {key}: no saved predictions, skipped")
            continue
        saved = np.load(p)["probs"][:len(A)]
        got = predictor(key).predict(A)
        diff = float(np.abs(got - saved).max())
        print(f"      {key}: max |app - saved| = {diff:.1e}")
        assert diff < 1e-4, (key, diff)


def check_cnn_logits_wrapper():
    if "cnn" not in core.available_models():
        raise Skip("no weights/cnn.keras")
    import tensorflow as tf
    pr = predictor("cnn")
    x = np.random.default_rng(1).uniform(0, 255, (4, 128, 128, 3)).astype("float32")
    _, logits = pr.grad_model(tf.constant(x))
    diff = float(np.abs(tf.nn.softmax(logits).numpy() - pr.predict(x)).max())
    assert diff < 1e-5, diff


def check_explain_maps():
    avail = core.available_models()
    if not avail:
        raise Skip("no weights")
    x = core.prepare_image(png(np.random.default_rng(2).integers(0, 256, (128, 128))), "x.png").x
    for key in avail:
        maps = predictor(key).explain(x, 0)
        assert set(maps) == set(core.SPECS[key].methods), (key, list(maps))
        for m, cam in maps.items():
            assert cam.shape == (128, 128) and np.isfinite(cam).all(), (key, m)
            assert cam.min() >= 0 and cam.max() <= 1 + 1e-6, (key, m, cam.min(), cam.max())


# ------------------------------------------------------------------------------------------------- dashboard
def check_dashboard_data():
    metrics = core.load_metrics("test")
    if not metrics:
        raise Skip("no outputs/metrics")
    frame = core.metrics_frame(metrics)
    assert len(frame) == len(metrics) and frame["Accuracy"].between(0, 1).all()
    pc = core.per_class_frame(metrics)
    assert len(pc) == 4 * len(metrics) and pc["recall"].between(0, 1).all()
    preds = core.load_predictions("test")
    for key, (y, p) in preds.items():
        cf = core.confusion_frame(y, p)
        assert np.allclose(cf.groupby("Thật")["tỉ lệ"].sum(), 1), key
        assert cf["n"].sum() == len(y)
        acc = float((p.argmax(1) == y).mean())
        assert abs(acc - metrics[key]["accuracy"]) < 1e-9, (key, acc, metrics[key]["accuracy"])
    mc = core.mcnemar_frame(preds)
    assert len(mc) == len(preds) * (len(preds) - 1) // 2 and mc["p (Holm)"].between(0, 1).all()
    for key in core.TRAINING_LOGS:
        tc = core.training_curves(key)
        if len(tc):
            assert set(tc["set"]) == {"train", "val"}
            for _, g in tc.groupby(["metric", "set"]):
                assert g["epoch"].is_unique and g["epoch"].is_monotonic_increasing, key  # stages run on
    rel = core.method_reliability(core.xai_summary())
    for m in core.MODELS:
        for method in m.methods:
            assert (m.key, method) in rel, (m.key, method)
            assert rel[m.key, method][0] in {"ok", "bad", "info", "untested"}


def check_charts_build():
    """Every chart must serialise to a valid Vega-Lite spec (Altair validates the schema)."""
    import pandas as pd
    order = [core.class_label(c) for c in core.ORDER]
    df = pd.DataFrame([{"Mô hình": "CNN", "Lớp": c, "p": 0.25} for c in order])
    charts.styled(charts.probability_heatmap(df, order, ["CNN"])).to_dict()
    metrics = core.load_metrics("test")
    if metrics:
        frame = core.metrics_frame(metrics)
        charts.styled(charts.ci_dots(frame, "Accuracy", list(frame["Mô hình"]), 0.9)).to_dict()
        pc = core.per_class_frame(metrics)
        charts.styled(charts.class_metric_heatmap(pc, "recall", order, list(frame["Mô hình"]))).to_dict()
    for key, (y, p) in core.load_predictions("test").items():
        charts.styled(charts.confusion_heatmap(core.confusion_frame(y, p), order, key)).to_dict()
    for key in core.TRAINING_LOGS:
        tc = core.training_curves(key)
        if len(tc):
            for metric in ("loss", "accuracy"):
                charts.styled(charts.training_chart(tc[tc["metric"] == metric], metric, metric,
                                                    [(5, "fine-tune")], 3)).to_dict()


# ------------------------------------------------------------------------------------------------- the app
def check_streamlit_pages():
    """The three pages run without an exception: uploads (one coloured image without a label + real test
    images), random test images, the heatmap page with comparison methods, and the dashboard."""
    if not core.available_models():
        raise Skip("no weights")
    from streamlit.testing.v1 import AppTest
    from streamlit.util import calc_hash

    def run(at, what):
        at.run()
        errs = [e.value for e in at.exception]
        assert not errs, f"{what}: {errs}"

    at = AppTest.from_file(str(ROOT / "App" / "streamlit_app.py"), default_timeout=600)
    run(at, "start")
    assert at.title[0].value.startswith("Dự đoán"), at.title[0].value
    up = at.sidebar.file_uploader(key="files")
    colour = np.dstack([np.full((60, 80), 200), np.zeros((60, 80)), np.zeros((60, 80))])
    up.upload("photo.png", png(colour), "image/png")
    if (SPLIT_DIR / "test").exists():
        for c in ("Non_Demented", "Mild_Demented"):
            f = sorted((SPLIT_DIR / "test" / c).iterdir())[0]
            up.upload(f.name, f.read_bytes(), "image/jpeg")
    run(at, "upload")
    table = at.dataframe[-1].value
    assert len(table) == len(up.value), (len(table), len(up.value))
    assert table.loc[table["Tên file"] == "photo.png", "Nhãn thật"].item() == "—"

    at.sidebar.radio(key="source").set_value("sample")
    run(at, "sample mode")
    n = len(at.dataframe[-1].value)
    assert n == 2 * 4, n
    assert len(at.metric) == len(core.available_models()), [m.label for m in at.metric]

    at._page_hash = calc_hash("heatmap")  # what a click on the top navigation does
    run(at, "heatmap page")
    assert any("không chỉ ra nguyên nhân" in w.value for w in at.warning), "the 'not a cause' warning is missing"
    at.toggle(key="xai_compare").set_value(True)
    run(at, "comparison methods")
    at.radio(key="xai_target").set_value("fixed")
    at.selectbox(key="xai_cls").set_value(core.ORDER[-1])
    run(at, "fixed class")

    at.selectbox(key="xai_img").set_value(5)
    run(at, "choose image 5")
    at._page_hash = calc_hash("du-doan")
    run(at, "back to the prediction page")
    at._page_hash = calc_hash("heatmap")
    run(at, "heatmap page again")
    assert at.selectbox(key="xai_img").value == 5, "a visit to the prediction page changed the heatmap image"
    at.query_params["img"] = "3"  # what the link on the prediction page sends
    run(at, "heatmap page from the link")
    assert at.selectbox(key="xai_img").value == 3, "the link did not open its image"

    at._page_hash = calc_hash("ket-qua")
    run(at, "dashboard")
    for split in ("val", "test"):
        at.segmented_control(key="dash_split").set_value(split)
        run(at, f"dashboard {split}")


CHECKS = [check_prepare_image_synthetic, check_prepare_image_matches_pipeline, check_label_from_filename,
          check_sample_test_images, check_overlay, check_predictions_match_saved, check_cnn_logits_wrapper,
          check_explain_maps, check_dashboard_data, check_charts_build, check_streamlit_pages]


def main():
    failed = skipped = 0
    for check in CHECKS:
        try:
            check()
            print(f"PASS {check.__name__}")
        except Skip as s:
            skipped += 1
            print(f"SKIP {check.__name__}: {s}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {check.__name__}")
            traceback.print_exc()
    print(f"{len(CHECKS) - failed - skipped}/{len(CHECKS)} passed, {skipped} skipped")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
