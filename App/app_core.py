"""Logic of the Streamlit app: image preparation, the four pipeline models, heatmaps and the dashboard data.

No Streamlit import here, so everything can be tested on its own (tests/app_test.py). The models, the data split
and the metrics all come from the training pipeline (src/, weights/, outputs/); nothing here trains or saves a model.

Models (docs/MODEL_CONTRACT.md): input float32 RGB 128x128, raw pixels 0..255, preprocessing inside the model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402  (the repo root must be importable before `src`)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402

from src import xai  # noqa: E402
from src.config import (CLASS_NAMES, IMG_EXTENSIONS, IMG_SIZE, ORDINAL_ORDER, OUTPUT_DIR,  # noqa: E402
                        SPLIT_CSV, SPLIT_DIR, WEIGHTS_DIR)

# ---------------------------------------------------------------------------------------------- classes
SHORT = {"Non_Demented": "Non", "Very_Mild_Demented": "Very mild", "Mild_Demented": "Mild",
         "Moderate_Demented": "Moderate"}
VIETNAMESE = {"Non_Demented": "không sa sút trí tuệ", "Very_Mild_Demented": "rất nhẹ",
              "Mild_Demented": "nhẹ", "Moderate_Demented": "trung bình"}
ORDER = [CLASS_NAMES.index(c) for c in ORDINAL_ORDER]  # display order: Non -> Very mild -> Mild -> Moderate


def class_label(idx: int) -> str:
    return SHORT[CLASS_NAMES[idx]]


# ---------------------------------------------------------------------------------------------- models
@dataclass(frozen=True)
class ModelSpec:
    key: str             # name in weights/ and outputs/metrics/
    label: str
    files: tuple         # files needed in weights/
    methods: tuple       # heatmap methods, the recommended one first
    note: str


MODELS = (
    ModelSpec("cnn", "CNN", ("cnn.keras", "cnn.meta.json"), ("Grad-CAM", "Grad-CAM++"),
              "CNN tự xây, ảnh 128 px"),
    ModelSpec("cnn_xgb", "CNN + XGBoost", ("cnn.keras", "cnn.meta.json", "xgb.json", "xgb.meta.json"),
              ("SHAP-CAM", "Eigen-CAM"), "32 đặc trưng của CNN → XGBoost"),
    ModelSpec("resnet50", "ResNet50", ("resnet50.keras", "resnet50.meta.json"), ("Grad-CAM", "Grad-CAM++"),
              "ImageNet, phóng lên 224 px bên trong mô hình, fine-tune block cuối"),
    ModelSpec("vgg16", "VGG16", ("vgg16.keras", "vgg16.meta.json"), ("Grad-CAM", "Grad-CAM++"),
              "ImageNet, phóng lên 224 px bên trong mô hình, fine-tune block cuối"),
)
SPECS = {m.key: m for m in MODELS}


def missing_files(key: str, weights_dir: Path = None) -> list:
    weights_dir = Path(weights_dir or WEIGHTS_DIR)
    return [f for f in SPECS[key].files if not (weights_dir / f).exists()]


def available_models(weights_dir: Path = None) -> list:
    return [m.key for m in MODELS if not missing_files(m.key, weights_dir)]


class _SoftmaxDenseLogits:
    """Grad-CAM model for the CNN: its last layer 'probs' is Dense + softmax, with no separate 'logits' layer, so
    the logits are recomputed from the layer's input and weights (gradients of the softmax saturate at p ~ 1)."""

    def __init__(self, model, conv: str, out: str = "probs"):
        dense = model.get_layer(out)
        self.base = tf.keras.Model(model.inputs, [model.get_layer(conv).output, dense.input])
        self.kernel, self.bias = dense.kernel, dense.bias

    def __call__(self, x, training=False):
        A, h = self.base(x, training=training)
        return A, tf.matmul(h, self.kernel) + self.bias


class KerasPredictor:
    """CNN, ResNet50 or VGG16: probabilities, Grad-CAM and Grad-CAM++ (src/xai.py, same code as T07/T08)."""

    def __init__(self, key: str, weights_dir: Path = None):
        self.spec = SPECS[key]
        self.model, self.meta = xai.load_bundle(key, weights_dir)  # checks class order + data split md5
        layers = self.meta["layers"]
        if "logits" in layers:
            self.grad_model = xai.make_grad_model(self.model, self.meta, "last_conv")
        else:
            self.grad_model = _SoftmaxDenseLogits(self.model, layers["last_conv"])
        self.batch = 16 if self.meta.get("internal_size", 128) > 128 else 64

    def predict(self, X) -> np.ndarray:
        return xai.batched_predict(self.model, np.asarray(X, "float32"), self.batch)

    def explain(self, x, cls: int) -> dict:
        """{method: (128, 128) map in [0, 1]} for class `cls` of one image."""
        cams = xai.compute_cams(self.grad_model, np.asarray(x, "float32")[None], [int(cls)], batch=1)
        return {m: xai.upsample(cams[m])[0] for m in xai.METHODS}


class HybridPredictor:
    """CNN features -> XGBoost. Heatmaps as in T09 (xai_hybrid/hybrid_xai.ipynb, Tung): SHAP-CAM (SHAP values of the
    XGBoost features, projected on the image with each feature's Grad-CAM) and Eigen-CAM (class-agnostic)."""

    TOP_K = 10  # as in the T09 notebook: features with the largest |SHAP| get a Grad-CAM

    def __init__(self, weights_dir: Path = None):
        import xgboost as xgb
        weights_dir = Path(weights_dir or WEIGHTS_DIR)
        self.spec = SPECS["cnn_xgb"]
        self.cnn, self.meta = xai.load_bundle("cnn", weights_dir)
        xmeta = json.loads((weights_dir / "xgb.meta.json").read_text(encoding="utf-8"))
        assert xmeta["split_csv_md5"] == self.meta["split_csv_md5"], "xgb.json and cnn.keras come from different splits"
        assert xmeta["class_names"] == CLASS_NAMES, xmeta["class_names"]
        self.clf = xgb.XGBClassifier()
        self.clf.load_model(weights_dir / "xgb.json")
        layers = self.meta["layers"]
        self.extractor = tf.keras.Model(self.cnn.inputs, [self.cnn.get_layer(layers["last_conv"]).output,
                                                          self.cnn.get_layer(xmeta["feature_layer"]).output])
        self._explainer = None

    def features(self, X):
        A, F = [], []
        for i in range(0, len(X), 64):
            a, f = self.extractor(np.asarray(X[i:i + 64], "float32"), training=False)
            A.append(a.numpy()); F.append(f.numpy().reshape(len(f), -1))
        return np.concatenate(A), np.concatenate(F)

    def predict(self, X) -> np.ndarray:
        return self.clf.predict_proba(self.features(X)[1])

    @property
    def explainer(self):
        if self._explainer is None:
            import shap
            self._explainer = shap.TreeExplainer(self.clf)
        return self._explainer

    def shap_values(self, F) -> np.ndarray:
        """(n_features, n_classes) for one image, in log-odds."""
        sv = self.explainer.shap_values(F)
        if isinstance(sv, list):  # older shap: one array per class
            sv = np.stack(sv, axis=-1)
        return np.asarray(sv)[0]

    def _feature_gradcams(self, x, feat_idx):
        xt = tf.convert_to_tensor(np.asarray(x, "float32")[None])
        with tf.GradientTape(persistent=True) as tape:
            A, F = self.extractor(xt, training=False)
            targets = [F[0, int(j)] for j in feat_idx]
        cams = []
        for t in targets:
            g = tape.gradient(t, A)[0]
            w = tf.reduce_mean(g, axis=(0, 1))
            cam = tf.nn.relu(tf.reduce_sum(A[0] * w, -1)).numpy()
            cams.append(cam / (cam.max() + 1e-8))
        del tape
        return np.stack(cams)

    @staticmethod
    def eigen_cam(A):
        """First principal component of the last-conv activations (H, W, K), sign fixed to follow the mean."""
        H, W, K = A.shape
        M = A.reshape(-1, K) - A.reshape(-1, K).mean(0)
        if not M.any():
            return np.zeros((H, W))
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        cam = (M @ Vt[0]).reshape(H, W)
        if np.sum(cam * (A.mean(-1) - A.mean())) < 0:
            cam = -cam
        return np.maximum(cam, 0)

    def explain(self, x, cls: int) -> dict:
        A, F = self.features(np.asarray(x, "float32")[None])
        phi = self.shap_values(F)[:, int(cls)]
        top = np.argsort(-np.abs(phi))[:self.TOP_K]
        shap_cam = (phi[top][:, None, None] * self._feature_gradcams(x, top)).sum(0)
        return {"SHAP-CAM": xai.upsample(np.maximum(shap_cam, 0)[None])[0],   # the part FOR the class
                "Eigen-CAM": xai.upsample(self.eigen_cam(A[0])[None])[0]}


def load_predictor(key: str, weights_dir: Path = None):
    return HybridPredictor(weights_dir) if key == "cnn_xgb" else KerasPredictor(key, weights_dir)


# ---------------------------------------------------------------------------------------------- images
@dataclass
class InputImage:
    name: str
    x: np.ndarray                  # float32 (128, 128, 3), 0..255: exactly what the models receive
    label: int | None = None       # true class, when known
    label_source: str | None = None
    notes: tuple = ()              # what had to change for the image to fit the models
    original_size: tuple = (128, 128)


def prepare_image(data: bytes, name: str, label: int = None, label_source: str = None) -> InputImage:
    """Bytes of a JPEG / PNG / BMP / GIF -> model input, the same way the training pipeline reads the dataset
    (tf.io.decode_image + bilinear resize, as tf.keras.utils.image_dataset_from_directory does)."""
    img = tf.io.decode_image(data, channels=3, expand_animations=False)
    h, w = int(img.shape[0]), int(img.shape[1])
    arr = img.numpy().astype(int)
    notes = []
    x = tf.cast(img, tf.float32)
    channel_gap = int(np.abs(arr - arr[..., :1]).max()) if arr.size else 0
    if channel_gap > 0:  # the models were trained on grey MRI (3 identical channels)
        x = tf.image.grayscale_to_rgb(tf.image.rgb_to_grayscale(x))
        if channel_gap > 8:
            notes.append("ảnh màu: đã chuyển sang ảnh xám")
    if (h, w) != tuple(IMG_SIZE):
        notes.append(f"kích thước {w}×{h}: đã đổi về 128×128")
    x = tf.image.resize(x, IMG_SIZE, method="bilinear").numpy()  # identity at 128x128, like the pipeline
    return InputImage(name, x.astype("float32"), label, label_source, tuple(notes), (w, h))


_FILENAME_PREFIXES = (("verymild", "Very_Mild_Demented"), ("very_mild", "Very_Mild_Demented"),
                      ("moderate", "Moderate_Demented"), ("mild", "Mild_Demented"), ("non", "Non_Demented"))


def label_from_filename(name: str):
    """Class index from the dataset's file names (non_12.jpg, verymild_3.jpg, mild_7.jpg, moderate_2.jpg)."""
    stem = Path(name).name.lower()
    for prefix, cls in _FILENAME_PREFIXES:
        if stem.startswith(prefix):
            return CLASS_NAMES.index(cls)
    return None


def test_files(split_dir: Path = None) -> dict:
    """{class index: sorted image paths} of the TEST split (images no model was trained or tuned on)."""
    split_dir = Path(split_dir or SPLIT_DIR)
    out = {}
    for i, c in enumerate(CLASS_NAMES):
        folder = split_dir / "test" / c
        out[i] = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTENSIONS) if folder.exists() else []
    return out


def sample_test_images(per_class: int, seed: int, split_dir: Path = None) -> list:
    rng = np.random.default_rng(seed)
    images = []
    for c, files in ((c, test_files(split_dir)[c]) for c in ORDER):
        for p in sorted(rng.choice(files, min(per_class, len(files)), replace=False)) if files else []:
            images.append(prepare_image(Path(p).read_bytes(), Path(p).name, c, "thư mục tập test"))
    return images


# ---------------------------------------------------------------------------------------------- heatmap display
HEAT_RGB = np.array([0xEC, 0x46, 0x47]) / 255.0  # one hue, transparent -> opaque with the map value


def overlay(x, cam, strength: float = 0.65) -> np.ndarray:
    """RGB float image in [0, 1]: the grey MRI, tinted red where the map is high (no rainbow colour map)."""
    grey = np.asarray(x, "float32")[..., :3] / 255.0
    a = strength * np.clip(np.asarray(cam, "float32"), 0, 1)[..., None]
    return np.clip((1 - a) * grey + a * HEAT_RGB, 0, 1)


# ---------------------------------------------------------------------------------------------- dashboard data
METRIC_LABELS = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy", "macro_f1": "Macro-F1",
                 "qwk": "QWK", "mcc": "MCC", "roc_auc_ovr_macro": "ROC-AUC"}


def load_metrics(split: str = "test", output_dir: Path = None) -> dict:
    output_dir = Path(output_dir or OUTPUT_DIR)
    out = {}
    for m in MODELS:
        p = output_dir / "metrics" / f"{m.key}_{split}.json"
        if p.exists():
            out[m.key] = json.loads(p.read_text(encoding="utf-8"))
    return out


def load_predictions(split: str = "test", output_dir: Path = None) -> dict:
    output_dir = Path(output_dir or OUTPUT_DIR)
    out = {}
    for m in MODELS:
        p = output_dir / "metrics" / f"{m.key}_{split}_predictions.npz"
        if p.exists():
            z = np.load(p)
            out[m.key] = (z["y_true"], z["probs"])
    return out


def metrics_frame(metrics: dict) -> pd.DataFrame:
    """One row per model, one column per metric (+ 95% CI bounds where available)."""
    rows = []
    for key, m in metrics.items():
        row = {"key": key, "Mô hình": SPECS[key].label, "n": m.get("n")}
        for k, label in METRIC_LABELS.items():
            row[label] = m.get(k)
            ci = m.get("ci95", {}).get(k)
            row[f"{label} low"], row[f"{label} high"] = (ci if ci else (None, None))
        rows.append(row)
    return pd.DataFrame(rows)


def per_class_frame(metrics: dict, field: str = "recall") -> pd.DataFrame:
    rows = []
    for key, m in metrics.items():
        for c in ORDER:
            pc = m["per_class"][CLASS_NAMES[c]]
            rows.append({"Mô hình": SPECS[key].label, "Lớp": class_label(c), field: pc[field],
                         "n": int(pc["support"])})
    return pd.DataFrame(rows)


def confusion_frame(y_true, probs) -> pd.DataFrame:
    """Long format, display order, rows normalised by the true class."""
    pred = np.asarray(probs).argmax(1)
    rows = []
    for t in ORDER:
        n_t = int((y_true == t).sum())
        for p in ORDER:
            n = int(((y_true == t) & (pred == p)).sum())
            rows.append({"Thật": class_label(t), "Dự đoán": class_label(p), "n": n, "n lớp": n_t,
                         "tỉ lệ": n / n_t if n_t else 0.0})
    return pd.DataFrame(rows)


def mcnemar_frame(predictions: dict) -> pd.DataFrame:
    from itertools import combinations
    from src.evaluate import mcnemar
    keys = [m.key for m in MODELS if m.key in predictions]
    rows = []
    for a, b in combinations(keys, 2):
        ya, pa = predictions[a]
        yb, pb = predictions[b]
        if not np.array_equal(ya, yb):
            continue
        r = mcnemar(ya, pa.argmax(1), pb.argmax(1))
        rows.append({"So sánh": f"{SPECS[a].label} vs {SPECS[b].label}", "Chỉ A đúng": r["a_right_b_wrong"],
                     "Chỉ B đúng": r["a_wrong_b_right"], "p": r["p_value"]})
    df = pd.DataFrame(rows)
    if len(df):
        df["p (Holm)"] = xai.holm(df["p"].to_numpy())
    return df


# final training runs: (log file, stage) in order; the transfer models = head on cached features, then fine-tune
TRAINING_LOGS = {
    "cnn": [("cnn.csv", "train")],
    "resnet50": [("resnet50_224_original_head.csv", "head"), ("resnet50_finetune.csv", "fine-tune")],
    "vgg16": [("vgg16_224_original_head.csv", "head"), ("vgg16_finetune.csv", "fine-tune")],
}


def training_curves(key: str, output_dir: Path = None) -> pd.DataFrame:
    """Long format: epoch (continuous over stages), stage, metric (loss / accuracy), set (train / val), value."""
    output_dir = Path(output_dir or OUTPUT_DIR)
    frames, offset = [], 0
    for fname, stage in TRAINING_LOGS.get(key, []):
        p = output_dir / "logs" / fname
        if not p.exists():
            return pd.DataFrame()
        log = pd.read_csv(p)
        log["epoch"] = log["epoch"] + offset + 1
        offset = int(log["epoch"].max())
        for metric in ("loss", "accuracy"):
            for subset, col in (("train", metric), ("val", f"val_{metric}")):
                frames.append(pd.DataFrame({"epoch": log["epoch"], "stage": stage, "metric": metric,
                                            "set": subset, "value": log[col]}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def selection_tables(output_dir: Path = None, weights_dir: Path = None) -> dict:
    """How each configuration was chosen ON VALIDATION (test never used for choices)."""
    output_dir, weights_dir = Path(output_dir or OUTPUT_DIR), Path(weights_dir or WEIGHTS_DIR)
    out = {}
    p = output_dir / "ablation" / "cnn_ablation.json"
    if p.exists():
        out["cnn"] = pd.DataFrame(json.loads(p.read_text(encoding="utf-8")))
    for key in ("resnet50", "vgg16"):
        p = output_dir / "metrics" / f"{key}_stage1_selection.csv"
        if p.exists():
            out[key] = pd.read_csv(p)
    p = weights_dir / "xgb.meta.json"
    if p.exists():
        out["cnn_xgb"] = pd.DataFrame([json.loads(p.read_text(encoding="utf-8"))["params"]])
    return out


def xai_summary(output_dir: Path = None) -> dict:
    """T07/T08 summary (outputs/xai/gradcam/summary.csv) and T09 faithfulness (xai_hybrid/outputs/)."""
    output_dir = Path(output_dir or OUTPUT_DIR)
    out = {}
    p = output_dir / "xai" / "gradcam" / "summary.csv"
    if p.exists():
        out["gradcam"] = pd.read_csv(p)
    p = ROOT / "xai_hybrid" / "outputs" / "faithfulness.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        out["hybrid"] = pd.DataFrame(d["rows"])
        out["hybrid_tests"] = pd.DataFrame(d["tests"])
    return out


def method_reliability(summary: dict) -> dict:
    """{(model key, method): (status, short, detail)} from the measured XAI checks (docs/XAI.md).
    status: "ok" (passes the checks), "bad" (fails them), "info" (works but class-agnostic), "untested"."""
    out = {}
    g = summary.get("gradcam")
    for key in ("resnet50", "vgg16"):
        rows = g[g["model"] == SPECS[key].label] if g is not None else []
        for method in ("Grad-CAM", "Grad-CAM++"):
            r = rows[rows["method"] == method] if len(rows) else []
            if not len(r):
                out[key, method] = ("untested", "chưa có kết quả kiểm tra", "Chưa chạy notebook xai_gradcam (T07/T08).")
                continue
            r = r.iloc[0]
            sanity, sens = float(r["sanity: after all 3 stages"]), float(r["class sensitivity: predicted vs runner-up"])
            faith = (f"Xóa/chèn dần vùng ảnh theo heatmap: không tốt hơn vùng ngẫu nhiên (Holm p xóa / chèn = "
                     f"{r['holm p vs random regions (del / ins)']}).")
            if sanity < 0.3 and sens < 0.5:
                out[key, method] = ("ok", "qua sanity check, đổi theo lớp",
                                    f"Xáo trộn trọng số 3 tầng cuối thì heatmap đổi hẳn (Spearman ρ = {sanity:.2f}, "
                                    f"gần 0 là tốt). Heatmap lớp dự đoán và lớp đứng thứ hai khác nhau "
                                    f"(ρ = {sens:.2f}). {faith}")
            else:
                out[key, method] = ("bad", "không qua sanity check",
                                    f"Xáo trộn trọng số 3 tầng cuối mà heatmap gần như giữ nguyên (ρ = {sanity:.2f}); "
                                    f"heatmap của các lớp gần như giống nhau (ρ = {sens:.2f}). Nó chủ yếu vẽ lại "
                                    f"độ kích hoạt trung bình của tầng conv, không giải thích lớp được chọn. {faith}")
    for method in ("Grad-CAM", "Grad-CAM++"):
        out["cnn", method] = ("untested", "chưa kiểm tra trên CNN",
                              "Cùng mã với T07/T08, nhưng các kiểm tra độ tin cậy mới chạy trên ResNet50 và VGG16"
                              + (" (ở đó Grad-CAM++ không qua sanity check)." if method == "Grad-CAM++" else "."))
    h, t = summary.get("hybrid"), summary.get("hybrid_tests")
    if h is not None and t is not None:
        auc = h.set_index("map")["insertion AUC (higher better)"]

        def p(test, comp):
            r = t[(t["test"] == test) & (t["comparison"] == comp)]
            return float(r["holm p"].iloc[0]) if len(r) else float("nan")

        for method, status, short in (("SHAP-CAM", "ok", "tốt hơn ngẫu nhiên khi chèn vùng ảnh"),
                                      ("Eigen-CAM", "info", "giống nhau cho mọi lớp")):
            ins, dele = p("insertion", f"{method} vs Random regions"), p("deletion", f"{method} vs Random regions")
            detail = (f"Chèn dần vùng ảnh theo heatmap: AUC {auc[method]:.3f} so với {auc['Random regions']:.3f} của "
                      f"vùng ngẫu nhiên (Holm p = {ins:.1g}). Xóa dần vùng ảnh: không khác ngẫu nhiên "
                      f"(Holm p = {dele:.2g}).")
            if method == "Eigen-CAM":
                detail = ("Thành phần chính thứ nhất của tầng conv cuối: không dùng lớp nào, nên cả 4 lớp có cùng "
                          "một bản đồ. " + detail)
            out["cnn_xgb", method] = (status if ins < 0.05 or method == "Eigen-CAM" else "untested", short, detail)
    else:
        for method in ("SHAP-CAM", "Eigen-CAM"):
            out["cnn_xgb", method] = ("untested", "chưa có kết quả kiểm tra", "Chưa chạy notebook xai_hybrid (T09).")
    return out


def split_is_current() -> bool:
    """The committed split file exists (models check its md5 when they load)."""
    return Path(SPLIT_CSV).exists()
