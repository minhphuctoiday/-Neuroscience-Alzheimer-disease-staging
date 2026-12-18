"""External test: the four trained models on people they cannot have seen.

The project's own test set shares people with the training set (the 6,400 images are 32 slices per person, split
image by image), so its accuracy says little about new patients. This script scores the models on another cohort.

Data: Besga et al. (2020), https://doi.org/10.5281/zenodo.3935636, CC BY 4.0. Alava University Hospital, Spain:
35 Alzheimer patients and 19 healthy controls (the 24 bipolar patients are not used). T1 MRI, already skull-stripped
and normalised to MNI space (SPM, 1.5 mm) by the authors.

    .venv/Scripts/python -m src.external_test

The first run downloads the 54 files it needs (~230 MB out of a 5 GB zip) into data/external/besga2020/. Results go to
outputs/external/besga2020/. Both folders are git-ignored. Nothing is trained and weights/ is only read.

The models know 4 stages, this cohort only has "Alzheimer" / "healthy", so the task is binary: Non_Demented against
the three demented classes. One decision per PERSON, from the mean probabilities of their 32 slices.

Everything about the conversion to 2D images (slice heights, framing, grey levels) was fixed by comparing pixels with
the training images, before any model was run on this data. Do not tune it on the scores below.
"""
import csv
import hashlib
import io
import json
import re
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.config import CLASS_NAMES, OUTPUT_DIR, SEED, SPLIT_CSV, SPLIT_DIR, WEIGHTS_DIR  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "external" / "besga2020"
OUT = OUTPUT_DIR / "external" / "besga2020"
ZENODO = "https://zenodo.org/api/records/3935636/files"
CLINICAL_MD5 = "bd3be66784774b6d1b3abb61dbee5dc2"
GROUPS = {"crl": "healthy", "ea": "alzheimer"}
NON = CLASS_NAMES.index("Non_Demented")

# 2D conversion, matched to the training images
SLICE_MM = np.arange(-4, 28)                        # 32 axial slices, MNI z in mm
BRAIN_W, BRAIN_H = 100, 104                         # brain size in the 128x128 training images, px
TRAIN_PCT = (5, 25, 50, 75, 95, 99)                 # grey-level percentiles of brain pixels ...
TRAIN_VAL = (34, 93, 147, 197, 229, 239)            # ... and their values in the training images


# ------------------------------------------------------------------------------------------------ download
def _open(url, headers=None):
    for wait in (5, 20, 60, None):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=120)
        except (urllib.error.URLError, TimeoutError) as e:
            if wait is None:
                raise
            print(f"  network error ({e}), retrying in {wait}s", flush=True)
            time.sleep(wait)


class _RemoteFile(io.RawIOBase):
    """Seekable view of a URL through HTTP range requests, so zipfile can read single members of a big zip."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with _open(url, {"Range": "bytes=0-0"}) as r:
            if r.status != 206:
                raise SystemExit(f"the server does not support range requests (HTTP {r.status})")
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        with _open(self.url, {"Range": f"bytes={self.pos}-{end}"}) as r:
            data = r.read()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def subjects() -> list:
    """[{group, id, age, path}] for the Alzheimer patients and healthy controls; downloads what is missing."""
    table = DATA / "clinical_data_id_age_gender.csv"
    if not table.exists():
        with _open(f"{ZENODO}/Clinical_data.zip/content") as r:
            raw = r.read()
        assert hashlib.md5(raw).hexdigest() == CLINICAL_MD5, "Clinical_data.zip is not the expected file"
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            name = next(n for n in z.namelist() if n.endswith("clinical_data_id_age_gender.csv"))
            DATA.mkdir(parents=True, exist_ok=True)
            table.write_bytes(z.read(name))
    with open(table, encoding="utf-8") as f:
        people = [{"group": r["Subject"], "id": int(r["id"]), "age": int(r["Age"]),
                   "path": DATA / "t1_brain" / f"wmrf{r['Subject']}_{int(r['id'])}.nii"}
                  for r in csv.DictReader(f) if r["Subject"] in GROUPS]
    missing = {p["path"].name for p in people if not p["path"].exists()}
    if missing:
        print(f"downloading {len(missing)} MRI volumes from Zenodo (about 4 MB each) ...", flush=True)
        (DATA / "t1_brain").mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BufferedReader(_RemoteFile(f"{ZENODO}/T1_preprocessed.zip/content"), 6 << 20)) as z:
            members = [i for i in z.infolist()
                       if re.fullmatch(r"T1_preprocessed_SPM_1\.5mm/T1_brain/wmrf(ea|crl)_\d+\.nii", i.filename)
                       and Path(i.filename).name in missing]
            for n, info in enumerate(sorted(members, key=lambda i: i.header_offset), 1):
                (DATA / "t1_brain" / Path(info.filename).name).write_bytes(z.read(info))  # zipfile checks the CRC
                print(f"  {n}/{len(members)}", end="\r", flush=True)
        print()
    return people


# ------------------------------------------------------------------------------------------------ MRI -> 2D images
def read_volume(path: Path) -> np.ndarray:
    b = path.read_bytes()
    assert struct.unpack("<i", b[:4])[0] == 348 and struct.unpack("<h", b[70:72])[0] == 4, f"{path.name}: not int16 NIfTI-1"
    dim = struct.unpack("<8h", b[40:56])[1:4]
    assert dim == (121, 145, 121), f"{path.name}: unexpected grid {dim}"
    off = int(struct.unpack("<f", b[108:112])[0])
    return np.frombuffer(b, "<i2", count=int(np.prod(dim)), offset=off).reshape(dim, order="F").astype("float32")


def to_slices(vol: np.ndarray) -> np.ndarray:
    """(32, 128, 128) uint8: axial slices, nose up, brain framed and grey-scaled like the training images."""
    slices = []
    for z in SLICE_MM:
        k = (z + 72) / 1.5
        k0 = int(np.floor(k))
        slices.append(((1 - (k - k0)) * vol[:, :, k0] + (k - k0) * vol[:, :, k0 + 1]).T[::-1, :])
    thr = 0.1 * np.percentile(vol[vol > 0], 50)
    boxes = []
    for s in slices:
        y, x = np.where((s > thr).any(1))[0], np.where((s > thr).any(0))[0]
        boxes.append((x[0], x[-1] + 1, y[0], y[-1] + 1))
    x0, x1, y0, y1 = np.median(boxes, 0)
    sx, sy, cx, cy, pad = BRAIN_W / (x1 - x0), BRAIN_H / (y1 - y0), (x0 + x1) / 2, (y0 + y1) / 2, 100
    box = (cx - 63 / sx + pad, cy - 64.5 / sy + pad, cx + 65 / sx + pad, cy + 63.5 / sy + pad)
    src = np.percentile(np.concatenate([s[s > thr] for s in slices]), TRAIN_PCT)
    out = []
    for s in slices:
        v = np.interp(s, np.r_[0, src, src[-1] * 1.2], np.r_[0, TRAIN_VAL, 255])
        v[s <= thr] = 0
        im = Image.fromarray(np.pad(v, pad).astype("float32")).resize((128, 128), Image.BILINEAR, box=box)
        out.append(np.clip(np.rint(np.asarray(im)), 0, 255).astype("uint8"))
    return np.stack(out)


# ------------------------------------------------------------------------------------------------ predictions
def model_probs(grey: np.ndarray) -> dict:
    """{model: (n_images, 4) probabilities} for uint8 images (n, 128, 128)."""
    import xgboost as xgb

    from src import hybrid, xai

    X = np.repeat(grey[..., None], 3, -1).astype("float32")  # the model contract: RGB, raw 0..255
    out = {}
    for name, key, batch in (("CNN", "cnn", 64), ("ResNet50", "resnet50", 16), ("VGG16", "vgg16", 16)):
        t0 = time.time()
        model, _ = xai.load_bundle(key)
        out[name] = xai.batched_predict(model, X, batch)
        if key == "cnn":
            fm = hybrid.feature_model(model)
            clf = xgb.XGBClassifier()
            clf.load_model(WEIGHTS_DIR / "xgb.json")
            out["CNN + XGBoost"] = clf.predict_proba(xai.batched_predict(fm, X, batch))
        print(f"  {name:10s} done in {time.time() - t0:5.0f}s", flush=True)
    return {k: out[k] for k in ("CNN", "CNN + XGBoost", "ResNet50", "VGG16")}


def copy_nearest_train_image(grey: np.ndarray) -> np.ndarray:
    """Label of the most similar training image (pixel correlation): a 'model' that has learned nothing."""
    def unit(a):
        v = a.reshape(len(a), -1).astype("float32")
        v -= v.mean(1, keepdims=True)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)

    with open(SPLIT_CSV, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    train = unit(np.stack([np.asarray(Image.open(SPLIT_DIR / "train" / r["path"]).convert("L")) for r in rows]))
    return np.array([int(r["label_idx"]) for r in rows])[(unit(grey) @ train.T).argmax(1)]


# ------------------------------------------------------------------------------------------------ scores, per person
def scores(sick: np.ndarray, risk: np.ndarray, called_sick: np.ndarray = None) -> dict:
    """AUC of `risk` and, when a decision is given, sensitivity / specificity; 95% CIs from a stratified bootstrap."""
    rng = np.random.default_rng(SEED)
    pos, neg = np.where(sick)[0], np.where(~sick)[0]
    auc_b, bal_b = [], []
    for _ in range(5000):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        auc_b.append(roc_auc_score(sick[i], risk[i]))
        if called_sick is not None:
            bal_b.append((called_sick[i][sick[i]].mean() + (~called_sick[i][~sick[i]]).mean()) / 2)
    out = {"auc": float(roc_auc_score(sick, risk)), "auc_ci95": np.percentile(auc_b, [2.5, 97.5]).tolist()}
    if called_sick is not None:
        sens, spec = float(called_sick[sick].mean()), float((~called_sick[~sick]).mean())
        out.update(sensitivity=sens, specificity=spec, balanced_accuracy=(sens + spec) / 2,
                   balanced_accuracy_ci95=np.percentile(bal_b, [2.5, 97.5]).tolist(),
                   accuracy=float((called_sick == sick).mean()),
                   found=int(called_sick[sick].sum()), false_alarms=int(called_sick[~sick].sum()))
    return out


def main():
    people = subjects()
    sick = np.array([p["group"] == "ea" for p in people])
    print(f"{len(people)} people: {sick.sum()} Alzheimer, {(~sick).sum()} healthy")

    imgs = np.stack([to_slices(read_volume(p["path"])) for p in people])  # (people, 32, 128, 128)
    for p, s in zip(people, imgs):
        folder = DATA / "slices" / GROUPS[p["group"]]
        folder.mkdir(parents=True, exist_ok=True)
        for z, im in zip(SLICE_MM, s):
            Image.fromarray(im).save(folder / f"{GROUPS[p['group']]}_{p['id']}_slice{z - SLICE_MM[0] + 1:02d}.png")

    n, k = imgs.shape[:2]
    flat = imgs.reshape(n * k, 128, 128)
    probs = {name: v.reshape(n, k, -1).mean(1) for name, v in model_probs(flat).items()}

    results = {name: scores(sick, 1 - v[:, NON], v.argmax(1) != NON) for name, v in probs.items()}
    nearest = (copy_nearest_train_image(flat) != NON).reshape(n, k).mean(1)
    results["Copy nearest train image"] = scores(sick, nearest, nearest > 0.5)
    # two references that use no machine learning at all
    core = imgs[:, :, 35:95, 38:90]
    dark = ((core > 0) & (core < 80)).mean((1, 2, 3))
    results["Ref: dark area (ventricles)"] = scores(sick, dark)
    results["Ref: age only"] = scores(sick, np.array([p["age"] for p in people], float))

    print(f"\n{'':28s} {'AUC [95% CI]':20s} {'bal.acc [95% CI]':20s} {'AD found':>9s} {'false alarms':>13s}")
    for name, r in results.items():
        line = f"{name:28s} {r['auc']:.2f} [{r['auc_ci95'][0]:.2f}-{r['auc_ci95'][1]:.2f}]    "
        if "sensitivity" in r:
            line += (f"{r['balanced_accuracy']:.2f} [{r['balanced_accuracy_ci95'][0]:.2f}-{r['balanced_accuracy_ci95'][1]:.2f}]    "
                     f"{r['found']:3d}/{sick.sum()}   {r['false_alarms']:6d}/{(~sick).sum()}")
        print(line)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(
        {"n_alzheimer": int(sick.sum()), "n_healthy": int((~sick).sum()), "results": results}, indent=2), encoding="utf-8")
    with open(OUT / "per_person.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "group", "age"] + [f"{m} p({c})" for m in probs for c in CLASS_NAMES])
        for i, p in enumerate(people):
            w.writerow([p["id"], GROUPS[p["group"]], p["age"]] + [f"{x:.4f}" for m in probs for x in probs[m][i]])
    print(f"\nsaved {OUT / 'results.json'}\n      {OUT / 'per_person.csv'}\n      images: {DATA / 'slices'}")


if __name__ == "__main__":
    main()
