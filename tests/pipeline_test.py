"""Tests of the OASIS-1 PyTorch pipeline (pipeline/), on the synthetic OASIS-like fixture (tests/oasis_fixture.py).

    .venv/Scripts/python -m tests.pipeline_test            # every check (~3-5 min on CPU)
    .venv/Scripts/python -m tests.pipeline_test --fast     # skip the end-to-end CLI run and memprobe

Everything is written under .cache/pipeline_smoke/ (deleted and rebuilt at the start). No real data, no ImageNet
download, no real training: the smoke configuration (configs/smoke.yaml) uses 64-px images and 2 epochs.

Groups of checks:
  configuration      strict keys, --set parsing, overlays, no dataset-specific constant in pipeline/ code
  data / leakage     regex index, metadata + CDR check, age > 35 rule, patient-level split (disjoint, grouped,
                     deterministic, k-fold), split file reuse, test guard, md5 + identity probe catch planted leaks
  preprocessing      CLAHE per image + background, use_clahe switch, aspect ratio kept, lossless ROI, inverse
                     geometry, augmentation train-only and identical across a bag
  models             shapes, mask / permutation invariance, chunking + checkpointing exact, gradient accumulation
                     exact, freeze policy + frozen BatchNorm statistics, tiny overfit, determinism, checkpoint I/O
  evaluation         metrics vs scikit-learn, Youden threshold, bootstrap, Holm, bag -> patient aggregation
  Grad-CAM++         closed form on Mean-MIL, split graph == full graph (hooks) for the three MIL models at layer4
                     and layer3, PyTorch adapter == the TensorFlow compute_cams of src/xai.py on the same network
  3 ordered classes  ordinal head (probabilities, order of the cut-points, K = 2 == logistic regression), multiclass
                     metrics vs scikit-learn, pooled multiclass k-fold statistics
  version 4          brain masks and measures, slice alignment recovers planted shifts, linear probes == scikit-learn,
                     fusion, per-patient feature cache + test guard, DataLoader workers, nothing fitted on val / test
  k-fold             per-fold paths, folds = one partition of the cohort, pooled out-of-fold statistics vs scikit-learn,
                     integrity errors, age-adjusted AUC vs brute force
  end to end         `python -m pipeline cv` with configs/age60.yaml (version 4) and
                     `python -m pipeline all` (3 classes, and 2 classes with configs/binary.yaml) + CLAHE ablation run
                     + repeated evaluation identical; memprobe; `python -m pipeline cv` on 3 folds, resumed, pooled
                     evaluation repeatable

The default label scheme is the one of configs/oasis1.yaml (3 ordered classes, `cdr3`); checks of the 2-class
scheme load configs/binary.yaml on top (bcfg).
"""
import ast
import os
import re
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from pipeline.config import ConfigError, load_config  # noqa: E402
from pipeline.constants import TEST, TRAIN, VAL  # noqa: E402
from tests import oasis_fixture as fx  # noqa: E402

SMOKE = ROOT / "configs" / "smoke.yaml"
BASE = ROOT / "configs" / "oasis1.yaml"
KAGGLE = ROOT / "configs" / "kaggle.yaml"
BIN = ROOT / "configs" / "binary.yaml"
AGE60 = ROOT / "configs" / "age60.yaml"
PROBES = ["frozen_lr", "frozen_lr_dim", "atrophy", "fusion"]
CLASSES3 = ["NonDemented", "VeryMild", "MildModerate"]
WORK = ROOT / ".cache" / "pipeline_smoke"
TMP = WORK / "tmp"
STATE = {}


def cfg(*sets):
    return load_config([SMOKE], list(sets))


def bcfg(*sets):
    """The 2-class scheme (NonDemented / Demented) on the smoke fixture."""
    return load_config([SMOKE, BIN], list(sets))


def acfg(*sets):
    """Version 4 (patients aged 60 or more, 2 classes) on the smoke fixture."""
    return load_config([SMOKE, AGE60], list(sets))


def _raises(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc as e:
        return e
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


def _prepared():
    from pipeline.data.prepare import load_prepared, prepare_split
    c = cfg()
    if not c.path("split_csv").exists():
        prepare_split(c)
    return load_prepared(c)


def _copy_data(name):
    dst = TMP / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(STATE["fixture"]["data_root"], dst / "Data")
    return dst / "Data"


# ================================================================================================ configuration
def check_config():
    c = cfg()
    assert c.preprocessing.image_size == 64 and c.train.epochs == 2
    _raises(ConfigError, cfg, "train.epochz=3")
    _raises(ConfigError, cfg, "nope=1")
    v = cfg("train.lr_head=1e-5").train.lr_head
    assert isinstance(v, float) and v == 1e-5
    assert cfg("data.class_map.Extra=NonDemented").data.class_map.Extra == "NonDemented"   # free-form mapping
    _raises(ConfigError, cfg, "data.class_map.Extra=Unknown")                               # must map to a class
    _raises(ConfigError, cfg, "preprocessing.roi.mode=center_crop")
    e = _raises(ConfigError, setattr, c, "seed", 1)
    assert "read-only" in str(e)
    assert cfg("seed=7").path("split_csv").name == "cdr3_patients_seed7.csv"
    assert bcfg("seed=7").path("split_csv").name == "binary_patients_seed7.csv"
    assert Path(c.path("data_root")).is_absolute()
    k = load_config([BASE, KAGGLE])
    assert k.path("data_root").as_posix().startswith("/kaggle/") and k.train.amp is True and k.train.device == "cuda"
    b = load_config([BASE])
    assert b.cohort.age_min == 35 and b.cohort.age_min_inclusive is False
    assert 1.0 <= b.preprocessing.clahe.clip_limit <= 2.0 and list(b.preprocessing.clahe.tile_grid_size) == [8, 8]
    assert b.preprocessing.use_clahe is False and b.preprocessing.roi.mode == "none"
    assert b.explain.target_layer == "layer4" and b.model.backbone == "resnet50"
    # label schemes: 3 ordered classes by default, configs/binary.yaml for the 2-class problem
    assert list(b.data.classes) == CLASSES3 and b.data.positive_class is None and b.model.head == "ordinal"
    assert b.data.class_map["Mild Dementia"] == b.data.class_map["Moderate Dementia"] == "MildModerate"
    bb = load_config([BASE, BIN, KAGGLE])                         # kaggle's _base_ must not undo the binary overlay
    assert list(bb.data.classes) == ["NonDemented", "Demented"] and bb.data.positive_class == "Demented"
    assert bb.model.head == "softmax" and bb.train.device == "cuda" and "oasis1_binary" in bb.path("output_dir").name
    assert load_config([BASE, KAGGLE]).path("output_dir").name == "oasis1_cdr3"
    from pipeline.config import positive_index
    assert positive_index(b) == 2 and positive_index(bb) == 1
    _raises(ConfigError, cfg, "model.head=coral")
    _raises(ConfigError, bcfg, "data.positive_class=null")                    # 2 classes need a positive class
    _raises(ConfigError, cfg, "data.label_scheme=a/b")                        # used in file names


def check_no_dataset_constants_in_code():
    """No dataset-specific value (class names, ids, paths) and no tuned constant (224, 42, 35, 0.2) in pipeline/
    code: they belong to configs/. Docstrings and comments are not code and are ignored."""
    forbidden_text = re.compile(r"Demented|OAS1_|/kaggle|data/oasis|IMAGENET1K|\.jpg")
    forbidden_numbers = {224, 42, 35, 0.2}
    bad = []
    for path in sorted((ROOT / "pipeline").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                    docstrings.add(id(first.value))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or id(node) in docstrings or isinstance(node.value, bool):
                continue
            if isinstance(node.value, str) and forbidden_text.search(node.value):
                bad.append(f"{path.relative_to(ROOT)}:{node.lineno} {node.value[:60]!r}")
            if isinstance(node.value, (int, float)) and node.value in forbidden_numbers:
                bad.append(f"{path.relative_to(ROOT)}:{node.lineno} {node.value!r}")
    assert not bad, "hard-coded values:\n  " + "\n  ".join(bad)


# ================================================================================================ data
def check_index():
    from pipeline.data.index import DataFormatError, build_index
    info = STATE["fixture"]
    s = build_index(cfg())
    assert len(s) == info["n_images"]
    assert s["patient_id"].nunique() == len(info["patients"])
    assert set(s["label"]) == set(CLASSES3)
    raw_to_label = s.groupby("raw_class")["label"].unique().map(list).to_dict()
    assert raw_to_label == {"Non Demented": ["NonDemented"], "Very mild Dementia": ["VeryMild"],
                            "Mild Dementia": ["MildModerate"], "Moderate Dementia": ["MildModerate"]}
    assert (s["label_idx"] == s["label"].map(CLASSES3.index)).all()
    sb = build_index(bcfg())
    assert set(sb["label"]) == {"NonDemented", "Demented"}
    assert (sb.loc[sb["raw_class"] != "Non Demented", "label"] == "Demented").all()
    two = info["patients"].loc[info["patients"]["n_sessions"] == 2, "patient_id"]
    assert len(two) == 2
    for pid in two:  # MR1 and MR2 of one person share ONE patient id
        assert set(s.loc[s["patient_id"] == pid, "session"]) == {"MR1", "MR2"}

    root = _copy_data("bad_index")
    over = [f"paths.data_root={root}"]
    (root / "Extra").mkdir()
    shutil.copy(next((root / "Non Demented").glob("*.jpg")), root / "Extra" / "OAS1_0999_MR1_mpr-1_100.jpg")
    assert "not in data.class_map" in str(_raises(DataFormatError, build_index, cfg(*over)))
    build_index(cfg(*over, "data.strict_folders=false"))                       # tolerated when not strict
    shutil.rmtree(root / "Extra")
    shutil.copy(next((root / "Non Demented").glob("*.jpg")), root / "Non Demented" / "scan_0001.jpg")
    assert "filename_regex" in str(_raises(DataFormatError, build_index, cfg(*over)))
    (root / "Non Demented" / "scan_0001.jpg").unlink()
    src = next((root / "Mild Dementia").glob("*.jpg"))
    shutil.copy(src, root / "Non Demented" / src.name)                       # one person in two class folders
    assert "several class folders" in str(_raises(DataFormatError, build_index, cfg(*over)))


def check_metadata_and_cohort():
    from pipeline.data.index import build_index
    from pipeline.data.metadata import MetadataError, apply_cohort, build_patient_table, load_metadata
    c = cfg()
    s = build_index(c)
    meta = load_metadata(c)
    patients, rep = build_patient_table(s, meta, c)
    assert rep["label_mismatches"] == [] and rep["patients_without_cdr"] == 4
    cohort, crep = apply_cohort(patients, c)
    assert len(cohort) == fx.N_COHORT and (cohort["age"] > 35).all()
    assert crep["excluded"] == len(fx.YOUNG_AGES)
    assert 35 not in set(cohort["age"])                                       # age exactly 35 is excluded
    assert len(apply_cohort(patients, cfg("cohort.age_min_inclusive=true"))[0]) == fx.N_COHORT + 1
    # a folder label that contradicts the CSV CDR
    meta2 = meta.copy()
    victim = patients.loc[(patients["raw_class"] == "Non Demented") & patients["cdr"].notna(), "patient_id"].iloc[0]
    meta2.loc[meta2["patient_id"] == victim, "cdr"] = 1.0
    _raises(MetadataError, build_patient_table, s, meta2, c)
    kept, _ = build_patient_table(s, meta2, cfg("data.metadata.on_label_mismatch=drop"))
    assert victim not in set(kept["patient_id"])
    _raises(MetadataError, load_metadata, cfg(f"paths.metadata_csv={TMP / 'missing.csv'}"))


def check_split():
    from pipeline.data.guard import LeakageError
    from pipeline.data.index import build_index
    from pipeline.data.prepare import cohort_table
    from pipeline.data.split import assert_no_leakage, attach_split, make_split
    c = cfg()
    slices, cohort, _ = cohort_table(c)
    s1, s2 = make_split(cohort, c), make_split(cohort, c)
    pd.testing.assert_frame_equal(s1, s2)                                     # deterministic
    sets = {k: set(s1.loc[s1["split"] == k, "patient_id"]) for k in (TRAIN, VAL, TEST)}
    assert not (sets[TRAIN] & sets[VAL]) and not (sets[TRAIN] & sets[TEST]) and not (sets[VAL] & sets[TEST])
    assert set().union(*sets.values()) == set(cohort["patient_id"])
    for k in (TRAIN, VAL, TEST):
        assert s1.loc[s1["split"] == k, "label"].nunique() == 3, f"{k} misses a class"
    assert len(sets[TEST]) == round(0.2 * len(cohort))
    s3 = make_split(cohort, cfg("seed=1"))
    assert not s3["split"].equals(s1["split"])                                # the seed matters
    sl = attach_split(slices, s1)
    rep = assert_no_leakage(sl, s1)
    assert rep["A1_disjoint_and_complete"] and rep["A2_slices_follow_patient"]
    assert sl.groupby("patient_id")["split"].nunique().max() == 1             # every session / scan of a person
    assert len(sl) < len(build_index(c))                                      # slices of excluded people dropped
    # k-fold: every patient in exactly one fold; the test split is fold `split.fold`
    kf = make_split(cohort, cfg("split.method=kfold", "split.n_folds=3", "split.fold=1"))
    assert set(kf["cv_fold"]) == {0, 1, 2}
    assert set(kf.loc[kf["split"] == TEST, "patient_id"]) == set(kf.loc[kf["cv_fold"] == 1, "patient_id"])
    # planted violations are caught
    bad = pd.concat([s1, s1[s1["split"] == TRAIN].head(1).assign(split=TEST)])
    _raises(LeakageError, assert_no_leakage, sl, bad)
    sl2 = sl.copy()
    sl2.loc[sl2.index[0], "split"] = TEST if sl2.loc[sl2.index[0], "split"] != TEST else TRAIN
    _raises(LeakageError, assert_no_leakage, sl2, s1)


def check_split_file_reuse():
    from pipeline.data.prepare import prepare_split
    from pipeline.data.split import SplitError
    from pipeline.utils import file_md5
    c = cfg()
    r1 = prepare_split(c, regenerate=True)
    m1 = file_md5(c.path("split_csv"))
    r2 = prepare_split(c)
    assert r1["split_file"]["action"] == "written" and r2["split_file"]["action"] == "reused"
    assert file_md5(c.path("split_csv")) == m1
    _raises(SplitError, prepare_split, cfg("cohort.age_min=60"))               # another cohort: refused
    assert file_md5(c.path("split_csv")) == m1                                 # ... and the file is untouched
    assert r2["age"]["available"] and "smd_impaired_vs_first" in r2["age"][TEST]


def check_eval_manifest():
    from pipeline.data.prepare import eval_manifest
    p = _prepared()
    full = eval_manifest(p.slices, 0)
    assert len(full) == len(p.slices)
    three = eval_manifest(p.slices, 3)
    per_bag = three.groupby("bag_id")["slice"].apply(list)
    assert (per_bag.map(len) == 3).all()
    assert all(v[0] == fx.SLICES[0] and v[-1] == fx.SLICES[-1] for v in per_bag)   # evenly spaced, ends kept
    pd.testing.assert_frame_equal(three, eval_manifest(p.slices, 3))


def check_test_guard():
    from pipeline.data.datasets import BagDataset, SliceDataset
    from pipeline.data.guard import LeakageError, open_test, test_is_open
    c, p = cfg(), _prepared()
    _raises(LeakageError, BagDataset, c, TEST, False, None, p.manifest)
    _raises(LeakageError, SliceDataset, c, TEST, p.manifest)
    with open_test("unit test"):
        with open_test("nested"):
            pass
        assert test_is_open()
        assert len(BagDataset(c, TEST, False, manifest=p.manifest)) > 0
    assert not test_is_open()
    _raises(LeakageError, BagDataset, c, TEST, False, None, p.manifest)
    BagDataset(c, VAL, False, manifest=p.manifest)


def check_leakage_checks_catch_planted_leaks():
    from pipeline.data.guard import LeakageError
    from pipeline.data.leakage import identity_probe, run_leakage_checks
    from pipeline.preprocessing.transforms import read_gray
    from PIL import Image
    p = _prepared()
    clean = run_leakage_checks(cfg(f"paths.output_dir={TMP / 'leak_clean'}"), lambda *a: None)
    assert clean["A4_identity_probe"]["flagged"] == [] and clean["A3_md5"]["n_tissue_groups"] == 0
    assert clean["A6_guard"] is True

    split = p.split.set_index("patient_id")["split"]
    train_pid = sorted(split.index[split == TRAIN])[0]
    test_pid = sorted(split.index[split == TEST])[0]
    root = _copy_data("leak")
    src_rows = p.slices[(p.slices["patient_id"] == train_pid)]
    first_scan = src_rows[(src_rows["session"] == src_rows["session"].iloc[0])
                          & (src_rows["scan"] == src_rows["scan"].iloc[0])].set_index("slice")
    rng = np.random.default_rng(0)
    for rel, sl in p.slices.loc[p.slices["patient_id"] == test_pid, ["path", "slice"]].itertuples(index=False):
        img = read_gray(root / first_scan.at[sl, "path"]).astype(float)
        noisy = np.where(img > 0, np.clip(img + rng.normal(0, 2, img.shape), 0, 255), 0).astype(np.uint8)
        Image.fromarray(noisy).save(root / rel, quality=95)                   # same person under another id
    probe = identity_probe(root, p.slices, 3, 16)
    flagged = {r["patient_id"]: r["nearest_train"] for r in probe["flagged"]}
    assert flagged.get(test_pid) == train_pid, f"identity probe missed the planted clone: {probe['flagged']}"
    over = [f"paths.data_root={root}", f"paths.output_dir={TMP / 'leak_out'}"]
    e = _raises(LeakageError, run_leakage_checks, cfg(*over, "leakage.probe_action=error"), lambda *a: None)
    assert "A4" in str(e)
    rel = p.slices.loc[(p.slices["patient_id"] == test_pid) & (p.slices["slice"] == fx.SLICES[3]), "path"].iloc[0]
    shutil.copy(root / first_scan.at[fx.SLICES[3], "path"], root / rel)       # byte-identical copy
    e = _raises(LeakageError, run_leakage_checks, cfg(*over), lambda *a: None)
    assert "A3" in str(e)


# ================================================================================================ preprocessing
def _fixture_slice(j=4):
    from pipeline.preprocessing.transforms import read_gray
    return read_gray(sorted((STATE["fixture"]["data_root"] / "Non Demented").glob(f"*_{fx.SLICES[j]}.jpg"))[0])


def check_clahe():
    from pipeline.preprocessing.clahe import apply_clahe, brain_mask
    from pipeline.preprocessing.transforms import SlicePreprocessor
    a, b = _fixture_slice(4), _fixture_slice(2)
    out_a = apply_clahe(a, 1.5, (8, 8), True, 10)
    apply_clahe(b, 1.5, (8, 8), True, 10)
    assert np.array_equal(out_a, apply_clahe(a, 1.5, (8, 8), True, 10))       # per image, no state carried over
    assert not np.array_equal(out_a, a)
    assert (out_a[~brain_mask(a, 10)] == 0).all()                             # background restored to 0
    blank = np.zeros_like(a)
    assert (apply_clahe(blank, 1.5, (8, 8), True, 10) == 0).all()
    off = SlicePreprocessor(cfg().preprocessing)
    on = SlicePreprocessor(cfg("preprocessing.use_clahe=true").preprocessing)
    no_clahe_img, _ = off(a)
    side = max(a.shape)
    canvas = np.zeros((side, side), np.uint8)
    canvas[(side - a.shape[0]) // 2:(side - a.shape[0]) // 2 + a.shape[0], :] = a
    import cv2
    assert np.array_equal(no_clahe_img, cv2.resize(canvas, (64, 64), interpolation=cv2.INTER_AREA))
    assert not np.array_equal(on(a)[0], no_clahe_img)


def check_geometry_and_roi():
    from pipeline.preprocessing.transforms import SlicePreprocessor, foreground_box
    img = np.zeros((40, 100), np.uint8)
    img[10:30, 25:75] = 200                                                   # 20 x 50 rectangle, aspect 2.5
    for mode in ("none", "foreground_bbox"):
        pre = SlicePreprocessor(cfg(f"preprocessing.roi.mode={mode}").preprocessing)
        out, geo = pre(img)
        assert out.shape == (64, 64)
        ys, xs = np.where(out > 100)
        aspect = (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)
        assert abs(aspect - 2.5) / 2.5 < 0.12, f"{mode}: aspect {aspect:.2f} != 2.5 (anisotropic resize?)"
        back = geo.to_original(out.astype("float32"))
        assert back.shape == img.shape
        assert np.corrcoef(back.ravel(), img.ravel())[0, 1] > 0.95, f"{mode}: inverse geometry is wrong"
    real = _fixture_slice(4)
    y0, y1, x0, x1 = foreground_box(real, 5, 0.05)
    inside = np.zeros_like(real, bool)
    inside[y0:y1, x0:x1] = True
    assert not ((real > 5) & ~inside).any()                                   # the ROI never drops tissue


def check_augmentation():
    from pipeline.data.datasets import BagDataset
    from pipeline.preprocessing.transforms import BagAugmenter
    c, p = cfg(), _prepared()
    ev = BagDataset(c, VAL, train=False, manifest=p.manifest)
    assert ev.aug is None
    assert torch.equal(ev[0]["images"], ev[0]["images"])
    tr = BagDataset(c, TRAIN, train=True, slices=p.slices)
    assert tr.aug is not None
    torch.manual_seed(0)
    x0 = tr[0]["images"]
    torch.manual_seed(1)
    x1 = tr[0]["images"]
    assert not torch.equal(x0, x1)
    same = torch.from_numpy(np.stack([_fixture_slice(4)[:, :48]] * 3)).unsqueeze(1)
    out = BagAugmenter(c.augmentation)(same)
    assert torch.equal(out[0], out[1]) and torch.equal(out[1], out[2])       # one transform for the whole bag
    for _ in range(20):                                                       # one slice in each equal-width bin
        pick = tr._pick_slices(8)
        assert all(2 * b <= v < 2 * b + 2 for b, v in enumerate(pick)), pick
    assert BagDataset(cfg("augmentation.enabled=false"), TRAIN, train=True, slices=p.slices).aug is None


# ================================================================================================ models
def _model(name, *sets, seed=0):
    from pipeline.models.factory import build_mil_model
    torch.manual_seed(seed)
    c = cfg(f"model.name={name}", *sets)
    return build_mil_model(c, len(c.data.classes))


def check_model_shapes_and_invariances():
    from pipeline.models.factory import MIL_ARCHS
    torch.manual_seed(0)
    x = torch.randn(2, 5, 3, 64, 64)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
    for name in MIL_ARCHS:
        m = _model(name).eval()
        with torch.no_grad():
            out = m(x, mask)
            assert out["logits"].shape == (2, 3) and torch.isfinite(out["logits"]).all()
            assert torch.allclose(out["logits"].exp().sum(1), torch.ones(2), atol=1e-5)  # ordinal: log p
            if m.pooling == "attention":
                a = out["attention"]
                assert a.shape == (2, 5) and torch.allclose(a.sum(1), torch.ones(2), atol=1e-6)
                assert (a[1, 3:] == 0).all()
            else:
                assert out["attention"] is None
            alone = m(x[1:, :3], mask[1:, :3])["logits"]
            assert torch.allclose(out["logits"][1], alone[0], atol=1e-5), f"{name}: padding changes the output"
            perm = m(x[1:, [2, 0, 1]], mask[1:, :3])["logits"]
            assert torch.allclose(alone, perm, atol=1e-5), f"{name}: slice order changes the output"
    ms = _model("attention_ms")
    assert ms.encoder.taps == ("layer2", "layer3", "layer4") and ms.encoder.out_dim == 32
    assert ms.encoder.cbam_stage == "layer4"


def check_chunking_and_checkpointing_are_exact():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 3, 64, 64)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
    y = torch.tensor([0, 1])
    for name in ("attn_mil", "attention_ms"):
        a = _model(name, "model.dropout=0", "train.chunk_size=1", "train.grad_checkpoint=true")
        b = _model(name, "model.dropout=0", "train.chunk_size=100", "train.grad_checkpoint=false")
        b.load_state_dict(a.state_dict())
        grads = []
        for m in (a, b):
            m.train()
            out = m(x, mask)
            torch.nn.functional.cross_entropy(out["logits"], y).backward()
            grads.append({k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None})
        assert grads[0].keys() == grads[1].keys() and grads[0]
        for k in grads[0]:
            assert torch.allclose(grads[0][k], grads[1][k], rtol=1e-4, atol=1e-6), f"{name}: grad {k} differs"


def check_gradient_accumulation_is_exact():
    """k micro-batches of loss / k == one batch k times larger. In float64: the identity is exact; in float32 the
    randomly initialised ResNet50 of the smoke config (no ImageNet BatchNorm statistics) has huge activations and
    the different summation order alone changes small gradients."""
    from pipeline.training.engine import weighted_ce
    torch.manual_seed(0)
    x = torch.randn(4, 3, 3, 64, 64, dtype=torch.float64)
    mask = torch.ones(4, 3, dtype=torch.bool)
    y = torch.tensor([0, 1, 2, 0])
    w = torch.tensor([0.7, 1.6, 2.4], dtype=torch.float64)
    a = _model("attn_mil", "model.dropout=0").double().train()
    b = _model("attn_mil", "model.dropout=0").double().train()
    b.load_state_dict(a.state_dict())
    weighted_ce(a(x, mask)["logits"], y, w).backward()
    for i in (0, 2):
        (weighted_ce(b(x[i:i + 2], mask[i:i + 2])["logits"], y[i:i + 2], w) / 2).backward()
    for (k, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
        if pa.grad is not None:
            assert torch.allclose(pa.grad, pb.grad, rtol=1e-9, atol=1e-12), f"accumulated grad {k} differs"


def check_freeze_policy():
    from pipeline.training.engine import make_optimizer
    m = _model("attn_mil")
    trunk = m.encoder.trunk
    for name in ("stem", "layer1"):
        assert all(not p.requires_grad for p in trunk.stages[name].parameters())
    for name in ("layer2", "layer3", "layer4"):
        assert all(p.requires_grad for p in trunk.stages[name].parameters())
    m.train()
    bns = [mod for mod in m.modules() if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm)]
    assert bns and all(not bn.training for bn in bns)                         # BatchNorm stays in eval mode
    before = {k: v.clone() for k, v in m.state_dict().items()}
    opt = make_optimizer(m, cfg().train)
    x = torch.randn(2, 3, 3, 64, 64)
    out = m(x, torch.ones(2, 3, dtype=torch.bool))
    torch.nn.functional.cross_entropy(out["logits"], torch.tensor([0, 1])).backward()
    opt.step()
    after = m.state_dict()
    for k, v in before.items():
        frozen = k.startswith(("encoder.trunk.stages.stem.", "encoder.trunk.stages.layer1."))
        if frozen or "running_" in k or "num_batches_tracked" in k:
            assert torch.equal(v, after[k]), f"{k} changed although frozen"
    assert not torch.equal(before["classifier.score.weight"], after["classifier.score.weight"])
    backbone, head = m.param_groups()
    assert len(backbone) > 0 and len(head) > 0 and not ({id(p) for p in backbone} & {id(p) for p in head})
    groups = {g["name"]: g for g in opt.param_groups}                         # ordinal cut-points: own lr, no decay
    assert set(groups) == {"head", "backbone", "cutpoints"} and groups["cutpoints"]["weight_decay"] == 0.0
    assert groups["cutpoints"]["lr"] == cfg().train.lr_cutpoints != groups["head"]["lr"]
    assert {id(p) for p in groups["cutpoints"]["params"]} == {id(m.classifier.first_cut), id(m.classifier.gaps)}
    assert not ({id(p) for p in groups["cutpoints"]["params"]} & {id(p) for p in groups["head"]["params"]})
    assert "cutpoints" not in {g["name"] for g in make_optimizer(_model("attn_mil", "model.head=softmax"),
                                                                  cfg().train).param_groups}


def check_tiny_overfit():
    """6 bags (2 per class) are learned by heart with both heads. The ordinal head needs its cut-points to move
    apart (the middle class is capped by their spacing): 60 steps only, so lr_cutpoints is raised here."""
    from pipeline.data.datasets import BagDataset, collate_bags
    from pipeline.models.factory import build_mil_model
    from pipeline.training.engine import make_optimizer, weighted_ce
    for head, cut_lr in (("softmax", "1e-3"), ("ordinal", "1e-1")):
        c = cfg("model.backbone=resnet18", "model.name=attn_mil", "model.dropout=0", "train.lr_head=1e-3",
                "train.lr_backbone=1e-4", "augmentation.enabled=false", "model.freeze=[stem]", f"model.head={head}",
                f"train.lr_cutpoints={cut_lr}")
        torch.manual_seed(0)
        m = build_mil_model(c, len(c.data.classes)).train()
        ds = BagDataset(c, TRAIN, train=True, slices=_prepared().slices)
        pick = [i for k in range(3) for i in [j for j, it in enumerate(ds.items) if it["label"] == k][:2]]
        batch = collate_bags([ds[i] for i in pick])
        assert batch["label"].tolist() == [0, 0, 1, 1, 2, 2], batch["label"]
        opt = make_optimizer(m, c.train)
        losses = []
        for _ in range(60):
            loss = weighted_ce(m(batch["images"], batch["mask"])["logits"], batch["label"], None)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        m.eval()
        with torch.no_grad():
            pred = m(batch["images"], batch["mask"])["logits"].argmax(1)
        assert losses[-1] < 0.2 * losses[0] and torch.equal(pred, batch["label"]), f"{head}: no overfit {losses[::5]}"


def check_determinism():
    from pipeline.data.datasets import BagDataset
    from pipeline.models.factory import build_mil_model
    from pipeline.seed import seed_everything
    from pipeline.training.engine import make_loader
    c = cfg()
    seed_everything(c.seed)
    a = build_mil_model(c, 3).state_dict()
    seed_everything(c.seed)
    b = build_mil_model(c, 3).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    ds = BagDataset(c, TRAIN, train=True, slices=_prepared().slices)
    runs = []
    for _ in range(2):
        seed_everything(c.seed)
        runs.append([(bt["patient_id"], bt["slices"], float(bt["images"].sum())) for bt in make_loader(ds, 2, True, c)])
    assert runs[0] == runs[1]


def check_checkpoint_roundtrip():
    from pipeline.models.factory import load_mil_checkpoint
    from pipeline.training.engine import save_checkpoint
    c = cfg("model.name=attention_ms")
    m = _model("attention_ms").eval()
    path = TMP / "ckpt" / "m.pt"
    save_checkpoint(path, m, c.to_dict(), {"auc": np.float64(0.75), "n": np.int64(3), "nan": float("nan")})
    m2, ckpt, run_cfg = load_mil_checkpoint(path, cfg(), torch.device("cpu"))  # model rebuilt from the checkpoint
    assert run_cfg.model.name == "attention_ms" and ckpt["meta"]["auc"] == 0.75 and ckpt["meta"]["n"] == 3
    x = torch.randn(1, 4, 3, 64, 64)
    mask = torch.ones(1, 4, dtype=torch.bool)
    with torch.no_grad():
        assert torch.allclose(m(x, mask)["logits"], m2(x, mask)["logits"], atol=1e-6)


# ================================================================================================ evaluation
def check_metrics():
    from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
    from pipeline.evaluation.patient_eval import (aggregate_bags, binary_metrics, bootstrap_ci, choose_threshold,
                                                  holm, paired_auc_difference)
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 60)
    p = np.clip(0.3 * y + rng.uniform(0, 0.7, 60), 0, 1)
    m = binary_metrics(y, p, 0.5)
    pred = (p >= 0.5).astype(int)
    assert np.isclose(m["roc_auc"], roc_auc_score(y, p)) and np.isclose(m["accuracy"], accuracy_score(y, pred))
    assert np.isclose(m["f1"], f1_score(y, pred)) and np.isclose(m["sensitivity"], recall_score(y, pred))
    assert np.isclose(m["specificity"], recall_score(1 - y, 1 - pred))
    t = choose_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], "youden", 0.5)
    assert 0.2 < t <= 0.8
    assert choose_threshold([0, 1], [0.3, 0.6], "fixed", 0.42) == 0.42
    ci = bootstrap_ci(y, p, 0.5, 200, 0)
    assert ci["roc_auc"][0] <= m["roc_auc"] <= ci["roc_auc"][1]
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    d = paired_auc_difference(y, p, p, 100, 0)
    assert d["delta_auc"] == 0 and d["p_value"] == 1.0
    bags = pd.DataFrame({"patient_id": ["a", "a", "b"], "y_true": [1, 1, 0], "p_pos": [0.2, 0.6, 0.3]})
    agg = aggregate_bags(bags)
    assert np.isclose(agg.set_index("patient_id").at["a", "p_pos"], 0.4)
    _raises(ValueError, aggregate_bags, bags.assign(y_true=[1, 0, 0]))
    bags3 = bags.assign(label_idx=[2, 2, 0], p_0=[0.5, 0.1, 0.7], p_1=[0.3, 0.3, 0.2], p_2=[0.2, 0.6, 0.1])
    agg3 = aggregate_bags(bags3).set_index("patient_id")
    assert np.allclose(agg3.loc["a", ["p_0", "p_1", "p_2"]].to_numpy(float), [0.3, 0.3, 0.4])
    assert agg3.at["a", "label_idx"] == 2 and agg3.at["a", "n_bags"] == 2
    _raises(ValueError, aggregate_bags, bags3.assign(label_idx=[2, 1, 0]))


def check_ordinal_head():
    """Cumulative-link head: valid probabilities, ordered cut-points, P(y >= k) = sigmoid(s + b_k), finite gradients
    for extreme scores, and with 2 classes exactly a logistic regression on the score."""
    from pipeline.models.heads import OrdinalHead
    torch.manual_seed(0)
    for k in (2, 3, 5):
        h = OrdinalHead(8, k, 0.0).double()
        with torch.no_grad():
            h.gaps.uniform_(-3, 3)
            h.first_cut.fill_(0.7)
        z = (torch.randn(64, 8, dtype=torch.float64) * 3).requires_grad_(True)
        logp = h(z)
        p = logp.exp()
        assert logp.shape == (64, k) and torch.isfinite(logp).all()
        assert torch.allclose(p.sum(1), torch.ones(64, dtype=torch.float64), atol=1e-12) and (p > 0).all()
        b = h.cutpoints(torch.float64)
        assert (b[1:] < b[:-1]).all()                                       # ordered by construction
        cum = torch.sigmoid(h.cumulative_logits(z))
        assert torch.allclose(torch.flip(torch.cumsum(torch.flip(p, [1]), 1), [1])[:, 1:], cum, atol=1e-12)
        torch.nn.functional.nll_loss(logp, torch.randint(0, k, (64,))).backward()
        assert all(torch.isfinite(q.grad).all() for q in h.parameters()) and torch.isfinite(z.grad).all()
    h = OrdinalHead(4, 3, 0.0)
    with torch.no_grad():
        h.score.weight.fill_(1.0)
    big = torch.tensor([[-500.0] * 4, [500.0] * 4, [0.0] * 4])                # far below / above every cut-point
    out = h(big)
    assert torch.isfinite(out).all() and out[0].argmax() == 0 and out[1].argmax() == 2
    out.sum().backward()
    assert all(torch.isfinite(q.grad).all() for q in h.parameters())
    for k in (2, 3, 5):                                                        # start: p = 1/K for s = 0
        h = OrdinalHead(4, k, 0.0)
        assert torch.allclose(h(torch.zeros(2, 4)).exp(), torch.full((2, k), 1 / k), atol=1e-4)
    h3 = OrdinalHead(4, 3, 0.0)
    assert np.isclose(float((h3.cutpoints()[0] - h3.cutpoints()[1]).detach()), 2 * np.log(2), atol=1e-4)  # middle class can win
    h2 = OrdinalHead(8, 2, 0.0).double()
    z = torch.randn(16, 8, dtype=torch.float64)
    s = z @ h2.score.weight[0] + h2.first_cut
    assert torch.allclose(h2(z)[:, 1].exp(), torch.sigmoid(s)) and torch.allclose(h2(z)[:, 0].exp(), torch.sigmoid(-s))


def check_multiclass_metrics():
    from scipy.special import expit
    from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
    from pipeline.evaluation import multiclass as mc
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], [60, 30, 15])
    C = expit(y[:, None] + rng.normal(0, 1, len(y))[:, None] - np.array([0.5, 1.5]))
    P = np.column_stack([1 - C[:, 0], C[:, 0] - C[:, 1], C[:, 1]])
    bins = rng.integers(0, 3, len(y)).astype(str)
    m = mc.metrics(y, P, bins)
    pred = P.argmax(1)
    assert np.isclose(m["balanced_accuracy"], balanced_accuracy_score(y, pred))
    assert np.isclose(m["qwk"], cohen_kappa_score(y, pred, weights="quadratic"))
    assert np.isclose(m["macro_f1"], f1_score(y, pred, average="macro"))
    assert np.isclose(m["macro_auc_ovr"], roc_auc_score(y, P, multi_class="ovr"))
    assert np.isclose(m["auc_any"], roc_auc_score(y >= 1, P[:, 1:].sum(1)))
    assert np.isclose(m["auc_top"], roc_auc_score(y == 2, P[:, 2]))
    sel = y >= 1
    assert np.isclose(m["auc_adjacent"][1], roc_auc_score(y[sel] == 2, P[sel, 2]))
    assert np.allclose(mc.cumulative(P), C) and np.isclose(mc.cumulative_auc(y, P), np.mean(m["auc_cumulative"]))
    assert np.isclose(m["mae"], np.abs(pred - y).mean()) and m["confusion"][2][2] == int(((y == 2) & (pred == 2)).sum())
    y2 = (y >= 1).astype(int)                                                  # 2 classes: the ordinary AUC
    assert np.isclose(mc.cumulative_auc(y2, np.column_stack([1 - C[:, 0], C[:, 0]])), roc_auc_score(y2, C[:, 0]))
    # chance level: random probabilities give balanced accuracy ~1/3 and kappa ~0
    R = rng.dirichlet(np.ones(3), 3000)
    yr = rng.integers(0, 3, 3000)
    mr = mc.metrics(yr, R)
    assert abs(mr["balanced_accuracy"] - 1 / 3) < 0.04 and abs(mr["qwk"]) < 0.06 and abs(mr["auc_any"] - 0.5) < 0.04
    # bootstrap: stratified (class sizes kept), paired, CIs contain the point; differences are "model - reference"
    idx = next(mc._strat_indices(y, 1, 0))
    assert np.bincount(y[idx]).tolist() == [60, 30, 15]
    age = 60 + 10 * y + rng.normal(0, 5, len(y))
    summ = mc.summarize(y, {"model": P, mc.AGE_ONLY: np.full_like(P, 1 / 3)}, age, bins, 200, 0, mc.AGE_ONLY)
    ci = summ["runs"]["model"]["ci95"]
    for key in mc.PRIMARY:
        assert ci[key][0] <= summ["runs"]["model"]["metrics"][key] <= ci[key][1], key
    assert {(r["a"], r["b"]) for r in summ["paired"]} == {("model", mc.AGE_ONLY)}
    assert all(r["delta"] > 0 and r["ci95"][0] > 0 for r in summ["paired"] if r["metric"] != "qwk")
    assert "residual_age" in summ["runs"]["model"] and "residual_age" not in summ["runs"][mc.AGE_ONLY]
    md = mc.markdown(summ, CLASSES3, "t")
    assert "balanced acc." in md and "VeryMild vs MildModerate" in md
    # the age-only reference: multinomial, fitted on TRAIN patients only
    split = pd.DataFrame({"patient_id": [f"p{i}" for i in range(len(y))], "age": age, "label_idx": y,
                          "split": np.where(np.arange(len(y)) % 5 == 0, TEST, TRAIN)})
    a = mc.age_only_probs(split, 3)
    assert np.allclose(a[["p_0", "p_1", "p_2"]].sum(1), 1) and (a["y_true"] == y).all()
    moved = split.copy()
    moved.loc[moved["split"] == TEST, "age"] += 100                           # test ages do not change the fit
    b = mc.age_only_probs(moved, 3)
    assert np.allclose(a.loc[split["split"] == TRAIN, "p_0"], b.loc[split["split"] == TRAIN, "p_0"])


# ================================================================================================ Grad-CAM++
def check_gradcam_closed_form_mean_mil():
    """Mean-MIL with raw GAP features: logit_c = W_c . mean_i GAP(A_i) + b, so dS/dA_i[k, y, x] = W[c, k] / (N h w)
    for every slice and position, and the maps must equal src.cam_core.gradcam_maps on that gradient."""
    from pipeline.explainability.gradcam_mil import bag_cams
    from src.cam_core import gradcam_maps
    m = _model("mean_mil", "model.embed_dim=null", "model.dropout=0", "model.head=softmax").eval()
    torch.manual_seed(1)
    x = torch.randn(3, 3, 64, 64)
    res = bag_cams(m, x, target_class=1)
    A = res["activations"]
    n, h, w, k = A.shape
    W = m.classifier[1].weight.detach().double().numpy()
    g = np.broadcast_to(W[1] / (n * h * w), A.shape)
    assert np.allclose(res["grad"], g, rtol=1e-5, atol=1e-12), "gradient != closed form"
    expect = gradcam_maps(A, np.array(g))
    for method in ("Grad-CAM", "Grad-CAM++"):
        assert np.allclose(res["maps"][method], expect[method], rtol=1e-4, atol=1e-8), method


def check_gradcam_split_graph_equals_full_graph():
    """bag_cams differentiates the bag score w.r.t. the target stage on a re-run graph; a hook on the full forward
    pass must give the same gradient (all three MIL models, target layer4 and layer3)."""
    from pipeline.explainability.gradcam_mil import bag_cams
    from pipeline.models.factory import MIL_ARCHS
    torch.manual_seed(2)
    x = torch.randn(4, 3, 64, 64)
    for name in MIL_ARCHS:
        m = _model(name).eval()
        for layer in ("layer4", "layer3"):
            store = []

            def hook(_mod, _inp, out):  # called once per chunk of slices
                out.retain_grad()
                store.append(out)
            h = m.encoder.trunk.stages[layer].register_forward_hook(hook)
            logits = m(x[None], torch.ones(1, 4, dtype=torch.bool))["logits"]
            logits[0, 1].backward()
            h.remove()
            g_full = torch.cat([a.grad for a in store]).permute(0, 2, 3, 1).double().numpy()
            res = bag_cams(m, x, target_class=1, target_layer=layer)
            assert np.allclose(res["grad"], g_full, rtol=1e-4, atol=1e-9), f"{name}/{layer}: gradients differ"
            assert res["maps"]["Grad-CAM++"].shape == g_full.shape[:3]
            assert np.allclose(res["probs"], torch.softmax(logits[0].detach(), 0).numpy(), atol=1e-6)
            m.zero_grad()


def check_gradcam_matches_tensorflow_compute_cams():
    """The same small network (conv 3x3 -> ReLU -> GAP -> dense) in Keras and PyTorch: src/xai.compute_cams and the
    PyTorch path (autograd -> NHWC -> src.cam_core.gradcam_maps) give the same maps."""
    try:
        import tensorflow as tf
    except ImportError:
        print("  SKIP tensorflow not installed")
        return
    from src import xai
    from src.cam_core import gradcam_maps
    L = tf.keras.layers
    tf.keras.utils.set_random_seed(0)
    inp = L.Input((8, 8, 3))
    conv = L.Conv2D(4, 3, padding="same", activation="relu", name="conv")(inp)
    logits = L.Dense(3, name="logits")(L.GlobalAveragePooling2D()(conv))
    km = tf.keras.Model(inp, L.Activation("softmax")(logits))
    X = np.random.default_rng(1).uniform(-1, 1, (4, 8, 8, 3)).astype("float32")
    cls = np.array([0, 1, 2, 1])
    tf_maps = xai.compute_cams(xai.conv_and_output_model(km, "conv", "logits"), X, cls, batch=2)

    kc, bc = km.get_layer("conv").get_weights()
    kd, bd = km.get_layer("logits").get_weights()
    conv_t = torch.nn.Conv2d(3, 4, 3, padding=1)
    dense_t = torch.nn.Linear(4, 3)
    with torch.no_grad():
        conv_t.weight.copy_(torch.from_numpy(kc.transpose(3, 2, 0, 1)))
        conv_t.bias.copy_(torch.from_numpy(bc))
        dense_t.weight.copy_(torch.from_numpy(kd.T))
        dense_t.bias.copy_(torch.from_numpy(bd))
    A = torch.relu(conv_t(torch.from_numpy(X).permute(0, 3, 1, 2)))
    A.retain_grad()
    out = dense_t(A.mean(dim=(2, 3)))
    out.gather(1, torch.from_numpy(cls)[:, None]).sum().backward()
    t_maps = gradcam_maps(A.detach().permute(0, 2, 3, 1).double().numpy(), A.grad.permute(0, 2, 3, 1).double().numpy())
    for method in ("Grad-CAM", "Grad-CAM++"):
        assert np.allclose(tf_maps[method], t_maps[method], rtol=1e-4, atol=1e-6), f"{method}: TF != PyTorch"


# ================================================================================================ k-fold
def check_cv_config_paths():
    from pipeline.config import ConfigError
    h = load_config([BASE])
    assert h.path("split_csv").name == "oasis1_cdr3_patients_seed42.csv"
    assert h.path("output_dir").name == "oasis1_cdr3" and h.path("weights_dir").name == "oasis1_cdr3"
    hb = load_config([BASE, BIN])                                              # the 2-class files (versions 1 and 2)
    assert hb.path("split_csv").name == "oasis1_binary_patients_seed42.csv"
    assert hb.path("output_dir").name == "oasis1_binary" and hb.path("weights_dir").name == "oasis1_binary"
    k0 = load_config([BASE], ["split.method=kfold"])
    k3 = load_config([BASE], ["split.method=kfold", "split.fold=3"])
    assert k0.path("split_csv").name == "oasis1_cdr3_kfold5_seed42_fold0.csv"
    assert k3.path("split_csv").name == "oasis1_cdr3_kfold5_seed42_fold3.csv"
    assert k3.path("output_dir").as_posix().endswith("outputs/oasis1_cdr3/cv5/fold3")
    assert k3.path("weights_dir").as_posix().endswith("weights/oasis1_cdr3/cv5/fold3")
    assert k3.path("cv_summary_dir").as_posix().endswith("outputs/oasis1_cdr3/cv5/pooled")
    kb = load_config([BASE, BIN], ["split.method=kfold", "split.fold=3"])
    assert kb.path("split_csv").name == "oasis1_binary_kfold5_seed42_fold3.csv"
    assert kb.path("output_dir").as_posix().endswith("outputs/oasis1_binary/cv5/fold3")
    assert k0.path("cache_dir") == k3.path("cache_dir") == h.path("cache_dir") == kb.path("cache_dir")  # shared
    kk = load_config([BASE, KAGGLE], ["split.method=kfold", "split.fold=1", "split.n_folds=4"])
    assert str(kk.path("output_dir")).replace("\\", "/") == "/kaggle/working/outputs/oasis1_cdr3/cv4/fold1"
    assert str(kk.path("cv_summary_dir")).replace("\\", "/") == "/kaggle/working/outputs/oasis1_cdr3/cv4/pooled"
    kkb = load_config([BASE, BIN, KAGGLE], ["split.method=kfold", "split.fold=1", "split.n_folds=4"])
    assert str(kkb.path("output_dir")).replace("\\", "/") == "/kaggle/working/outputs/oasis1_binary/cv4/fold1"
    for f in ([BASE, BIN], [BASE]):                                            # the committed split files exist
        c = load_config(f)
        assert c.path("split_csv").exists(), c.path("split_csv")
        for k in range(5):
            assert load_config(f, ["split.method=kfold", f"split.fold={k}"]).path("split_csv").exists()
    _raises(ConfigError, load_config, [BASE], ["split.method=kfold", "split.fold=5"])
    _raises(ConfigError, load_config, [BASE], ["split.method=kfold", "split.n_folds=1"])
    s0 = cfg("split.method=kfold")                                             # the smoke files stay under .cache
    assert ".cache" in s0.path("split_csv").as_posix() and ".cache" in s0.path("output_dir").as_posix()


def _folds(n_folds=3):
    """Real k-fold split tables of the fixture cohort (no training): {fold, split}."""
    from pipeline.data.prepare import cohort_table
    from pipeline.data.split import make_split
    _, cohort, _ = cohort_table(cfg())
    return [{"fold": k, "split": make_split(cohort, cfg("split.method=kfold", f"split.n_folds={n_folds}",
                                                           f"split.fold={k}")), "preds": {}}
            for k in range(n_folds)], cohort


def _fake_predictions(folds, scores):
    """Fill folds[k]['preds'] with the TEST predictions given by scores[name](age, y) (+ a per-fold threshold)."""
    from pipeline.evaluation.cv_pool import AGE_ONLY
    for f in folds:
        t = f["split"][f["split"]["split"] == TEST]
        y = (t["label_idx"] >= 1).astype(int).to_numpy()
        for name, fn in scores.items():
            f["preds"][name] = pd.DataFrame({"patient_id": t["patient_id"].to_numpy(), "y_true": y,
                                             "p_pos": fn(t["age"].to_numpy(float), y, f["fold"]),
                                             "threshold": 0.5 + 0.05 * f["fold"]})
    return folds


def check_cv_folds_partition_the_cohort():
    from pipeline.data.prepare import cohort_table
    from pipeline.data.split import assert_no_leakage, attach_split, make_split
    folds, cohort = _folds(3)
    ids = [set(f["split"].loc[f["split"]["split"] == TEST, "patient_id"]) for f in folds]
    assert sum(len(i) for i in ids) == len(cohort) and set().union(*ids) == set(cohort["patient_id"])
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    for a, b in ((0, 1), (0, 2)):                                              # one partition, written in every file
        assert folds[a]["split"]["cv_fold"].tolist() == folds[b]["split"]["cv_fold"].tolist()
    slices = cohort_table(cfg())[0]
    for f in folds:                                                            # A1/A2 hold in every fold
        rep = assert_no_leakage(attach_split(slices, f["split"]), f["split"])
        assert rep["A1_disjoint_and_complete"] and rep["A2_slices_follow_patient"]
    assert folds[0]["split"]["split"].tolist() != folds[1]["split"]["split"].tolist()
    again = make_split(cohort, cfg("split.method=kfold", "split.n_folds=3", "split.fold=2"))
    pd.testing.assert_frame_equal(again, folds[2]["split"])                    # deterministic


def check_cv_pooled_statistics():
    from sklearn.metrics import roc_auc_score
    from pipeline.evaluation.cv_pool import AGE_ONLY, CVError, pool_folds, pooled_summary, within_bin_auc
    folds, _ = _folds(3)
    rng = np.random.default_rng(0)
    noise = {k: rng.normal(size=100) for k in range(3)}
    scores = {"model": lambda age, y, k: 0.5 * y + 0.5 * noise[k][:len(y)].clip(-1, 1) * 0.3 + 0.25,
              "weak": lambda age, y, k: 0.3 * y + noise[k][:len(y)] * 0.5,
              AGE_ONLY: lambda age, y, k: (age - age.min()) / 60.0}
    folds = _fake_predictions(folds, scores)
    pooled, ref = pool_folds(folds)
    assert list(pooled)[-1] == AGE_ONLY and all(len(d) == len(ref) for d in pooled.values())
    assert all(d["patient_id"].is_unique for d in pooled.values())
    summ = pooled_summary(pooled, ref, cfg())
    # pooled AUC == scikit-learn on the concatenated predictions; thresholds are per fold
    for name in pooled:
        d = pooled[name]
        assert abs(summ["runs"][name]["pooled"]["roc_auc"] - roc_auc_score(d["y_true"], d["p_pos"])) < 1e-12
        assert (d["pred"] == (d["p_pos"] >= d["threshold"]).astype(int)).all()
        assert set(d.groupby("fold")["threshold"].nunique()) == {1} and d["threshold"].nunique() == 3
        m = summ["runs"][name]["pooled"]
        tp = int(((d["pred"] == 1) & (d["y_true"] == 1)).sum())
        assert abs(m["sensitivity"] - tp / int(d["y_true"].sum())) < 1e-12
    assert summ["n_patients"] == len(ref) and len(summ["pairwise_auc"]) == 3
    assert all("p_holm" in p for p in summ["pairwise_auc"])
    # age-adjusted AUC: equals a brute-force count of the (positive, negative) pairs inside each bin (ties = 1/2)
    d = pooled["weak"]
    y, p = d["y_true"].to_numpy(), d["p_pos"].to_numpy()
    bins = ref.set_index("patient_id").loc[d["patient_id"], "age_bin"].astype(str).to_numpy()
    num = den = 0.0
    for i in range(len(y)):
        for j in range(len(y)):
            if y[i] == 1 and y[j] == 0 and bins[i] == bins[j]:
                num += 1.0 if p[i] > p[j] else 0.5 if p[i] == p[j] else 0.0
                den += 1
    value, pairs = within_bin_auc(y, p, bins)
    assert pairs == den and abs(value - num / den) < 1e-12
    assert "delta_vs_age_only" in summ["age_adjusted"]["per_run"]["model"]
    assert 0 <= summ["age_adjusted"]["per_run"][AGE_ONLY]["auc"] <= 1
    # what the age adjustment is for (controlled data: dementia = older, 400 people): a score made of the age only is
    # good as it is (raw AUC ~0.9) but cannot separate people of one age bin; a score that knows the label can
    g = np.random.default_rng(1)
    yy = np.r_[np.ones(200), np.zeros(200)].astype(int)
    aa = np.r_[g.normal(76, 6, 200), g.normal(62, 9, 200)].clip(36, 95)
    bb = np.asarray(pd.cut(aa, [35, 50, 60, 70, 80, 200]).astype(str))
    raw_age, adj_age = roc_auc_score(yy, aa), within_bin_auc(yy, aa, bb)[0]
    sig = yy + g.normal(0, 0.8, 400)                                            # informative, independent of age
    assert raw_age > 0.8 and adj_age < raw_age - 0.15, (raw_age, adj_age)
    assert within_bin_auc(yy, sig, bb)[0] > 0.8
    assert abs(within_bin_auc(yy, g.normal(size=400), bb)[0] - 0.5) < 0.08
    assert np.isnan(within_bin_auc(np.zeros(5), np.arange(5.0), np.array(["a"] * 5))[0])
    reg = summ["age_overlap_region"]
    ages = d["age"].to_numpy(float)
    assert reg["age_from"] == max(ages[y == 1].min(), ages[y == 0].min()) and reg["n"] <= len(y)
    assert "class_0" in summ["runs"]["model"]["residual_age"]
    assert len(summ["runs"]["model"]["auc_per_fold"]) in (2, 3)               # folds with one class are skipped
    # integrity errors
    import copy
    bad = copy.deepcopy(folds)
    bad[1]["split"] = bad[1]["split"].assign(cv_fold=(bad[1]["split"]["cv_fold"] + 1) % 3)
    _raises(CVError, pool_folds, bad)                                          # another partition
    bad = copy.deepcopy(folds)
    del bad[2]["preds"]["weak"]
    _raises(CVError, pool_folds, bad)                                          # a run is missing in one fold
    bad = copy.deepcopy(folds)
    extra = bad[0]["preds"]["model"].iloc[:1].copy()
    extra["patient_id"] = bad[1]["preds"]["model"]["patient_id"].iloc[0]       # a patient of fold 1 predicted in fold 0
    bad[0]["preds"]["model"] = pd.concat([bad[0]["preds"]["model"].iloc[1:], extra])
    _raises(CVError, pool_folds, bad)
    _raises(CVError, pool_folds, folds[:2])                                    # test sets do not cover the cohort


def check_cv_pooled_multiclass():
    """3 classes: pooled statistics == multiclass.metrics on the concatenated out-of-fold predictions; per-fold
    values; decisions = most probable class; the age-only reference is refitted on each fold's TRAIN ages."""
    from pipeline.evaluation import multiclass as mc
    from pipeline.evaluation.cv_pool import AGE_ONLY, CVError, pool_folds, pooled_summary_multiclass
    folds, _ = _folds(3)
    rng = np.random.default_rng(3)
    for f in folds:
        t = f["split"][f["split"]["split"] == TEST]
        y = t["label_idx"].to_numpy(int)
        logits = np.eye(3)[y] * 1.5 + rng.normal(0, 1, (len(y), 3))
        P = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        f["preds"]["model"] = pd.DataFrame({"patient_id": t["patient_id"].to_numpy(), "y_true": y,
                                            **{f"p_{i}": P[:, i] for i in range(3)}})
        a = mc.age_only_probs(f["split"], 3)
        f["preds"][AGE_ONLY] = a[a["split"] == TEST][["patient_id", "y_true", "p_0", "p_1", "p_2"]]
    pooled, ref = pool_folds(folds)
    d = pooled["model"]
    assert len(d) == len(ref) and (d["pred"] == d[["p_0", "p_1", "p_2"]].to_numpy().argmax(1)).all()
    summ = pooled_summary_multiclass(pooled, ref, cfg())
    direct = mc.metrics(d["y_true"], mc.probs_of(d, 3))
    for key in ("balanced_accuracy", "qwk", "auc_any", "macro_f1"):
        assert np.isclose(summ["runs"]["model"]["metrics"][key], direct[key], equal_nan=True), key
    per_fold = summ["runs"]["model"]["per_fold"]
    assert sorted(per_fold) == [0, 1, 2]
    g = d[d["fold"] == 1]
    assert np.isclose(per_fold[1]["balanced_accuracy"], mc.metrics(g["y_true"], mc.probs_of(g, 3))["balanced_accuracy"])
    assert summ["reference"] == AGE_ONLY and all(r["b"] == AGE_ONLY for r in summ["paired"] if AGE_ONLY in (r["a"], r["b"]))
    assert summ["classes"] == CLASSES3 and summ["n_per_class"] == np.bincount(d["y_true"], minlength=3).tolist()
    import copy
    bad = copy.deepcopy(folds)
    bad[0]["preds"]["model"]["y_true"] = (bad[0]["preds"]["model"]["y_true"] + 1) % 3   # labels != split file
    _raises(CVError, pool_folds, bad)


# ================================================================================================ version 4
def _aprepared(*sets):
    from pipeline.data.prepare import load_prepared, prepare_split
    c = acfg(*sets)
    if not c.path("split_csv").exists():
        prepare_split(c)
    return c, load_prepared(c)


def check_age60_config():
    b = load_config([BASE, AGE60, KAGGLE], ["split.method=kfold", "split.fold=2"])
    assert b.cohort.age_min == 60 and b.cohort.age_min_inclusive is True and b.split.n_folds == 5
    assert list(b.data.classes) == ["NonDemented", "Demented"] and b.data.positive_class == "Demented"
    assert b.train.device == "cuda" and b.evaluation.threshold == "fixed" and b.evaluation.fixed_threshold == 0.5
    assert b.evaluation.models[0] == "frozen_lr" and set(PROBES) | {"xgb", "mean_mil"} == set(b.evaluation.models)
    assert b.path("split_csv").name == "oasis1_age60_kfold5_seed42_fold2.csv"          # never the files of v1-v3
    assert "oasis1_age60" in b.path("weights_dir").as_posix() and "oasis1_age60" in b.path("output_dir").as_posix()
    # the defaults of versions 1-3 are untouched
    d = load_config([BASE])
    assert list(d.evaluation.models) == ["xgb", "mean_mil", "attn_mil", "attention_ms"] and d.cohort.age_min == 35
    assert load_config([BASE, BIN]).evaluation.threshold == "youden"
    for bad in ("fusion.members=[atrophy]", "fusion.members=[atrophy, atrophy]", "fusion.members=[atrophy, xgb]",
                "fusion.weight_range=[0.5, 0.2]", "fusion.weight_range=[0, 1.5]", "atrophy.bands=[120, 110]"):
        _raises(ConfigError, acfg, bad)
    c, p = _aprepared()
    assert (p.split["age"] >= 60).all() and c.data.label_scheme in c.path("split_csv").name
    meta = STATE["fixture"]["patients"]
    assert set(p.split["patient_id"]) == set(meta.loc[meta["age"] >= 60, "patient_id"])
    # the committed splits of the real data: one partition of 166 people, all 60 or older
    files = [ROOT / "splits" / f"oasis1_age60_kfold5_seed42_fold{k}.csv" for k in range(5)]
    real = [pd.read_csv(f) for f in files]
    tests = [set(d.loc[d["split"] == TEST, "patient_id"]) for d in real]
    assert sum(map(len, tests)) == len(set().union(*tests)) == 166 and min(d["age"].min() for d in real) >= 60
    assert real[0]["label"].value_counts().to_dict() == {"NonDemented": 85, "Demented": 81}
    for k, d in enumerate(real):
        assert d["patient_id"].is_unique and set(d.loc[d["cv_fold"] == k, "patient_id"]) == tests[k]


def check_models_need_two_classes():
    from pipeline.training.dispatch import train_named
    _prepared()
    for name in PROBES:
        assert "2-class" in str(_raises(ConfigError, train_named, [SMOKE], [], name, lambda *a: None))


def check_brain_measures():
    from pipeline.preprocessing import brain as br
    from pipeline.preprocessing.transforms import read_gray
    c = acfg()
    b, name = c.brain, br.MEASURES.index
    person = {"dy": 0.0, "dx": 0.0, "texture": np.zeros((fx.H, fx.W), "float32")}
    rng = np.random.default_rng(0)
    vent = {}
    for raw in ("Non Demented", "Mild Dementia"):
        scan = [fx.slice_image(raw, j, 8, person, rng) for j in range(8)]
        wm = br.white_matter_level(scan, b)
        assert 130 <= wm <= 150, wm                                           # the fixture's tissue level is 140
        g = scan[4]
        head, mask = br.head_mask(g, b), br.brain_mask(g, wm, b)
        assert head.sum() > 0 and not (mask & ~head).any() and mask.sum() > 0.5 * head.sum()
        m = br.measure_slice(g, wm, b)
        assert m[name("head_area")] == head.sum() and m[name("brain_area")] == mask.sum()
        assert np.isfinite(m).all() and (m[2:9] >= 0).all() and (m[2:9] <= 1).all()
        # fluid = ventricles + other fluid = 1 - tissue share
        assert np.isclose(m[name("ventricles")] + m[name("other_fluid")], 1 - m[name("tissue")])
        vent[raw] = m[name("ventricles")]
        blank = br.measure_slice(scan[0], wm, b)
        assert blank[0] == 0 and np.isnan(blank[2:]).all()                    # nothing to measure, no crash
        t = br.thumbnail(g, wm, b, (16, 10))
        assert t.shape == (160,) and abs(t.mean()) < 1e-5 and abs(t.std() - 1) < 1e-4
        assert not br.thumbnail(scan[0], wm, b, (16, 10)).any()
        # brightness of the whole scan must not matter (levels are relative to white matter)
        darker = [np.round(s * 0.8).astype(np.uint8) for s in scan]
        m2 = br.measure_slice(darker[4], br.white_matter_level(darker, b), b)
        assert np.abs(m2[2:] - m[2:]).max() < 0.06, (m, m2)
    assert vent["Mild Dementia"] > 2 * vent["Non Demented"] > 0, vent         # larger planted ventricles are measured
    # dimming: unchanged deep inside the brain, `outside` of the brightness far from it, head crop optional
    g = np.full((60, 100), 50, np.uint8)                                     # dark tissue around a bright brain
    g[8:52, 15:85] = 140
    nocrop = acfg("frozen.dim.crop_head=false").frozen.dim
    mask = br.brain_mask(g, 140.0, b)
    d = br.dim_outside(g, 140.0, b, nocrop)
    assert d.shape == g.shape and d.dtype == np.uint8 and abs(int(d[30, 50]) - 140) <= 1
    far = ~mask & (br._depth(~mask) > 6)
    assert far.any() and np.abs(d[far] - 0.2 * g[far]).max() <= 2
    real = read_gray(next((STATE["fixture"]["data_root"] / "Non Demented").glob("*_104.jpg")))
    cropped = br.dim_outside(real, 140.0, b, c.frozen.dim)
    assert cropped.shape[0] <= real.shape[0] and cropped.shape[1] < real.shape[1]


def check_slice_alignment():
    """Scans cut at different heights of the same 'anatomy': the planted offsets are recovered, for train people and
    for new people, and new people do not change the template."""
    from pipeline.probes.align import band_feature_names, band_features, fit_template, scan_shifts
    from pipeline.preprocessing.brain import MEASURES
    rng = np.random.default_rng(1)
    a = load_config([BASE, AGE60]).atrophy
    depth, dim = 160, 300
    base = np.cumsum(rng.normal(0, 1, (depth, dim)), axis=0)                  # neighbouring levels look alike
    base = (base - base.mean(1, keepdims=True)) / base.std(1, keepdims=True)

    def scan(pid, start):
        t = base[start: start + 61] + rng.normal(0, 0.7, (61, dim))
        t = (t - t.mean(1, keepdims=True)) / t.std(1, keepdims=True)
        M = np.repeat((np.arange(start, start + 61) * 1.0)[:, None], len(MEASURES), 1)     # measure = true level
        return {"patient_id": pid, "bag_id": f"{pid}|MR1|mpr-1", "label_idx": 0, "slices": np.arange(100, 161),
                "T": t.astype(np.float32), "M": M}
    starts = rng.integers(25, 75, 40)
    scans = [scan(f"p{i:02d}", int(s)) for i, s in enumerate(starts)]
    template, info = fit_template(scans[:30], a)
    assert info["converged"] and info["mean_correlation"] > 0.5, info
    shifts = scan_shifts(scans, template)
    truth = starts - np.median(starts[:30])
    err = (shifts - truth) - np.median(shifts - truth)
    assert np.abs(err).max() <= 1, (shifts, truth)                            # 10 new people included
    again, _ = fit_template(scans[:30], a)
    assert np.array_equal(again.mean, template.mean)                          # deterministic, order of use irrelevant
    # bands on aligned levels measure the same anatomy for everybody; on raw slice numbers they do not
    bands = [120, 130, 140]
    _, Xa, _ = band_features(scans, shifts, bands)
    _, Xr, _ = band_features(scans, np.zeros(len(scans), int), bands)
    assert Xa.shape == (40, len(band_feature_names(bands)))
    assert np.nanstd(Xa[:, 0]) < 2 < 8 < np.nanstd(Xr[:, 0]), (np.nanstd(Xa[:, 0]), np.nanstd(Xr[:, 0]))
    # repeated scans: one person = one row, the mean over the scans; an unreached band is NaN
    twin = {**scans[0], "bag_id": "p00|MR1|mpr-2", "M": scans[0]["M"] + 2}
    ids, X, _ = band_features([scans[0], twin], [0, 0], [100, 110, 300])
    assert ids == ["p00"] and np.isclose(X[0, 0], scans[0]["M"][:10, 2].mean() + 1)
    far = band_features([scans[0]], [0], [100, 110, 300, 310])[1]
    n = len(band_feature_names([0, 1]))
    assert np.isnan(far).sum() == n and np.isfinite(far).sum() == 2 * n


def check_linear_probe_and_fusion():
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from pipeline.probes.linear import Fusion, LinearProbe, fit_fusion, fit_probe, platt, sigmoid
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 45)
    X = rng.normal(0, 1, (90, 12)) + y[:, None] * np.r_[1.0, 0.8, np.zeros(10)]
    X[:, 5] = 3.0                                                             # a constant column
    for n_pca in (0, 4):
        probe, oof, rep = fit_probe(X, y, [1.0, 0.01, 0.1], 5, 0, n_pca)
        steps = [StandardScaler()] + ([PCA(n_pca, svd_solver="full")] if n_pca else []) + \
            [LogisticRegression(C=rep["C"], class_weight="balanced", max_iter=5000)]
        ref = make_pipeline(*steps).fit(X, y)
        assert np.allclose(probe.decision(X), ref.decision_function(X), atol=1e-6)
        assert np.allclose(sigmoid(probe.decision(X)), ref.predict_proba(X)[:, 1], atol=1e-7)
        assert rep["inner_auc"] == max(rep["inner_auc_per_C"].values()) and len(oof) == 90
        assert not np.allclose(oof, probe.decision(X))                        # out of fold, not refitted scores
        z = probe.arrays("m/")
        assert np.array_equal(LinearProbe.from_arrays(z, "m/").decision(X), probe.decision(X))
    # missing values take the TRAIN median, also for a column nobody has
    Xm = X.copy()
    Xm[::7, 0] = np.nan
    Xm[:, 3] = np.nan
    probe, _, _ = fit_probe(Xm, y, [0.1], 5, 0)
    assert probe.fill[0] == np.nanmedian(Xm[:, 0]) and probe.fill[3] == 0 and np.isfinite(probe.decision(Xm)).all()
    _raises(ValueError, fit_probe, X[:46], y[:46], [0.1], 5, 0)               # one patient of a class: no inner CV
    assert np.allclose(sigmoid([-800.0, 0.0, 800.0]), [0, 0.5, 1])
    # fusion: a useless or reversed member gets no say, a useful one does; the range of w is respected
    strong, noise = 2 * (2 * y - 1) + rng.normal(0, 1.5, 90), rng.normal(0, 1, 90)
    assert platt(-strong, y) == (0.0, 0.0) and platt(strong, y)[0] > 0
    f, rep = fit_fusion(strong, -strong, y, [0, 1], 21)
    assert f.w > 0.9 and f.slopes[1] == 0
    f, rep = fit_fusion(noise, strong, y, [0.25, 0.75], 11)
    assert f.w == 0.25 and rep["at_bound"]
    second = 2 * (2 * y - 1) + rng.normal(0, 1.5, 90)                         # two equally good, independent members
    f, rep = fit_fusion(strong, second, y, [0, 1], 21)
    assert 0.2 < f.w < 0.8 and not rep["at_bound"]
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y, f.decision(strong, second)) > max(roc_auc_score(y, strong), roc_auc_score(y, second)) - 0.01
    assert np.allclose(Fusion(np.ones(2), np.zeros(2), 0.25).decision([4.0], [8.0]), 7.0)


def check_frozen_feature_cache():
    from pipeline.data.guard import LeakageError, open_test
    from pipeline.models.factory import build_trunk
    from pipeline.models.heads import gap
    from pipeline.data.datasets import SliceDataset
    from pipeline.probes import features as ft
    c, p = _aprepared(f"paths.cache_dir={TMP / 'feature_cache'}")
    dev = torch.device("cpu")
    calls = {"n": 0}
    real_extract = ft._extract

    def counting(cfg_, ds, *a):
        calls["n"] += len(ds)
        yield from real_extract(cfg_, ds, *a)
    ft._extract = counting
    try:
        rows, F = ft.slice_features(c, p, TRAIN, dev)
        assert calls["n"] == len(rows) == (p.manifest["split"] == TRAIN).sum() and F.shape == (len(rows), 2048)
        torch.manual_seed(c.seed)
        trunk = build_trunk(c, freeze=()).eval()                              # random smoke weights, same seed
        ds = SliceDataset(c, TRAIN, p.manifest)
        for i in (0, 7, len(ds) - 1):                                         # right features for the right slice
            with torch.no_grad():
                f = gap(trunk(ds[i][0][None], taps=("layer4",))["layer4"])[0].numpy()
            assert np.allclose(f, F[i], atol=1e-4), i
        files = sorted((TMP / "feature_cache" / "features").rglob("*.npz"))
        assert len(files) == (p.split["split"] == TRAIN).sum()                # one file per patient, no temporary left
        _, F2 = ft.slice_features(c, p, TRAIN, dev)
        assert calls["n"] == len(rows) and np.array_equal(F, F2)              # second call: cache only
        # another fold-like split: the same people in other roles are not computed again
        swapped = {TRAIN: TEST, TEST: TRAIN, VAL: VAL}
        q = type(p)(p.slices.assign(split=p.slices["split"].map(swapped)), p.split, p.split_md5,
                    p.manifest.assign(split=p.manifest["split"].map(swapped)), p.manifest_md5, {})
        for fn in (ft.slice_features, ft.patient_features):
            _raises(LeakageError, fn, c, q, TEST, dev)                        # cached or not, the guard applies
        _raises(LeakageError, ft.scan_measures, c, q, TEST)
        with open_test("unit test"):
            _, F3 = ft.slice_features(c, q, TEST, dev)
        assert calls["n"] == len(rows) and np.array_equal(F3, F)
        # one lost patient file: only that patient is computed again
        files[2].unlink()
        _, F4 = ft.slice_features(c, p, TRAIN, dev)
        n_lost = int((rows["patient_id"] == files[2].name[:9]).sum())
        assert calls["n"] == len(rows) + n_lost and np.allclose(F4, F, atol=1e-4)
        _, Fd = ft.slice_features(c, p, TRAIN, dev, ft.DIM)
        assert Fd.shape == F.shape and not np.allclose(Fd, F, atol=1e-3)      # own cache folder, other pixels
    finally:
        ft._extract = real_extract
    ids, X, y = ft.patient_features(c, p, TRAIN, dev)
    assert ids == sorted(ids) and np.allclose(X[0], F[(rows["patient_id"] == ids[0]).to_numpy()].mean(0))
    assert (y == p.split.set_index("patient_id").loc[ids, "label_idx"].to_numpy()).all()


def check_datasets_in_worker_processes():
    """Windows and Kaggle DataLoader workers receive a pickled dataset: every dataset must survive it."""
    import pickle
    from torch.utils.data import DataLoader
    from pipeline.data.datasets import ScanMeasureDataset, SliceDataset, first_item
    c, p = _aprepared()
    back = pickle.loads(pickle.dumps(c))
    assert back.to_dict() == c.to_dict() and back.brain.tissue == c.brain.tissue
    levels = {b: 140.0 for b in p.manifest["bag_id"]}
    ds = SliceDataset(c, VAL, p.manifest, levels)
    got = torch.cat([x for x, _ in DataLoader(ds, batch_size=8, num_workers=2)])
    assert torch.equal(got, torch.stack([ds[i][0] for i in range(len(ds))]))
    sd = ScanMeasureDataset(c, VAL, p.slices)
    for i, item in enumerate(DataLoader(sd, batch_size=1, collate_fn=first_item, num_workers=2)):
        assert item["wm"] == sd[i]["wm"] and np.array_equal(item["M"], sd[i]["M"], equal_nan=True)


def check_probes_use_train_patients_only():
    """Replace every VAL and TEST image by noise: the fitted files of all linear models stay identical."""
    from pipeline.training.dispatch import train_named
    _, p = _aprepared()
    root = _copy_data("noisy_val_test")
    rng = np.random.default_rng(0)
    from PIL import Image
    for rel in p.slices.loc[p.slices["split"] != TRAIN, "path"]:
        Image.fromarray(rng.integers(0, 256, (fx.H, fx.W), dtype=np.uint8)).save(root / rel)
    saved = {}
    for tag, extra in (("clean", []), ("noisy", [f"paths.data_root={root}"])):
        for name in PROBES:
            sets = [f"paths.weights_dir={TMP / ('w_' + tag)}", f"paths.output_dir={TMP / ('o_' + tag)}"] + extra
            path = train_named([SMOKE, AGE60], sets, name, lambda *a: None)
            with np.load(path) as z:
                saved[tag, name] = {k: z[k] for k in z.files}
    for name in PROBES:
        a, b = saved["clean", name], saved["noisy", name]
        assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a), name
    assert {"template/mean", "fusion/w", "frozen_lr/weight", "atrophy/weight"} <= set(saved["clean", "fusion"])
    # the members inside the fusion file are the stand-alone models
    for m in ("frozen_lr", "atrophy"):
        assert np.array_equal(saved["clean", "fusion"][f"{m}/weight"], saved["clean", m][f"{m}/weight"])
    assert (TMP / "o_clean" / "runs" / "atrophy_noclahe_s42" / "alignment_check.png").stat().st_size > 1000


# ================================================================================================ end to end
def _run_cli(*args, configs=(SMOKE,)):
    conf = [a for c in configs for a in ("--config", str(c))]
    r = subprocess.run([sys.executable, "-m", "pipeline", *args, *conf], cwd=ROOT,
                       capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        raise AssertionError(f"`python -m pipeline {' '.join(args)}` failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r.stdout


RUNS = ["xgb_noclahe_s42", "mean_mil_noclahe_s42", "attn_mil_noclahe_s42", "attention_ms_noclahe_s42"]


def check_end_to_end_cli_binary():
    """The 2-class scheme (configs/binary.yaml) still runs end to end with its threshold-based evaluation."""
    import json
    from pipeline.data.prepare import load_prepared
    c = bcfg()
    _run_cli("all", configs=(SMOKE, BIN))
    out, wd = c.path("output_dir"), c.path("weights_dir")
    assert "binary" in out.name and "binary" in c.path("split_csv").name
    for r in RUNS:
        meta = json.loads((wd / f"{r}.meta.json").read_text(encoding="utf-8"))
        assert meta["classes"] == ["NonDemented", "Demented"] and meta["label_scheme"] == "binary"
    comp = json.loads((out / "evaluation" / "comparison.json").read_text(encoding="utf-8"))
    assert sorted(comp["runs"]) == sorted(RUNS) and comp["age_only_baseline"] is not None
    p = load_prepared(c)
    assert comp["n_test_patients"] == (p.split["split"] == TEST).sum() and comp["split_md5"] == p.split_md5
    assert len(comp["pairwise_auc"]) == 6 and all("threshold_from_val" in r for r in comp["runs"].values())
    pred = pd.read_csv(out / "evaluation" / "predictions" / f"{RUNS[1]}_test.csv")
    assert list(pred.columns) == ["patient_id", "y_true", "p_pos", "threshold"]
    assert (out / "gradcam" / "summary.csv").exists()


def check_end_to_end_cli():
    import json
    from pipeline.evaluation.multiclass import AGE_ONLY
    c = cfg()
    _run_cli("all")
    out, wd = c.path("output_dir"), c.path("weights_dir")
    for f in ("data/audit.json", "data/audit.md", "data/split_report.json", "data/leakage_report.json",
              "evaluation/comparison.csv", "evaluation/comparison.md", "gradcam/summary.csv"):
        assert (out / f).exists(), f"missing output {f}"
    runs = RUNS
    for r in runs:
        meta = json.loads((wd / f"{r}.meta.json").read_text(encoding="utf-8"))
        assert meta["classes"] == CLASSES3 and meta["label_scheme"] == "cdr3"
        assert meta.get("head") == ("ordinal" if r != "xgb_noclahe_s42" else None)
    comp = json.loads((out / "evaluation" / "comparison.json").read_text(encoding="utf-8"))
    assert sorted(comp["models"]) == sorted(runs) and sorted(comp["runs"]) == sorted(runs + [AGE_ONLY])
    assert comp["decision"] == "argmax" and comp["classes"] == CLASSES3 and comp["reference"] == AGE_ONLY
    p = _prepared()
    assert comp["n_test_patients"] == (p.split["split"] == TEST).sum() and comp["split_md5"] == p.split_md5
    assert {(r["a"], r["b"]) for r in comp["paired"]} >= {(r, AGE_ONLY) for r in runs}   # "model - age only"
    pred = pd.read_csv(out / "evaluation" / "predictions" / f"{runs[2]}_test.csv")
    assert list(pred.columns) == ["patient_id", "y_true", "p_0", "p_1", "p_2"]
    assert np.allclose(pred[["p_0", "p_1", "p_2"]].sum(1), 1, atol=1e-5)
    md = (out / "evaluation" / "comparison.md").read_text(encoding="utf-8")
    assert "balanced acc." in md and "Confusion" in md
    hist = pd.read_csv(out / "runs" / runs[1] / "history.csv")
    assert {"val_auc", "val_bal_acc", "val_qwk", "val_bag_loss"} <= set(hist.columns)
    cams = pd.read_csv(out / "gradcam" / "summary.csv")
    assert len(cams) == 3 * cfg().explain.n_patients and set(cams["map_size"]) == {"2x2"}
    assert len(list((out / "gradcam").rglob("*.png"))) == len(cams)
    # CLAHE ablation: a second run of one model with preprocessing.use_clahe=true, compared on the same patients
    _run_cli("train", "--model", "mean_mil", "--set", "preprocessing.use_clahe=true")
    meta_on = json.loads((wd / "mean_mil_clahe_s42.meta.json").read_text(encoding="utf-8"))
    meta_off = json.loads((wd / "mean_mil_noclahe_s42.meta.json").read_text(encoding="utf-8"))
    assert meta_on["use_clahe"] and meta_on["preprocessing_hash"] != meta_off["preprocessing_hash"]
    _run_cli("evaluate")
    first = (out / "evaluation" / "comparison.csv").read_text(encoding="utf-8")
    _run_cli("evaluate")
    assert (out / "evaluation" / "comparison.csv").read_text(encoding="utf-8") == first, "evaluation not repeatable"
    assert "mean_mil_clahe_s42" in first


def check_cv_end_to_end_cli():
    import json
    from pipeline.evaluation.cv_pool import fold_configs
    r = _run_cli("cv", "--set", "split.n_folds=3")
    cfgs = fold_configs([SMOKE], ["split.n_folds=3"])
    assert len(cfgs) == 3
    runs = RUNS
    tests = []
    for c in cfgs:
        assert c.path("split_csv").exists() and (c.path("output_dir") / "evaluation" / "comparison.json").exists()
        for run in runs:
            assert (c.path("weights_dir") / f"{run}.meta.json").exists(), (c.split.fold, run)
        sp = pd.read_csv(c.path("split_csv"))
        tests.append(set(sp.loc[sp["split"] == TEST, "patient_id"]))
    assert len(set(str(c.path("weights_dir")) for c in cfgs)) == 3                     # one weights folder per fold
    assert not (tests[0] & tests[1]) and not (tests[0] & tests[2]) and not (tests[1] & tests[2])
    pooled_dir = cfgs[0].path("cv_summary_dir")
    summ = json.loads((pooled_dir / "cv_comparison.json").read_text(encoding="utf-8"))
    assert summ["n_patients"] == fx.N_COHORT == len(set().union(*tests)) and summ["n_folds"] == 3
    assert sorted(summ["runs"]) == sorted(runs + ["age_only (reference)"]) and summ["classes"] == CLASSES3
    assert all(sorted(r["per_fold"]) == ["0", "1", "2"] for r in summ["runs"].values())     # JSON keys are text
    for run in runs:
        d = pd.read_csv(pooled_dir / "predictions" / f"{run}.csv")
        assert len(d) == fx.N_COHORT and d["patient_id"].is_unique and set(d["fold"]) == {0, 1, 2}
        assert (d["pred"] == d[["p_0", "p_1", "p_2"]].to_numpy().argmax(1)).all()
    first = (pooled_dir / "cv_comparison.csv").read_text(encoding="utf-8")
    assert "pooled" in (pooled_dir / "cv_comparison.md").read_text(encoding="utf-8").lower()
    # resumed: every fold is skipped, the pooled evaluation is repeated and identical
    again = _run_cli("cv", "--set", "split.n_folds=3")
    assert again.count("already evaluated") == 3, again[-1500:]
    _run_cli("cv-evaluate", "--set", "split.n_folds=3")
    assert (pooled_dir / "cv_comparison.csv").read_text(encoding="utf-8") == first, "pooled evaluation not repeatable"
    assert "fold 1 of 3" in r
    # a partial run (a fold missing) does not pool
    shutil.rmtree(cfgs[2].path("output_dir") / "evaluation")
    from pipeline.evaluation.cv_pool import CVError, cv_evaluate
    _raises(CVError, cv_evaluate, [SMOKE], ["split.n_folds=3"], lambda *a: None)


def check_cv_end_to_end_age60():
    """Version 4 as it runs on Kaggle: every model of configs/age60.yaml on every fold, then the pooled evaluation."""
    import json
    from pipeline.config import with_sections
    from pipeline.data.guard import open_test
    from pipeline.data.prepare import load_prepared
    from pipeline.evaluation.cv_pool import fold_configs
    from pipeline.training.train_probe import load_probe, predict_patients
    sets = ["split.n_folds=3"]
    _run_cli("cv", "--set", sets[0], configs=(SMOKE, AGE60))
    cfgs = fold_configs([SMOKE, AGE60], sets)
    models = list(cfgs[0].evaluation.models)
    names = [f"{m}_noclahe_s42" for m in models]
    pooled = cfgs[0].path("cv_summary_dir")
    summ = json.loads((pooled / "cv_comparison.json").read_text(encoding="utf-8"))
    ages = STATE["fixture"]["patients"]["age"]
    assert summ["n_patients"] == int((ages >= 60).sum()) and sorted(summ["runs"]) == sorted(names + ["age_only (reference)"])
    for c in cfgs:
        comp = json.loads((c.path("output_dir") / "evaluation" / "comparison.json").read_text(encoding="utf-8"))
        assert all(r["threshold_from_val"] == 0.5 for r in comp["runs"].values())
        weights = sorted(f.name for f in c.path("weights_dir").iterdir() if not f.name.endswith(".json"))
        assert len(weights) == len(models), weights                            # one weight file per model and fold
    # the stored predictions are those of the stored files
    c = cfgs[1]
    p = load_prepared(c)
    for m in PROBES:
        meta = json.loads((c.path("weights_dir") / f"{m}_noclahe_s42.meta.json").read_text(encoding="utf-8"))
        assert meta["kind"] == "probe" and meta["label_scheme"] == "age60" and meta["split_md5"] == p.split_md5
        parts = load_probe(c.path("weights_dir") / meta["checkpoint"], meta["members"])
        with open_test("unit test"):
            ids, prob, _ = predict_patients(with_sections(c, meta["config"]), p, TEST, torch.device("cpu"), m, *parts)
        d = pd.read_csv(c.path("output_dir") / "evaluation" / "predictions" / f"{m}_noclahe_s42_test.csv")
        assert d["patient_id"].tolist() == list(ids) and np.allclose(d["p_pos"], prob, atol=1e-9)
    first = (pooled / "cv_comparison.csv").read_text(encoding="utf-8")
    assert _run_cli("cv", "--set", sets[0], configs=(SMOKE, AGE60)).count("already evaluated") == 3
    assert (pooled / "cv_comparison.csv").read_text(encoding="utf-8") == first


def check_memprobe():
    from pipeline.training.memprobe import run_memprobe
    rows = run_memprobe([SMOKE], [f"paths.output_dir={TMP / 'memprobe'}"], steps=1, log=lambda *a: None)
    assert [r["model"] for r in rows] == ["mean_mil", "attn_mil", "attention_ms"]
    assert all("error" not in r and r["seconds_per_step"] > 0 for r in rows), rows


CHECKS = [check_config, check_no_dataset_constants_in_code, check_index, check_metadata_and_cohort, check_split,
          check_split_file_reuse, check_eval_manifest, check_test_guard, check_leakage_checks_catch_planted_leaks,
          check_clahe, check_geometry_and_roi, check_augmentation, check_model_shapes_and_invariances,
          check_chunking_and_checkpointing_are_exact, check_gradient_accumulation_is_exact, check_freeze_policy,
          check_tiny_overfit, check_determinism, check_checkpoint_roundtrip, check_metrics, check_ordinal_head,
          check_multiclass_metrics,
          check_gradcam_closed_form_mean_mil, check_gradcam_split_graph_equals_full_graph,
          check_gradcam_matches_tensorflow_compute_cams, check_cv_config_paths,
          check_cv_folds_partition_the_cohort, check_cv_pooled_statistics, check_cv_pooled_multiclass,
          check_age60_config, check_models_need_two_classes, check_brain_measures, check_slice_alignment,
          check_linear_probe_and_fusion, check_frozen_feature_cache, check_datasets_in_worker_processes,
          check_probes_use_train_patients_only,
          check_end_to_end_cli, check_end_to_end_cli_binary, check_cv_end_to_end_cli, check_cv_end_to_end_age60,
          check_memprobe]
SLOW = {check_end_to_end_cli, check_end_to_end_cli_binary, check_cv_end_to_end_cli, check_cv_end_to_end_age60,
        check_memprobe}


def main():
    fast = "--fast" in sys.argv
    if WORK.exists():
        shutil.rmtree(WORK)
    TMP.mkdir(parents=True)
    STATE["fixture"] = fx.build(WORK / "data")
    failed, run = 0, 0
    for check in CHECKS:
        if fast and check in SLOW:
            print(f"SKIP {check.__name__} (--fast)")
            continue
        run += 1
        try:
            check()
            print(f"PASS {check.__name__}", flush=True)
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {check.__name__}", flush=True)
            traceback.print_exc()
    print(f"{run - failed}/{run} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
