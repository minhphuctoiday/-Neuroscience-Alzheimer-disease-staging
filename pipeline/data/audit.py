"""Automatic audit of the raw image set, run BEFORE any split or preprocessing decision:

    python -m pipeline audit --config configs/oasis1.yaml      -> output_dir/data/audit.json + audit.md

  1. folders: every sub-folder of data_root with its image count, compared with data.class_map;
  2. file names: share matching data.filename_regex, examples of the others;
  3. classes: images and patients per raw class and per model label, patients found in several class folders;
  4. per patient: slices, sessions (MR1/MR2), scans per session (mpr-k), slices per scan;
  5. image format (header of EVERY file): width x height, PIL mode;
  6. decoded sample (audit.decode_sample images, seeded): channels, whether colour channels are identical (grey stored
     as RGB), intensity range, black-background share, size of the tissue bounding box (how much a crop could remove);
  7. exact duplicates (md5 of the file bytes): within a patient, across patients, across classes;
  8. metadata: coverage of the image patients, CDR consistency, age per label and the effect of the cohort rule.
The audit never raises on a data problem: it reports it (`build_index` / `split` are the strict ones).
"""
from __future__ import annotations

import hashlib
import io
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image

from pipeline.config import Cfg
from pipeline.data.index import _images_under, scan_index
from pipeline.data.metadata import MetadataError, apply_cohort, build_patient_table, load_metadata
from pipeline.utils import write_json


def _describe(s: pd.Series) -> dict:
    s = pd.Series(s).dropna().astype(float)
    if s.empty:
        return {"n": 0}
    return {"n": int(len(s)), "min": float(s.min()), "median": float(s.median()), "mean": float(s.mean()),
            "max": float(s.max())}


def _image_stats(img: Image.Image, threshold: float) -> dict:
    arr = np.asarray(img)
    channels = 1 if arr.ndim == 2 else arr.shape[2]
    same = True
    if channels >= 3:
        same = bool((arr[..., 0] == arr[..., 1]).all() and (arr[..., 1] == arr[..., 2]).all())
    gray = np.asarray(img.convert("L"), dtype=np.uint8)
    fg = gray > threshold
    h, w = gray.shape
    out = {"channels": channels, "channels_identical": same, "min": int(gray.min()), "max": int(gray.max()),
           "mean": float(gray.mean()), "foreground_share": float(fg.mean())}
    if fg.any():
        ys, xs = np.where(fg)
        bh, bw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
        out.update(bbox_area_share=float(bh * bw / (h * w)), bbox_aspect=float(bw / bh),
                   touches_border=bool(ys.min() == 0 or xs.min() == 0 or ys.max() == h - 1 or xs.max() == w - 1))
    return out


def run_audit(cfg: Cfg, log=print) -> dict:
    root = cfg.path("data_root")
    a = cfg.audit
    res = scan_index(cfg)
    df = res.slices
    report = {"data_root": str(root)}

    # 1. folders
    exts = cfg.data.image_extensions
    folders = {c.name: len(_images_under(c, exts)) for c in sorted(p for p in root.iterdir() if p.is_dir())}
    report["folders"] = {"found": folders, "in_class_map": list(cfg.data.class_map.to_dict()),
                         "missing": res.missing_folders, "not_in_class_map": res.extra_folders}

    # 2. file names
    n_files = len(df) + len(res.unmatched)
    report["filename_regex"] = {"regex": cfg.data.filename_regex, "files": n_files, "matched": int(len(df)),
                                "unmatched": len(res.unmatched), "unmatched_examples": res.unmatched[:20]}
    if df.empty:
        report["error"] = "no file matches data.filename_regex"
        _write(cfg, report, log)
        return report

    # 3. classes
    pat = df.groupby("patient_id").agg(raw_class=("raw_class", "first"), label=("label", "first"),
                                       n_slices=("path", "size"), n_sessions=("session", "nunique"))
    report["classes"] = {
        "images_by_raw_class": df["raw_class"].value_counts().to_dict(),
        "images_by_label": df["label"].value_counts().to_dict(),
        "patients_by_raw_class": pat["raw_class"].value_counts().to_dict(),
        "patients_by_label": pat["label"].value_counts().to_dict(),
        "patients_in_several_class_folders": res.multi_label_patients,
    }

    # 4. per patient structure
    per_scan = df.groupby(["patient_id", "session", "scan"]).size()
    scans_per_session = df[["patient_id", "session", "scan"]].drop_duplicates().groupby(["patient_id", "session"]).size()
    report["structure"] = {
        "patients": int(len(pat)), "images": int(len(df)),
        "slices_per_patient": _describe(pat["n_slices"]),
        "sessions_per_patient": pat["n_sessions"].value_counts().sort_index().to_dict(),
        "patients_with_several_sessions": sorted(pat.index[pat["n_sessions"] > 1].tolist()),
        "scans_per_session": scans_per_session.value_counts().sort_index().to_dict(),
        "slices_per_scan": _describe(per_scan),
        "slice_numbers": _describe(df["slice"]),
        "note": "the patient id ignores session and scan: every MR1/MR2 session and mpr-k scan of a person is one "
                "group in the split",
    }

    # 5 + 7. one pass over the files: header (size, mode) and md5
    sizes, modes, md5s = Counter(), Counter(), []
    for rel in df["path"]:
        data = (root / rel).read_bytes()
        if a.md5:
            md5s.append(hashlib.md5(data).hexdigest())
        with Image.open(io.BytesIO(data)) as im:
            sizes[f"{im.width}x{im.height}"] += 1
            modes[im.mode] += 1
    report["format"] = {"sizes": dict(sizes.most_common()), "modes": dict(modes)}
    if a.md5:
        d = df.assign(md5=md5s)
        groups = d.groupby("md5")
        dup = d[groups["path"].transform("size") > 1]
        across_pat = groups["patient_id"].nunique()
        across_cls = groups["label"].nunique()
        report["duplicates"] = {
            "files_in_duplicate_groups": int(len(dup)),
            "groups": int(dup["md5"].nunique()),
            "groups_across_patients": int((across_pat > 1).sum()),
            "groups_across_labels": int((across_cls > 1).sum()),
            "examples_across_patients": [sorted(g["path"].tolist())[:4] for _, g in dup.groupby("md5")
                                         if g["patient_id"].nunique() > 1][:10],
            "note": "identical files of ONE patient are harmless for the split (they stay together); across patients "
                    "they would leak and are re-checked between splits by `check-leakage`",
        }

    # 6. decoded sample
    rng = np.random.default_rng(cfg.seed)
    k = len(df) if not a.decode_sample else min(int(a.decode_sample), len(df))
    sample = df.iloc[np.sort(rng.choice(len(df), size=k, replace=False))]
    stats = []
    for rel in sample["path"]:
        with Image.open(root / rel) as im:
            stats.append(_image_stats(im, a.foreground_threshold))
    st = pd.DataFrame(stats)
    report["decoded_sample"] = {
        "n": int(len(st)), "channels": st["channels"].value_counts().to_dict(),
        "colour_channels_identical": bool(st["channels_identical"].all()),
        "intensity_min": _describe(st["min"]), "intensity_max": _describe(st["max"]),
        "mean_intensity": _describe(st["mean"]), "foreground_share": _describe(st["foreground_share"]),
        "tissue_bbox_area_share": _describe(st.get("bbox_area_share", pd.Series(dtype=float))),
        "tissue_bbox_aspect_w_over_h": _describe(st.get("bbox_aspect", pd.Series(dtype=float))),
        "tissue_touches_border_share": float(st["touches_border"].mean()) if "touches_border" in st else None,
        "empty_slices_share": float((st["foreground_share"] == 0).mean()),
    }

    # 8. metadata and cohort
    try:
        meta = load_metadata(cfg)
        patients, meta_report = build_patient_table(df, meta, cfg)
        report["metadata"] = meta_report
        if meta is not None:
            report["metadata"]["age_by_label_all_patients"] = {
                lab: _describe(g["age"]) for lab, g in patients.groupby("label")}
            _, cohort_report = apply_cohort(patients, cfg)
            report["cohort"] = cohort_report
    except (MetadataError, FileNotFoundError) as e:
        report["metadata"] = {"error": str(e)}

    report["recommendations"] = _recommend(report, cfg)
    _write(cfg, report, log)
    return report


def _recommend(r: dict, cfg: Cfg) -> list:
    out = []
    sizes = r.get("format", {}).get("sizes", {})
    if sizes:
        top = next(iter(sizes))
        w, h = (int(v) for v in top.split("x"))
        out.append(f"most common size {top}: images are padded to a square of side {max(w, h)} then resized to "
                   f"preprocessing.image_size={cfg.preprocessing.image_size} (no crop, aspect ratio kept)")
        if len(sizes) > 1:
            out.append(f"{len(sizes)} different sizes: padding to a square keeps every one undistorted")
    ds = r.get("decoded_sample", {})
    if ds and ds.get("colour_channels_identical"):
        out.append("colour channels are identical (grey images): read as one channel, copied to 3 for ImageNet")
    if ds.get("tissue_bbox_area_share", {}).get("median", 1) < 0.6:
        out.append("tissue fills a small part of the frame: roi.mode=foreground_bbox would drop only black margins "
                   "(lossless), keep roi.mode=none for the main runs")
    if ds.get("empty_slices_share", 0) > 0:
        out.append(f"{ds['empty_slices_share']:.1%} of sampled slices are empty (no tissue above the threshold)")
    dup = r.get("duplicates", {})
    if dup.get("groups_across_patients"):
        out.append(f"{dup['groups_across_patients']} groups of identical files span several patients: inspect them")
    if r.get("classes", {}).get("patients_in_several_class_folders"):
        out.append("some patients appear in several class folders: build_index refuses this dataset as is")
    if "error" in r.get("metadata", {}):
        out.append("metadata problem: " + r["metadata"]["error"])
    coh = r.get("cohort", {})
    if coh.get("age_by_label"):
        ages = {k: round(v["mean"], 1) for k, v in coh["age_by_label"].items()}
        out.append(f"mean age per label after the cohort rule: {ages}. The age gap that remains is reported per "
                   "split and checked against the model scores (evaluation residual_age_test, age_only baseline)")
    per_scan = r.get("structure", {}).get("slices_per_scan", {})
    if per_scan.get("min", 0) > 1:
        out.append(f"{per_scan['min']:.0f}-{per_scan['max']:.0f} slices per scan: the slices of one scan form a bag "
                   f"(MIL); bags.train_slices={cfg.bags.train_slices} are sampled per training bag")
    return out


def _write(cfg: Cfg, report: dict, log) -> None:
    out = cfg.path("output_dir") / "data"
    write_json(out / "audit.json", report)
    lines = ["# Data audit", "", f"data_root: `{report['data_root']}`", ""]
    for section in ("folders", "filename_regex", "classes", "structure", "format", "duplicates", "decoded_sample",
                    "metadata", "cohort"):
        if section in report:
            lines += [f"## {section}", "", "```", _short(report[section]), "```", ""]
    lines += ["## recommendations", ""] + [f"- {x}" for x in report.get("recommendations", [])]
    (out / "audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"audit -> {out / 'audit.json'}")
    for x in report.get("recommendations", []):
        log(f"  - {x}")


def _short(obj, limit: int = 40) -> str:
    import json

    def trim(o):
        if isinstance(o, list) and len(o) > limit:
            return o[:limit] + [f"... {len(o) - limit} more"]
        if isinstance(o, dict):
            return {k: trim(v) for k, v in o.items()}
        return o
    return json.dumps(trim(obj), indent=2, default=str, ensure_ascii=False)
