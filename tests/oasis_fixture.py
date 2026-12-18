"""Synthetic OASIS-1-like dataset for the pipeline tests (no real data needed).

Same layout and names as the Kaggle "imagesoasis" set:
    <root>/Data/<raw class>/OAS1_<id>_MR<k>_mpr-<j>_<slice>.jpg      (class folders with spaces, as on Kaggle)
    <root>/oasis_cross-sectional.csv                                  (ID, M/F, Age, MMSE, CDR, ...)
and the traps the pipeline must handle:
  - non-square grey slices (H x W = 48 x 80), black background, the first slice of every scan blank (identical bytes
    across patients: harmless duplicates);
  - patients with several scans (mpr-1..3) and two "reliability" patients with a second session (MR2);
  - patient ids not ordered by class;
  - 3 young patients (age 22, 30 and exactly 35) without CDR, excluded by the rule age > 35; one older patient without
    CDR (kept: missing_cdr=keep); CSV rows for people without images;
  - a learnable signal: the dark "ventricles" are larger for the demented classes; each person has a fixed texture
    (identity), each scan its own noise.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

H, W = 48, 80
SLICES = list(range(100, 108))            # 8 slices per scan, slice 100 is blank
PLAN = [("Non Demented", 0.0, 14), ("Very mild Dementia", 0.5, 6), ("Mild Dementia", 1.0, 4),
        ("Moderate Dementia", 2.0, 2)]
VENTRICLE = {"Non Demented": 0.14, "Very mild Dementia": 0.30, "Mild Dementia": 0.34, "Moderate Dementia": 0.38}
YOUNG_AGES = (22, 30, 35)                 # the first three Non Demented patients
N_COHORT = sum(n for _, _, n in PLAN) - len(YOUNG_AGES)


def _texture(rng, h, w, amplitude):
    """Smooth random field: the person's 'anatomy' (shared by all their scans)."""
    small = rng.normal(0, 1, (h // 8 + 2, w // 8 + 2)).astype("float32")
    big = np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC), dtype="float32")
    return amplitude * big / (np.abs(big).max() + 1e-6)


def slice_image(raw_class, j, n, person, scan_rng):
    """One axial slice (uint8 H x W). j = index in the scan (0 = blank)."""
    if j == 0:
        return np.zeros((H, W), np.uint8)
    yy, xx = np.mgrid[0:H, 0:W].astype("float32")
    s = 0.6 + 0.4 * np.sin(np.pi * (j + 0.5) / n)
    cy, cx = H / 2 + person["dy"], W / 2 + person["dx"]
    ry, rx = 0.42 * H * s, 0.36 * W * s
    head = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
    v = VENTRICLE[raw_class]
    vent = ((yy - cy) / (v * ry * 1.6)) ** 2 + ((xx - cx) / (v * rx)) ** 2 <= 1
    img = 140 + person["texture"] + scan_rng.normal(0, 5, (H, W))
    img[vent] = 35 + scan_rng.normal(0, 3, int(vent.sum()))
    img[~head] = 0
    return np.clip(img, 0, 255).astype(np.uint8)


def build(root, seed: int = 0, fresh: bool = True) -> dict:
    root = Path(root)
    if fresh and root.exists():
        shutil.rmtree(root)
    data = root / "Data"
    rng = np.random.default_rng(seed)
    n_total = sum(n for _, _, n in PLAN)
    ids = rng.permutation(np.arange(1, n_total + 1))      # ids not ordered by class
    rows, patients, k = [], [], 0
    for raw_class, cdr, n in PLAN:
        (data / raw_class).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            pid = f"OAS1_{ids[k]:04d}"
            k += 1
            prng = np.random.default_rng(seed * 1000 + int(ids[k - 1]))
            person = {"dy": float(prng.uniform(-2, 2)), "dx": float(prng.uniform(-3, 3)),
                      "texture": _texture(prng, H, W, 28)}
            if raw_class == "Non Demented" and i < len(YOUNG_AGES):
                age, p_cdr = YOUNG_AGES[i], np.nan
            elif raw_class == "Non Demented":
                age, p_cdr = int(prng.integers(45, 86)), (np.nan if i == len(YOUNG_AGES) else cdr)
            else:
                age, p_cdr = int(prng.integers(62, 91)), cdr
            sessions = ["MR1", "MR2"] if (raw_class == "Non Demented" and i == 4) or \
                (raw_class == "Very mild Dementia" and i == 0) else ["MR1"]
            n_scans = 1 + int(i % 3 != 0) + int(i % 5 == 0)
            for si, session in enumerate(sessions):
                for m in range(1, n_scans + 1):
                    srng = np.random.default_rng([seed, int(ids[k - 1]), si, m])
                    for j, sl in enumerate(SLICES):
                        img = slice_image(raw_class, j, len(SLICES), person, srng)
                        Image.fromarray(img).save(data / raw_class / f"{pid}_{session}_mpr-{m}_{sl}.jpg", quality=95)
                rows.append({"ID": f"{pid}_{session}", "M/F": "F", "Hand": "R", "Age": age, "Educ": 3, "SES": 2,
                             "MMSE": 29, "CDR": p_cdr if session == "MR1" else np.nan, "eTIV": 1500, "nWBV": 0.75,
                             "ASF": 1.2, "Delay": np.nan if session == "MR1" else 20})
            patients.append({"patient_id": pid, "raw_class": raw_class, "age": age, "cdr": p_cdr,
                             "n_sessions": len(sessions), "n_scans": n_scans * len(sessions)})
    for extra in range(n_total + 1, n_total + 4):                 # people in the CSV without images
        rows.append({"ID": f"OAS1_{extra:04d}_MR1", "M/F": "M", "Hand": "R", "Age": 70, "Educ": 2, "SES": 3,
                     "MMSE": 27, "CDR": 0.5, "eTIV": 1400, "nWBV": 0.7, "ASF": 1.3, "Delay": np.nan})
    csv = root / "oasis_cross-sectional.csv"
    pd.DataFrame(rows).sample(frac=1.0, random_state=seed).to_csv(csv, index=False)
    pat = pd.DataFrame(patients).sort_values("patient_id").reset_index(drop=True)
    return {"root": root, "data_root": data, "metadata_csv": csv, "patients": pat,
            "n_images": int(sum(len(SLICES) * p["n_scans"] for p in patients))}
