"""Split the Alzheimer MRI dataset ONCE and let every team member reproduce exactly the same split.

    python -m src.split_data --data-dir "path/to/Dataset"

- If splits/split_seed42.csv does not exist: makes a stratified 80/10/10 split with SEED and writes the CSV
  (commit that file to git).
- If it exists: reuses it, checks every image against its md5, and rebuilds data/Splitted/ from it.
  So everyone gets identical train/val/test sets, whatever their OS or library versions.

Only the standard library is used, so it runs on Kaggle, Colab or a local machine.
"""
import argparse
import csv
import hashlib
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

from src.config import CLASS_NAMES, IMG_EXTENSIONS, SEED, SPLIT_CSV, SPLIT_DIR, SPLIT_RATIOS

FIELDS = ["path", "label", "label_idx", "split", "md5"]


def _canonical(name: str) -> str:
    return name.lower().replace("_", "").replace(" ", "").replace("-", "")


def find_class_dirs(data_dir: Path) -> dict:
    """Map each CLASS_NAMES entry to its folder (accepts MildDemented, Mild_Demented, mild demented, ...)."""
    wanted = {_canonical(c): c for c in CLASS_NAMES}
    for root in [data_dir, *sorted(p for p in data_dir.rglob("*") if p.is_dir())]:
        found = {wanted[_canonical(d.name)]: d for d in root.iterdir() if d.is_dir() and _canonical(d.name) in wanted}
        if len(found) == len(CLASS_NAMES):
            return found
    sys.exit(f"Could not find the 4 class folders {CLASS_NAMES} under {data_dir}")


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def make_split(data_dir: Path) -> list:
    """Stratified split: each class is shuffled with SEED and cut 80/10/10 on its own."""
    rows = []
    rng = random.Random(SEED)
    class_dirs = find_class_dirs(data_dir)
    for idx, label in enumerate(CLASS_NAMES):
        class_dir = class_dirs[label]
        files = sorted(p for p in class_dir.iterdir() if p.suffix.lower() in IMG_EXTENSIONS)  # sorted -> same order on every OS
        rng.shuffle(files)
        n_train = round(len(files) * SPLIT_RATIOS["train"])
        n_val = round(len(files) * SPLIT_RATIOS["val"])
        for i, f in enumerate(files):
            split = "train" if i < n_train else "val" if i < n_train + n_val else "test"
            rows.append({"path": f"{label}/{f.name}", "label": label, "label_idx": idx, "split": split, "md5": md5(f)})
    return rows


def materialize(rows: list, data_dir: Path, out_dir: Path, overwrite: bool) -> None:
    """Copy the images into out_dir/{train,val,test}/<class>/ for flow_from_directory / image_dataset_from_directory."""
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        sys.exit(f"{out_dir} is not empty. Re-run with --overwrite to rebuild it.")
    class_dirs = find_class_dirs(data_dir)
    sources = [class_dirs[r["label"]] / Path(r["path"]).name for r in rows]
    bad = [r["path"] for r, src in zip(rows, sources) if not src.exists() or md5(src) != r["md5"]]
    if bad:  # check everything BEFORE touching out_dir
        sys.exit(f"{len(bad)} images are missing or differ from the split file (e.g. {bad[:3]}). "
                 "Your copy of the dataset is not the one the split was made from.")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for r, src in zip(rows, sources):
        dst = out_dir / r["split"] / r["label"] / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def report(rows: list) -> None:
    counts = Counter((r["split"], r["label"]) for r in rows)
    print(f"{'class':<20}" + "".join(f"{s:>8}" for s in SPLIT_RATIOS))
    for label in CLASS_NAMES:
        print(f"{label:<20}" + "".join(f"{counts[(s, label)]:>8}" for s in SPLIT_RATIOS))
    print(f"{'total':<20}" + "".join(f"{sum(counts[(s, c)] for c in CLASS_NAMES):>8}" for s in SPLIT_RATIOS))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, type=Path, help="raw dataset folder that contains the 4 class folders")
    ap.add_argument("--out-dir", type=Path, default=SPLIT_DIR, help=f"default: {SPLIT_DIR}")
    ap.add_argument("--csv-only", action="store_true", help="only write/check the CSV, do not copy images")
    ap.add_argument("--overwrite", action="store_true", help="rebuild --out-dir if it is not empty")
    ap.add_argument("--regenerate", action="store_true", help="make a NEW split even if the CSV exists (avoid!)")
    args = ap.parse_args()

    if SPLIT_CSV.exists() and not args.regenerate:
        with open(SPLIT_CSV, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        print(f"Reusing {SPLIT_CSV.relative_to(SPLIT_CSV.parents[1])} ({len(rows)} images)")
    else:
        rows = make_split(args.data_dir)
        SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
        with open(SPLIT_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {SPLIT_CSV} (seed={SEED}). Commit this file so the team shares the split.")

    report(rows)
    if not args.csv_only:
        materialize(rows, args.data_dir, args.out_dir, args.overwrite)
        print(f"Images copied to {args.out_dir}")


if __name__ == "__main__":
    main()
