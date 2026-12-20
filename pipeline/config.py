"""Configuration: YAML files + command-line overrides, validated against the base file.

    cfg = load_config(["configs/oasis1.yaml", "configs/kaggle.yaml"], ["train.epochs=5", "model.name=mean_mil"])
    cfg.train.epochs            -> 5
    cfg.path("data_root")       -> absolute Path

- A file may start from another one with `_base_: other.yaml` (relative to that file); a file is applied once even if
  several --config files lead to it, in the order of its first appearance.
- Every key set by an overlay or by --set must already exist in the base chain, except below the free-form mappings
  listed in `_free_form_` (e.g. data.class_map): a typo stops the run instead of being silently ignored.
- Values given with --set are parsed as YAML (so 5 -> int, true -> bool, [1, 2] -> list); "1e-5" -> float.
- Paths in `paths:` are resolved against the repository root; `{seed}`, `{fold}`, `{n_folds}`, `{labels}` are replaced
  (kfold: one split file, one output_dir and one weights_dir per fold, see _resolve_paths).
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
_META_KEYS = ("_base_", "_free_form_")


class ConfigError(ValueError):
    pass


class Cfg:
    """Read-only attribute view of a nested dict (cfg.a.b), dicts are wrapped on access."""

    __slots__ = ("_d",)

    def __init__(self, d: dict):
        object.__setattr__(self, "_d", d)

    def __getattr__(self, key):
        try:
            v = self._d[key]
        except KeyError:
            raise AttributeError(f"config has no key {key!r} (keys: {sorted(self._d)})") from None
        return Cfg(v) if isinstance(v, dict) else v

    def __getitem__(self, key):
        return self.__getattr__(key)

    def __contains__(self, key):
        return key in self._d

    def __setattr__(self, key, value):
        raise ConfigError("the configuration is read-only: use --set or a YAML overlay")

    def __reduce__(self):
        # __getattr__ breaks the default pickling; datasets holding a Cfg are sent to the DataLoader workers
        return Cfg, (self._d,)

    def get(self, dotted: str, default=None):
        node = self._d
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def keys(self):
        return self._d.keys()

    def items(self):
        return ((k, Cfg(v) if isinstance(v, dict) else v) for k, v in self._d.items())

    def to_dict(self) -> dict:
        return copy.deepcopy(self._d)

    def path(self, key: str) -> Path:
        return Path(self._d["paths"][key])

    def __repr__(self):
        return f"Cfg({json.dumps(self._d, default=str)[:200]}...)"


# ---------------------------------------------------------------------------------------------------- loading
def _read_chain(path: Path, seen=()) -> list[tuple[Path, dict]]:
    path = Path(path).resolve()
    if path in seen:
        raise ConfigError(f"circular _base_ in {path}")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: the top level must be a mapping")
    chain = []
    if data.get("_base_"):
        chain = _read_chain(path.parent / data["_base_"], seen + (path,))
    return chain + [(path, data)]


def _merge(base: dict, over: dict, free: set, prefix: str = "", strict: bool = True) -> dict:
    out = copy.deepcopy(base)
    for key, value in over.items():
        if key in _META_KEYS:
            continue
        dotted = f"{prefix}{key}"
        if strict and key not in out and not _is_free(prefix.rstrip("."), free):
            raise ConfigError(f"unknown config key {dotted!r} (not in the base configuration)")
        if isinstance(value, dict) and isinstance(out.get(key), dict) and dotted not in free:
            out[key] = _merge(out[key], value, free, dotted + ".", strict)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _is_free(dotted_parent: str, free: set) -> bool:
    return any(dotted_parent == f or dotted_parent.startswith(f + ".") for f in free)


def _parse_value(text: str):
    value = yaml.safe_load(text)
    if isinstance(value, str):  # YAML 1.1 reads "1e-5" as a string
        try:
            return float(value)
        except ValueError:
            return value
    return value


def _apply_set(d: dict, assignment: str, free: set) -> dict:
    if "=" not in assignment:
        raise ConfigError(f"--set expects key=value, got {assignment!r}")
    dotted, text = assignment.split("=", 1)
    parts = dotted.strip().split(".")
    over = node = {}
    for p in parts[:-1]:
        node[p] = {}
        node = node[p]
    node[parts[-1]] = _parse_value(text)
    return _merge(d, over, free)


_CV_KEYS = ("split_csv_kfold", "cv_subdir", "cv_summary_subdir")   # templates: kept relative, used only by kfold


def _absolute(text: str) -> str:
    p = Path(text)
    # a leading "/" is absolute everywhere (e.g. /kaggle/... read on Windows stays as written)
    return text if text.startswith("/") else str(p if p.is_absolute() else (REPO_ROOT / p).resolve())


def _join(base: str, sub: str) -> str:
    return _absolute(base.rstrip("/\\") + "/" + sub)


def _resolve_paths(d: dict) -> None:
    """Resolve `paths:` against the repository root; placeholders {seed}, {fold}, {n_folds}, {labels}
    ({labels} = data.label_scheme, so runs with different label definitions never share a split file or a folder).

    With split.method = kfold, every fold is a run of its own: split_csv becomes paths.split_csv_kfold, output_dir and
    weights_dir get the sub-folder paths.cv_subdir (cache_dir stays shared), and paths.cv_summary_dir (pooled
    out-of-fold results) is added.
    """
    split = d["split"]
    fmt = {"seed": d["seed"], "fold": split["fold"], "n_folds": split["n_folds"], "labels": d["data"]["label_scheme"]}
    paths = d.get("paths", {})
    for key, value in paths.items():
        if value is None:
            continue
        text = str(value).format(**fmt)
        paths[key] = text if key in _CV_KEYS else _absolute(text)
    if split["method"] == "kfold":
        paths["cv_summary_dir"] = _join(paths["output_dir"], paths["cv_summary_subdir"])
        paths["split_csv"] = _absolute(paths["split_csv_kfold"])
        for key in ("output_dir", "weights_dir"):
            paths[key] = _join(paths[key], paths["cv_subdir"])


def load_config(files, overrides=()) -> Cfg:
    files = list(files) if not isinstance(files, (str, Path)) else [files]
    if not files:
        raise ConfigError("give at least one --config file")
    chain, loaded = [], set()
    for f in files:
        for path, layer in _read_chain(Path(f)):
            # a file already applied is not applied again: with `--config oasis1 --config binary --config kaggle`,
            # the `_base_: oasis1.yaml` of kaggle.yaml must not undo binary.yaml
            if path not in loaded:
                loaded.add(path)
                chain.append(layer)
    base = {k: v for k, v in chain[0].items() if k not in _META_KEYS}
    free = set()
    for layer in chain:
        free |= set(layer.get("_free_form_", []))
    merged = base
    for layer in chain[1:]:
        merged = _merge(merged, layer, free)
    for assignment in overrides or ():
        merged = _apply_set(merged, assignment, free)
    _validate(merged)
    _resolve_paths(merged)
    return Cfg(merged)


def _validate(d: dict) -> None:
    data = d["data"]
    classes = data["classes"]
    if len(set(classes)) != len(classes) or len(classes) < 2:
        raise ConfigError(f"data.classes must hold >= 2 distinct names, got {classes}")
    unknown = sorted(set(data["class_map"].values()) - set(classes))
    if unknown:
        raise ConfigError(f"data.class_map maps to {unknown}, which are not in data.classes")
    if len(classes) == 2 and data["positive_class"] not in classes:
        raise ConfigError(f"data.positive_class {data['positive_class']!r} is not in data.classes")
    if len(classes) > 2 and data["positive_class"] not in (None, *classes):
        raise ConfigError(f"data.positive_class must be null or one of data.classes, got {data['positive_class']!r}")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", str(data["label_scheme"])):
        raise ConfigError(f"data.label_scheme is used in file names: letters, digits, _ and - only, got "
                          f"{data['label_scheme']!r}")
    if d["model"]["head"] not in ("softmax", "ordinal"):
        raise ConfigError(f"model.head must be softmax or ordinal, got {d['model']['head']!r}")
    s = d["split"]
    if not (0 < s["test_frac"] < 1 and 0 < s["val_frac"] < 1):
        raise ConfigError("split.test_frac and split.val_frac must be in (0, 1)")
    if s["method"] not in ("holdout", "kfold"):
        raise ConfigError(f"split.method must be holdout or kfold, got {s['method']!r}")
    if s["method"] == "kfold" and not (s["n_folds"] >= 2 and 0 <= s["fold"] < s["n_folds"]):
        raise ConfigError(f"split.fold must be in [0, n_folds) and n_folds >= 2, got fold={s['fold']} "
                          f"n_folds={s['n_folds']}")
    roi = d["preprocessing"]["roi"]["mode"]
    if roi not in ("none", "foreground_bbox"):
        raise ConfigError(f"preprocessing.roi.mode must be none or foreground_bbox, got {roi!r}")
    members = d["fusion"]["members"]
    if len(members) != 2 or len(set(members)) != 2 or set(members) - {"frozen_lr", "frozen_lr_dim", "atrophy"}:
        raise ConfigError(f"fusion.members must be two of frozen_lr, frozen_lr_dim, atrophy, got {members}")
    lo, hi = d["fusion"]["weight_range"]
    if not 0 <= lo <= hi <= 1:
        raise ConfigError(f"fusion.weight_range must satisfy 0 <= low <= high <= 1, got {[lo, hi]}")
    bands = d["atrophy"]["bands"]
    if len(bands) < 2 or any(a >= b for a, b in zip(bands[:-1], bands[1:])):
        raise ConfigError(f"atrophy.bands must be increasing slice numbers, got {bands}")


# ---------------------------------------------------------------------------------------------------- helpers
def section_hash(cfg: Cfg, *dotted: str) -> str:
    """Short md5 of some config sections, for cache keys (e.g. section_hash(cfg, 'preprocessing'))."""
    payload = {k: cfg.get(k) for k in dotted}
    return hashlib.md5(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:10]


def run_name(cfg: Cfg, model_name: str = None) -> str:
    return cfg.run.name_template.format(model=model_name or cfg.model.name,
                                        clahe="clahe" if cfg.preprocessing.use_clahe else "noclahe",
                                        seed=cfg.seed)


def save_resolved(cfg: Cfg, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False, allow_unicode=True)


def with_sections(cfg: Cfg, run_config: dict, sections=("preprocessing", "model", "bags", "xgb", "run", "frozen",
                                                       "brain", "atrophy", "fusion")) -> Cfg:
    """Current config (paths, split, evaluation) + the model-defining sections a run was trained with (runs older
    than a section do not have it: the current one is kept, they do not use it)."""
    d = cfg.to_dict()
    for s in sections:
        if s in run_config:
            d[s] = copy.deepcopy(run_config[s])
    d["seed"] = run_config.get("seed", d["seed"])
    return Cfg(d)


def positive_index(cfg: Cfg) -> int:
    """Index of the class whose probability is `p_pos`: data.positive_class with 2 classes; with more (ordered)
    classes, positive_class if given, else the last (most severe) class."""
    classes = list(cfg.data.classes)
    pos = cfg.data.positive_class
    return classes.index(pos) if pos is not None else len(classes) - 1
