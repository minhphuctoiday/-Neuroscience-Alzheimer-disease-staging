"""Small helpers: hashing, JSON with numpy values, environment facts recorded next to every result."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np

from pipeline.config import REPO_ROOT


def file_md5(path) -> str | None:
    path = Path(path)
    if not path.exists():
        return None
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def frame_md5(df) -> str:
    """md5 of a DataFrame's CSV text (row order matters): identifies e.g. the evaluation slice manifest."""
    return hashlib.md5(df.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    raise TypeError(f"not JSON serialisable: {type(o)}")


def to_jsonable(obj):
    """Deep copy with only JSON types (numpy scalars -> Python, NaN -> None): safe for torch.load(weights_only=True)."""
    return json.loads(json.dumps(obj, default=_jsonable))


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_jsonable, ensure_ascii=False), encoding="utf-8")


def read_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def environment() -> dict:
    import sklearn
    import torch
    import torchvision
    env = {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
           "torchvision": torchvision.__version__, "numpy": np.__version__, "scikit-learn": sklearn.__version__,
           "cuda": torch.version.cuda, "git_commit": git_commit()}
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
    return env


def resolve_device(name: str):
    import torch
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("train.device is 'cuda' but CUDA is not available")
    return torch.device(name)


def amp_enabled(setting, device) -> bool:
    if setting == "auto":
        return device.type == "cuda"
    return bool(setting) and device.type == "cuda"
