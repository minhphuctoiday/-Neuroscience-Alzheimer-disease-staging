"""Reproducibility: one seed for Python, NumPy, PyTorch (CPU + CUDA) and the DataLoader workers."""
from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS (must precede CUDA init)
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def worker_init_fn(worker_id: int) -> None:
    """DataLoader workers: torch already gives each worker base_seed + id; derive NumPy / random from it."""
    import torch
    s = torch.initial_seed() % (2 ** 32)
    random.seed(s)
    np.random.seed(s)


def make_generator(seed: int):
    import torch
    g = torch.Generator()
    g.manual_seed(seed)
    return g
