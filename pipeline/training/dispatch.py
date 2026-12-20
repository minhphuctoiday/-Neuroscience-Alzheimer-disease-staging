"""One entry point to train any model by name (used by the CLI and by the k-fold driver)."""
from __future__ import annotations

from pipeline.config import load_config


def train_named(files, overrides, model_name, log=print):
    """Train `model_name` (mean_mil | attn_mil | attention_ms | xgb | frozen_lr | frozen_lr_dim | atrophy | fusion;
    None = model.name of the config)."""
    from pipeline.models.factory import PROBE_ARCHS, is_mil
    sets = list(overrides) + ([f"model.name={model_name}"] if model_name else [])
    cfg = load_config(files, sets)
    if is_mil(cfg.model.name):  # raises on an unknown name
        from pipeline.training.train_mil import train_mil
        return train_mil(cfg, log)
    if cfg.model.name in PROBE_ARCHS:
        from pipeline.training.train_probe import train_probe
        return train_probe(cfg, log)
    from pipeline.training.train_xgb import train_xgb
    return train_xgb(cfg, log)
