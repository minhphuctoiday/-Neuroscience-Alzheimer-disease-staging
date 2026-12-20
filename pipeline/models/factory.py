"""Build any model of the comparison from the configuration (model.name selects the architecture)."""
from __future__ import annotations

import os

import torch

from pipeline.config import Cfg
from pipeline.models.backbones import ResNetTrunk
from pipeline.models.heads import GapEncoder, MILModel, MultiScaleCBAMEncoder

# architecture registry: name -> (slice encoder, slice pooling); "xgb" is the frozen-feature + XGBoost model
MIL_ARCHS = {"mean_mil": ("gap", "mean"), "attn_mil": ("gap", "attention"), "attention_ms": ("ms_cbam", None)}
XGB_ARCH = "xgb"
# linear models on frozen measurements (pipeline/training/train_probe.py); value = feature variant of probes/features.py
FROZEN_VARIANTS = {"frozen_lr": "raw", "frozen_lr_dim": "dim"}
ATROPHY, FUSION = "atrophy", "fusion"
PROBE_ARCHS = tuple(FROZEN_VARIANTS) + (ATROPHY, FUSION)
ALL_ARCHS = (XGB_ARCH,) + tuple(MIL_ARCHS) + PROBE_ARCHS


def is_mil(name: str) -> bool:
    if name not in ALL_ARCHS:
        raise ValueError(f"model.name must be one of {ALL_ARCHS}, got {name!r}")
    return name in MIL_ARCHS


def _torch_home(cfg: Cfg) -> None:
    os.environ.setdefault("TORCH_HOME", str(cfg.path("cache_dir") / "torch"))


def build_trunk(cfg: Cfg, freeze=None, pretrained=None) -> ResNetTrunk:
    _torch_home(cfg)
    m = cfg.model
    return ResNetTrunk(m.backbone, m.pretrained if pretrained is None else pretrained, m.pretrained_weights,
                       m.pretrained_path, m.freeze if freeze is None else freeze, m.freeze_bn)


def build_mil_model(cfg: Cfg, n_classes: int, pretrained=None) -> MILModel:
    m = cfg.model
    if not is_mil(m.name):
        raise ValueError(f"{m.name!r} is not a MIL model")
    encoder_kind, pooling = MIL_ARCHS[m.name]
    trunk = build_trunk(cfg, pretrained=pretrained)
    if encoder_kind == "gap":
        encoder = GapEncoder(trunk, m.embed_dim, m.dropout)
    else:
        ms = m.ms
        encoder = MultiScaleCBAMEncoder(trunk, ms.stages, ms.proj_dim, ms.cbam_stage, ms.cbam_reduction,
                                        ms.cbam_kernel, m.dropout)
        pooling = ms.pooling
    return MILModel(encoder, pooling, n_classes, m.dropout, m.attention_dim, cfg.train.chunk_size,
                    cfg.train.grad_checkpoint, head=m.get("head", "softmax"))


def load_mil_checkpoint(path, cfg: Cfg, device) -> tuple:
    """(model, checkpoint dict) rebuilt from the configuration stored in the checkpoint (no ImageNet download)."""
    from pipeline.config import with_sections
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    run_cfg = with_sections(cfg, ckpt["config"])
    model = build_mil_model(run_cfg, len(run_cfg.data.classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt, run_cfg
