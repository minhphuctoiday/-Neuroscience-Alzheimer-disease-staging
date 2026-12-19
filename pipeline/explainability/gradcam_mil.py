"""Grad-CAM / Grad-CAM++ for the MIL models, with the project's existing maths (src/cam_core.gradcam_maps, moved
verbatim out of src/xai.compute_cams): this module only supplies the pair (A, g) for one bag.

For a bag of n slices (n, 3, S, S), target stage T (default layer4, (n, C, S/32, S/32)) and class c:
  1. the trunk runs up to T WITHOUT gradients (chunked)              -> A (n, C, h, w); earlier taps (e.g. layer2 and
     layer3 of AttentionMS-Net) are kept as constants: they do not depend on A;
  2. A.requires_grad_(); the rest of the network runs WITH gradients: later stages (none for layer4), the slice head,
     the bag pooling and the classifier -> logits (1, K); S = logits[0, c] is the score of the WHOLE BAG (with the
     ordinal head the "logits" are log p, so S = log p_c);
  3. g = dS/dA by autograd (identical to the gradient of the full graph, see tests/pipeline_test.py);
  4. A, g -> NHWC float64 -> gradcam_maps -> one map per slice (n, h, w).
Because S is the bag score, g_i already contains how much slice i weighs in the bag decision (1/N for mean pooling,
the attention weight a_i plus the derivative through the attention branch for attention pooling), so maps can be
compared ACROSS the slices of one bag. Eval mode, fp32, no autocast (fp16 would underflow g^2 and g^3).
"""
from __future__ import annotations

import numpy as np
import torch

from src.cam_core import gradcam_maps


def bag_cams(model, images: torch.Tensor, target_class: int = None, target_layer: str = "layer4",
             chunk_size: int = None) -> dict:
    model.eval()
    device = next(model.parameters()).device
    enc, trunk = model.encoder, model.encoder.trunk
    t_idx = trunk.order.index(target_layer)
    before = tuple(t for t in enc.taps if trunk.order.index(t) < t_idx) + (target_layer,)
    after = tuple(t for t in enc.taps if trunk.order.index(t) > t_idx)
    chunk = chunk_size or model.chunk_size

    with torch.no_grad():
        parts = [trunk(images[i:i + chunk].to(device), taps=before) for i in range(0, images.shape[0], chunk)]
        feats = {k: torch.cat([p[k] for p in parts]) for k in before}
    A = feats[target_layer].detach().clone().requires_grad_(True)
    with torch.enable_grad():
        f = {k: v for k, v in feats.items() if k != target_layer}
        f.update(trunk.forward_from(target_layer, A, taps=after + (target_layer,)))
        emb = enc.embed(f)
        mask = torch.ones(1, emb.shape[0], dtype=torch.bool, device=device)
        out = model.pool_and_classify(emb, mask)
        logits = out["logits"][0]
        c = int(logits.argmax()) if target_class is None else int(target_class)
        (g,) = torch.autograd.grad(logits[c], A)
    A64 = A.detach().permute(0, 2, 3, 1).cpu().numpy().astype("float64")
    g64 = g.detach().permute(0, 2, 3, 1).cpu().numpy().astype("float64")
    maps = {m: v.astype("float32") for m, v in gradcam_maps(A64, g64).items()}
    att = out["attention"]
    return {"maps": maps, "class": c, "probs": torch.softmax(logits.detach().float(), 0).cpu().numpy(),
            "attention": None if att is None else att[0].detach().cpu().numpy(),
            "grad": g64, "activations": A64}


def cam_mass(maps: np.ndarray) -> np.ndarray:
    """Total (positive) map mass per slice: comparable across the slices of one bag (same score, same scale)."""
    return np.maximum(np.asarray(maps, "float64"), 0).sum(axis=(1, 2))


def upsample_to(cam: np.ndarray, size: int) -> np.ndarray:
    import cv2
    return cv2.resize(np.asarray(cam, "float32"), (size, size), interpolation=cv2.INTER_LINEAR)


def normalise(m: np.ndarray) -> np.ndarray:
    m = np.maximum(np.asarray(m, "float32"), 0)
    peak = m.max()
    return m / peak if peak > 0 else m


def overlay(gray: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """RGB float image in [0, 1]: the slice in grey with the map (scaled to [0, 1]) in 'jet' on top."""
    import matplotlib
    g = np.asarray(gray, "float32") / 255.0
    rgb = np.repeat(g[..., None], 3, -1)
    colour = matplotlib.colormaps["jet"](np.clip(heat, 0, 1))[..., :3]
    return np.clip((1 - alpha) * rgb + alpha * colour, 0, 1)
