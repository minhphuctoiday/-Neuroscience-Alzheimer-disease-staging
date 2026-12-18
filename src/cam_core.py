"""Grad-CAM / Grad-CAM++ maps from conv activations and their gradients. NumPy only: no deep-learning framework.

The maths was moved here VERBATIM from src/xai.compute_cams (2026-12-17) so that two callers share one
implementation:
- src/xai.compute_cams (TensorFlow models of the legacy pipeline), which gets (A, g) from a GradientTape;
- pipeline/explainability/gradcam_mil.py (PyTorch MIL models), which gets (A, g) from autograd.

Both pass activations A and gradients g = dS_c/dA of the class score S_c (pre-softmax logit) in NHWC layout.
Grad-CAM:   w_k = mean_ij dS/dA_ij^k
Grad-CAM++: w_k = sum_ij a_ij^k relu(dS/dA_ij^k),  a = g^2 / (2 g^2 + sum_ab A_ab^k g^3)
            (Chattopadhay et al., WACV 2018, exp(score) closed form). Only positive gradients matter, so a is set to
            0 elsewhere (that also avoids dividing by a zero / negative denominator). The closed form is exact when the
            score is piecewise linear in A (e.g. GAP + affine + ReLU after the conv layer); otherwise it is the usual
            approximation every Grad-CAM++ implementation makes.
"""
import numpy as np

METHODS = ("Grad-CAM", "Grad-CAM++")


def gradcam_maps(A, g) -> dict:
    """A, g: (N, h, w, K) float64 activations and dS/dA. Returns {method: (N, h, w)} ReLU-ed, NOT normalised."""
    out = {}
    w = g.mean(axis=(1, 2))
    out["Grad-CAM"] = np.maximum(np.einsum("nhwk,nk->nhw", A, w), 0)

    pos = g > 0
    g2 = g * g
    denom = 2 * g2 + A.sum(axis=(1, 2), keepdims=True) * g2 * g
    alpha = np.where(pos, g2 / np.where(pos, denom, 1.0), 0.0)
    w_pp = (alpha * np.where(pos, g, 0.0)).sum(axis=(1, 2))
    out["Grad-CAM++"] = np.maximum(np.einsum("nhwk,nk->nhw", A, w_pp), 0)
    return out
