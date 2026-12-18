"""CLAHE applied to ONE slice at a time (a pure function of that image: no statistic shared between images, so it
cannot leak information across patients or splits, whatever the order of operations).

Why the background is restored: in a tile that is pure background (all 0), CLAHE clips the histogram and spreads the
excess over every grey level, so 0 is mapped to a value > 0 and the black background turns grey / noisy. Setting the
pixels outside the brain mask back to 0 removes that artefact; the mask comes from the ORIGINAL slice.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage


def brain_mask(gray: np.ndarray, threshold: float) -> np.ndarray:
    """bool (H, W): smoothed intensity > threshold, holes (ventricles, dark sulci) filled."""
    smooth = ndimage.gaussian_filter(gray.astype("float32"), 1)
    return ndimage.binary_fill_holes(smooth > threshold)


def apply_clahe(gray: np.ndarray, clip_limit: float, tile_grid_size, restore_background: bool = True,
                mask_threshold: float = 10) -> np.ndarray:
    if gray.dtype != np.uint8 or gray.ndim != 2:
        raise ValueError(f"CLAHE expects a 2-D uint8 slice, got {gray.dtype} {gray.shape}")
    out = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(int(t) for t in tile_grid_size)).apply(gray)
    if restore_background:
        out = np.where(brain_mask(gray, mask_threshold), out, 0).astype(np.uint8)
    return out
