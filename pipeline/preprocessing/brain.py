"""Heuristic head / brain masks and atrophy measures on 2D slices that still contain the skull (section `brain`).

Used by two comparison models of version 4: frozen_lr_dim (slices dimmed outside the brain) and atrophy (measures per
slice level). Everything here is computed from ONE scan at a time and fits nothing on other people.

    white_matter_level(slices)      grey level of white matter of the scan; all other levels are relative to it
    head_mask(slice)                everything inside the skin
    brain_mask(slice, wm)           convex hull of the deep tissue components (the skull separates them from the scalp)
    measure_slice(slice, wm)        MEASURES: areas, tissue / fluid / ventricle shares, ...
    thumbnail(slice, wm)            small standardised image of the head, compared between people by probes/align.py
    dim_outside(slice, wm)          slice cropped to the head, brightness reduced outside the brain mask

The masks are good at the level of the ventricles and above, and rough at the skull base (eyes, sinuses): look at the
check picture written by the atrophy model (runs/<run>/alignment_check.png).
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from pipeline.config import Cfg

# per slice; areas in pixels, the rest relative to the brain area (head share: brain / head) or to the white matter
MEASURES = ("head_area", "brain_area", "bright", "tissue", "ventricles", "largest_ventricle", "other_fluid",
            "white", "gray", "tissue_sd", "head_share")


def _side(gray) -> int:
    return min(gray.shape)


def _px(share: float, gray) -> int:
    return max(1, int(round(share * _side(gray))))


def _disk(r: int):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _depth(mask) -> np.ndarray:
    """Distance (pixels) of every mask pixel to the outside; beyond the image counts as outside, because the head
    often touches the border."""
    m = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    return cv2.distanceTransform(m, cv2.DIST_L2, 5)[1:-1, 1:-1]


def _blur(gray, share: float):
    return cv2.GaussianBlur(gray, (0, 0), max(share * _side(gray), 0.5))


def head_mask(gray: np.ndarray, b: Cfg) -> np.ndarray:
    """Largest bright component of the slice, holes filled (bool)."""
    m = (_blur(gray, 0.008) > b.head_threshold).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    if n < 2:
        return np.zeros(gray.shape, bool)
    m = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(m, contours, -1, 1, thickness=cv2.FILLED)
    return m.astype(bool)


def white_matter_level(slices, b: Cfg) -> float:
    """Most frequent grey level among the deep pixels of the middle slices (white matter in a T1 image)."""
    w = b.white_matter
    n = len(slices)
    values = []
    for gray in slices[int(w["from"] * n): max(int(w["to"] * n), int(w["from"] * n) + 1)]:
        values.append(gray[_depth(head_mask(gray, b)) > _px(w.depth, gray)])
    v = np.concatenate(values) if values else np.zeros(0, np.uint8)
    hist = np.bincount(v, minlength=256).astype(float)
    hist[: int(w.min_level)] = 0
    if hist.sum() == 0:                                     # nothing deep and bright: no scale, keep grey levels
        return 255.0
    return float(np.argmax(ndi.gaussian_filter1d(hist, 3)[int(w.min_level):]) + int(w.min_level))


def brain_mask(gray: np.ndarray, wm: float, b: Cfg, head: np.ndarray = None) -> np.ndarray:
    head = head_mask(gray, b) if head is None else head
    empty = np.zeros(gray.shape, bool)
    if not head.any():
        return empty
    depth = _depth(head)
    g = _blur(gray, 0.004)
    below_skin = depth > b.skin * _side(gray)
    t = ((g > b.tissue[0] * wm) & (g < b.tissue[1] * wm) & below_skin).astype(np.uint8)
    t = cv2.morphologyEx(t, cv2.MORPH_OPEN, _disk(_px(b.open_radius, gray)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(t, connectivity=4)
    if n < 2:
        return empty
    ids = np.arange(1, n)
    reach = np.asarray(ndi.maximum(depth, lab, ids))
    keep = ids[(reach > b.core_depth * _side(gray)) & (stats[1:, cv2.CC_STAT_AREA] > b.min_component * _side(gray) ** 2)]
    if len(keep) == 0:
        return empty
    points = cv2.findNonZero(np.isin(lab, keep).astype(np.uint8))
    hull = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(points), 1)
    return (hull > 0) & below_skin


def measure_slice(gray: np.ndarray, wm: float, b: Cfg) -> np.ndarray:
    """MEASURES of one slice; NaN (except the two areas) where the brain mask is too small to be measured."""
    head = head_mask(gray, b)
    brain = brain_mask(gray, wm, b, head)
    area, head_area = int(brain.sum()), int(head.sum())
    out = np.full(len(MEASURES), np.nan)
    out[:2] = head_area, area
    if area < b.min_brain * _side(gray) ** 2:
        return out
    g = _blur(gray, 0.0032).astype(float) / wm
    depth = _depth(brain)
    inner, core = depth > _px(0.024, gray), depth > _px(b.ventricle_depth, gray)
    fluid = (g < b.csf_max) & brain
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    dark = cv2.morphologyEx((fluid & inner).astype(np.uint8), cv2.MORPH_OPEN, cross, iterations=2)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=4)
    deep_ids = np.setdiff1d(np.unique(lab[core]), [0])
    sizes = stats[deep_ids, cv2.CC_STAT_AREA].astype(float)
    sizes = sizes[sizes > b.min_ventricle * _side(gray) ** 2]
    ventricles = sizes.sum()
    tissue = brain & (g > b.csf_max) & (g < b.tissue_max)
    out[2:] = (((g > b.tissue_max) & inner).sum() / area,
               1 - fluid.sum() / area,
               ventricles / area,
               (sizes.max() if len(sizes) else 0.0) / area,
               (fluid.sum() - ventricles) / area,
               (tissue & (g >= b.gray_max)).sum() / area,
               (tissue & (g < b.gray_max)).sum() / area,
               g[tissue].std() if tissue.any() else 0.0,
               area / head_area)
    return out


def _head_box(head: np.ndarray):
    ys, xs = np.where(head)
    return (0, head.shape[0], 0, head.shape[1]) if len(ys) == 0 else (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)


def thumbnail(gray: np.ndarray, wm: float, b: Cfg, size) -> np.ndarray:
    """(w * h,) image of the head box, zero mean and unit variance (all zeros for a blank slice)."""
    y0, y1, x0, x1 = _head_box(head_mask(gray, b))
    t = np.minimum(gray[y0:y1, x0:x1] / wm, 2.0).astype(np.float32)
    t = cv2.GaussianBlur(cv2.resize(t, tuple(size), interpolation=cv2.INTER_AREA), (0, 0), 1)
    sd = float(t.std())
    return ((t - t.mean()) / sd if sd > 1e-6 else np.zeros_like(t)).ravel()


def dim_outside(gray: np.ndarray, wm: float, b: Cfg, dim: Cfg) -> np.ndarray:
    """uint8 slice with `dim.outside` of the brightness outside the brain (soft edge), cropped to the head."""
    head = head_mask(gray, b)
    weight = _blur(brain_mask(gray, wm, b, head).astype(np.float32), dim.blur) * (1 - dim.outside) + dim.outside
    out = np.clip(gray * weight, 0, 255).astype(np.uint8)
    if dim.crop_head:
        y0, y1, x0, x1 = _head_box(head)
        out = out[y0:y1, x0:x1]
    return np.ascontiguousarray(out)
