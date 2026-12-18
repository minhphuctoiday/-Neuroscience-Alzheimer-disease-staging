"""Per-slice preprocessing (deterministic, nothing fitted on data) and train-only bag augmentation.

    read grey uint8 -> [CLAHE, background restored] -> [ROI: drop black margins only] -> pad to a square with 0
    -> resize to image_size -> (train only) augmentation -> 3 channels -> ImageNet normalisation

- No anisotropic resize: the slice is padded to a square before resizing, so anatomy keeps its aspect ratio.
- ROI "foreground_bbox" keeps EVERY pixel above roi.threshold (plus a margin): it only removes black background, never
  tissue. ROI "none" (default) does not crop at all.
- Geometry records the crop / pad / resize so a heatmap computed on the model input can be mapped back onto the
  original slice (Geometry.to_original).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
import torch
from PIL import Image

from pipeline.config import Cfg
from pipeline.preprocessing.clahe import apply_clahe


@dataclass(frozen=True)
class Geometry:
    orig_h: int
    orig_w: int
    y0: int
    y1: int
    x0: int
    x1: int
    pad_top: int
    pad_left: int
    side: int
    size: int

    def to_original(self, m: np.ndarray) -> np.ndarray:
        """(size, size) map on the model input -> (orig_h, orig_w) map on the original slice (0 outside the crop)."""
        m = np.asarray(m, "float32")
        if m.shape != (self.size, self.size):
            m = cv2.resize(m, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        canvas = cv2.resize(m, (self.side, self.side), interpolation=cv2.INTER_LINEAR)
        h, w = self.y1 - self.y0, self.x1 - self.x0
        out = np.zeros((self.orig_h, self.orig_w), "float32")
        out[self.y0:self.y1, self.x0:self.x1] = canvas[self.pad_top:self.pad_top + h, self.pad_left:self.pad_left + w]
        return out

    def as_dict(self) -> dict:
        return asdict(self)


def read_gray(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8).copy()


def foreground_box(gray: np.ndarray, threshold: float, margin: float):
    """(y0, y1, x0, x1) holding every pixel > threshold, enlarged by `margin` x box side; full image if empty."""
    h, w = gray.shape
    ys, xs = np.where(gray > threshold)
    if len(ys) == 0:
        return 0, h, 0, w
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pad = int(np.ceil(margin * max(y1 - y0, x1 - x0)))
    return max(0, y0 - pad), min(h, y1 + pad), max(0, x0 - pad), min(w, x1 + pad)


class SlicePreprocessor:
    def __init__(self, pcfg: Cfg):
        self.size = int(pcfg.image_size)
        self.roi_mode = pcfg.roi.mode
        self.roi_threshold = float(pcfg.roi.threshold)
        self.roi_margin = float(pcfg.roi.margin)
        self.use_clahe = bool(pcfg.use_clahe)
        self.clahe = pcfg.clahe.to_dict()
        self.mask_threshold = float(pcfg.brain_mask_threshold)

    def __call__(self, gray: np.ndarray):
        """uint8 (H, W) slice -> (uint8 (size, size) model image, Geometry)."""
        if self.use_clahe:
            gray = apply_clahe(gray, self.clahe["clip_limit"], self.clahe["tile_grid_size"],
                               self.clahe["restore_background"], self.mask_threshold)
        h, w = gray.shape
        if self.roi_mode == "foreground_bbox":
            y0, y1, x0, x1 = foreground_box(gray, self.roi_threshold, self.roi_margin)
        else:
            y0, y1, x0, x1 = 0, h, 0, w
        crop = gray[y0:y1, x0:x1]
        ch, cw = crop.shape
        side = max(ch, cw)
        top, left = (side - ch) // 2, (side - cw) // 2
        canvas = np.zeros((side, side), np.uint8)
        canvas[top:top + ch, left:left + cw] = crop
        interp = cv2.INTER_AREA if side > self.size else cv2.INTER_LINEAR
        out = cv2.resize(canvas, (self.size, self.size), interpolation=interp)
        return out, Geometry(h, w, int(y0), int(y1), int(x0), int(x1), top, left, side, self.size)

    def load(self, path):
        return self(read_gray(path))


class BagAugmenter:
    """Random affine + intensity jitter, the SAME parameters for every slice of a bag (one head position per scan).
    Uses torch's RNG, which the DataLoader seeds per worker from the run seed."""

    def __init__(self, acfg: Cfg):
        self.rotate = float(acfg.rotate_deg)
        self.translate = float(acfg.translate)
        self.scale = tuple(float(s) for s in acfg.scale)
        self.hflip = float(acfg.hflip_prob)
        self.brightness = float(acfg.brightness)
        self.contrast = float(acfg.contrast)

    @staticmethod
    def _u(lo, hi):
        return float(lo + (hi - lo) * torch.rand(()).item())

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """x: uint8 (n, 1, S, S) -> uint8 (n, 1, S, S)."""
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms.v2 import functional as TF
        side = x.shape[-1]
        x = TF.affine(x, angle=self._u(-self.rotate, self.rotate),
                      translate=[self._u(-self.translate, self.translate) * side,
                                 self._u(-self.translate, self.translate) * side],
                      scale=self._u(*self.scale), shear=[0.0, 0.0], interpolation=InterpolationMode.BILINEAR, fill=0)
        if self.hflip > 0 and torch.rand(()).item() < self.hflip:
            x = TF.horizontal_flip(x)
        if self.brightness > 0:
            x = TF.adjust_brightness(x, self._u(1 - self.brightness, 1 + self.brightness))
        if self.contrast > 0:
            x = TF.adjust_contrast(x, self._u(1 - self.contrast, 1 + self.contrast))
        return x


def to_model_tensor(images_u8, mean, std) -> torch.Tensor:
    """uint8 (n, S, S) or (n, 1, S, S) -> float32 (n, 3, S, S), grey copied to 3 channels, ImageNet-normalised."""
    x = torch.as_tensor(np.asarray(images_u8) if not torch.is_tensor(images_u8) else images_u8)
    if x.ndim == 3:
        x = x.unsqueeze(1)
    x = x.float().div_(255.0).expand(-1, 3, -1, -1)
    m = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    s = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    return ((x - m) / s).contiguous()
