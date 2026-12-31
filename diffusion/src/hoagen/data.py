"""Loading and preparing crops, the test-set lock, the joint band, and conventional augmentation.

Geometry rule: a crop is only ever resized by the same factor on both axes
(after symmetric padding if it is not square). Nothing here stretches, shears
or locally warps an image, because joint-space width and bone contour are the
disease signal. Intensity is mapped by one straight line per crop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from .config import Cfg


class TestLockedError(RuntimeError):
    """Raised when code asks for test rows without the explicit unlock."""

    __test__ = False  # not a pytest test class, despite the name


# --------------------------------------------------------------------------- preprocessing


def intensity_window(pixels: np.ndarray, cfg: Cfg) -> tuple[float, float]:
    """The two grey levels mapped to -1 and +1 for this crop."""
    if cfg.data.intensity == "none":
        return 0.0, 255.0
    foreground = pixels[pixels > cfg.data.background_max]
    if foreground.size < 50:
        return 0.0, 255.0
    lo, hi = np.percentile(foreground, list(cfg.data.intensity_percentiles))
    if hi - lo < 1.0:
        return 0.0, 255.0
    return float(lo), float(hi)


def preprocess(pixels: np.ndarray, cfg: Cfg) -> tuple[np.ndarray, float, float]:
    """8-bit grayscale crop -> ``image_size`` square float image in [-1, 1].

    Returns the image and the intensity window ``(lo, hi)`` that was used, so
    the mapping can be undone with :func:`to_uint8`.
    """
    if pixels.ndim != 2:
        raise ValueError("expected a single-channel image")
    lo, hi = intensity_window(pixels, cfg)
    h, w = pixels.shape
    if h != w:
        # Pad the short side with background on both ends: square without stretching.
        side = max(h, w)
        top, left = (side - h) // 2, (side - w) // 2
        padded = np.zeros((side, side), pixels.dtype)
        padded[top:top + h, left:left + w] = pixels
        pixels = padded
    size = int(cfg.data.image_size)
    image = Image.fromarray(pixels.astype(np.float32), mode="F")
    if image.size != (size, size):
        # Pillow widens the filter when shrinking, so this is an anti-aliased resize.
        image = image.resize((size, size), Image.Resampling.BILINEAR)
    values = np.asarray(image, np.float32)
    scaled = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
    return (scaled * 2.0 - 1.0).astype(np.float32), lo, hi


def to_uint8(image: np.ndarray | torch.Tensor, lo: float = 0.0, hi: float = 255.0) -> np.ndarray:
    """Undo the intensity map of :func:`preprocess` (default: plain [-1, 1] -> [0, 255])."""
    if isinstance(image, torch.Tensor):
        image = image.detach().float().cpu().numpy()
    values = (np.clip(image, -1.0, 1.0) + 1.0) / 2.0 * (hi - lo) + lo
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def read_crop(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"))


# --------------------------------------------------------------------------- split loading


@dataclass
class SplitData:
    """Crops of one split, ready for a model."""

    x: torch.Tensor          # (N, 1, S, S) float32 in [-1, 1]
    y: torch.Tensor          # (N,) int64 baseline KL grade
    rows: pd.DataFrame       # the manifest rows, same order as x and y

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def to(self, device: torch.device) -> "SplitData":
        return SplitData(self.x.to(device), self.y.to(device), self.rows)

    def subset(self, mask: np.ndarray) -> "SplitData":
        index = torch.from_numpy(np.flatnonzero(mask))
        return SplitData(self.x[index], self.y[index], self.rows.iloc[index.numpy()].reset_index(drop=True))


def load_rows(cfg: Cfg, rows: pd.DataFrame, *, unlock_test: bool = False) -> SplitData:
    """Decode and prepare the given manifest rows.

    This is the only place that turns manifest rows into pixels, and it refuses
    test rows unless ``unlock_test`` is passed. Only the final test command does that.
    """
    if (rows["split"] == "test").any() and not unlock_test:
        raise TestLockedError("test crops are locked; only `evaluate-test --unlock-test` may load them")
    if not rows["usable"].all():
        raise ValueError("refusing to load crops the audit marked as not usable")
    rows = rows.reset_index(drop=True)
    size = int(cfg.data.image_size)
    x = np.zeros((len(rows), 1, size, size), np.float32)
    root = Path(cfg.data.image_dir)
    for i, name in enumerate(rows["file"]):
        x[i, 0], _, _ = preprocess(read_crop(root / name), cfg)
    y = torch.tensor(rows["kl_v00"].astype(int).to_numpy(), dtype=torch.long)
    return SplitData(torch.from_numpy(x), y, rows)


def select_rows(cfg: Cfg, manifest: pd.DataFrame, split: str, role: str | None = None) -> pd.DataFrame:
    """Usable rows of the experiment joints in one split (optionally one bilevel role)."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"unknown split: {split}")
    keep = (manifest["split"] == split) & manifest["usable"] & manifest["joint"].isin(list(cfg.data.joints))
    if role is not None:
        if split != "train":
            raise ValueError("bilevel roles exist only inside the train split")
        keep &= manifest["bilevel_role"] == role
    return manifest[keep].reset_index(drop=True)


def load_split(cfg: Cfg, manifest: pd.DataFrame, split: str, *, unlock_test: bool = False,
               role: str | None = None) -> SplitData:
    return load_rows(cfg, select_rows(cfg, manifest, split, role), unlock_test=unlock_test)


# --------------------------------------------------------------------------- joint band


def band_mask(size: int, edit_cfg: Cfg) -> torch.Tensor:
    """(1, 1, S, S) mask: 1 inside the horizontal band around the joint, 0 outside.

    The lab's crops are cut with the joint in the middle and the finger upright,
    so a band across the full width covers the joint space and both bone ends.
    The edge is a linear ramp of width ``band_feather`` to avoid a visible seam.
    """
    rows = (torch.arange(size, dtype=torch.float32) + 0.5) / size
    distance = (rows - float(edit_cfg.band_center)).abs()
    half, feather = float(edit_cfg.band_half_height), float(edit_cfg.band_feather)
    if feather > 0:
        profile = ((half + feather - distance) / feather).clamp(0.0, 1.0)
    else:
        profile = (distance <= half).float()
    return profile.view(1, 1, size, 1).expand(1, 1, size, size).clone()


# --------------------------------------------------------------------------- conventional augmentation


def similarity_matrices(n: int, cls_cfg: Cfg, size: int, generator: torch.Generator) -> torch.Tensor:
    """(n, 2, 3) affine matrices that only rotate, scale both axes equally, and shift.

    The 2x2 part is ``k * R(theta)``: a rotation times one scalar. There is no
    shear and no separate x/y scale, so shapes and relative spacings survive.
    """
    def uniform(limit: float) -> torch.Tensor:
        return (torch.rand(n, generator=generator) * 2.0 - 1.0) * float(limit)

    theta = uniform(cls_cfg.aug_rotate_deg) * math.pi / 180.0
    k = 1.0 / (1.0 + uniform(cls_cfg.aug_scale))
    shift = float(cls_cfg.aug_translate_px) * 2.0 / size      # pixels -> normalised [-1, 1] units
    tx, ty = uniform(shift), uniform(shift)
    cos, sin = torch.cos(theta) * k, torch.sin(theta) * k
    return torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)


def conventional_augment(x: torch.Tensor, cls_cfg: Cfg, generator: torch.Generator) -> torch.Tensor:
    """Label-preserving augmentation for the classifier: flip, small similarity transform, brightness/contrast."""
    n, _, size, _ = x.shape
    matrices = similarity_matrices(n, cls_cfg, size, generator).to(x.device, x.dtype)
    grid = F.affine_grid(matrices, list(x.shape), align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    if cls_cfg.aug_hflip:
        flip = (torch.rand(n, generator=generator) < 0.5).to(x.device)
        out = torch.where(flip[:, None, None, None], out.flip(-1), out)
    contrast = 1.0 + (torch.rand(n, generator=generator) * 2 - 1) * float(cls_cfg.aug_contrast)
    brightness = (torch.rand(n, generator=generator) * 2 - 1) * float(cls_cfg.aug_brightness)
    out = out * contrast.to(x.device, x.dtype)[:, None, None, None] + brightness.to(x.device, x.dtype)[:, None, None, None]
    return out.clamp(-1.0, 1.0)
