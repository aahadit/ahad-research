"""Bring Figshare tumor masks into the 256 x 256 images the networks see."""
from __future__ import annotations

import numpy as np
from PIL import Image

from btgate.data.audit import N_VARIANTS, dihedral, ncc, thumbnail
from btgate.data.headcrop import MARGIN, head_mask
from btgate.data.preprocess import pad_square


def undo_dihedral(a: np.ndarray, k: int) -> np.ndarray:
    return np.rot90(np.fliplr(a) if k >= 4 else a, -(k % 4))


def best_variant(gray: np.ndarray, reference_thumb: np.ndarray) -> tuple[int, float]:
    """Flip / rotation k for which dihedral(gray, k) looks most like the Figshare slice, and that agreement."""
    t = thumbnail(gray, reference_thumb.shape[0])
    s = [ncc(dihedral(t, k), reference_thumb) for k in range(N_VARIANTS)]
    return int(np.argmax(s)), float(max(s))


def crop_like_image(gray: np.ndarray, *layers: np.ndarray) -> list[np.ndarray]:
    """Apply the head crop of `gray` (headcrop.crop_and_mask) to other layers of the same shape.
    Returns [gray, head mask, *layers], cropped and padded to a square."""
    m = head_mask(gray)
    if not m.any():
        m = np.ones(gray.shape, dtype=bool)
    ys, xs = np.nonzero(m)
    box = np.s_[ys.min():ys.max() + 1 + 2 * MARGIN, xs.min():xs.max() + 1 + 2 * MARGIN]
    return [pad_square(np.pad(a, MARGIN)[box]) for a in (gray, m.astype(np.uint8), *(l.astype(np.uint8) for l in layers))]


def fit_mask(m: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(Image.fromarray((m > 0).astype(np.uint8) * 255).resize((size, size), Image.BILINEAR)) > 127


def tumor_in_kaggle_frame(mask: np.ndarray, shape: tuple[int, int], k: int) -> np.ndarray:
    """Figshare mask -> orientation and pixel grid of the raw Kaggle image."""
    m = np.ascontiguousarray(undo_dihedral(mask, k)).astype(np.uint8) * 255
    return np.asarray(Image.fromarray(m).resize((shape[1], shape[0]), Image.BILINEAR)) > 127
