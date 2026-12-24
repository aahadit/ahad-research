"""How much of a Grad-CAM map lies on the tumor, and how alike two maps are."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.stats import rankdata

import torch
import torch.nn.functional as F


def upsample(cam: np.ndarray, size: int) -> np.ndarray:
    return F.interpolate(torch.as_tensor(cam, dtype=torch.float32)[None, None], (size, size), mode="bilinear", align_corners=False)[0, 0].numpy()


def centre_map(head: np.ndarray, sigma: float) -> np.ndarray:
    """Baseline that ignores the image content: a Gaussian at the middle of the head."""
    n = head.shape[0]
    ys, xs = np.nonzero(head) if head.any() else (np.array([n / 2]), np.array([n / 2]))
    g = np.arange(n)
    return np.exp(-((g[:, None] - ys.mean()) ** 2 + (g[None] - xs.mean()) ** 2) / (2 * (sigma * n) ** 2))


def near(tumor: np.ndarray, tolerance: float) -> np.ndarray:
    return distance_transform_edt(~tumor) <= tolerance


def tumor_scores(heat: np.ndarray, tumor: np.ndarray, head: np.ndarray, around: np.ndarray) -> dict:
    """heat: map at image size. `hit`: its peak lies in `around` (the tumor plus a tolerance).
    `energy`: share of the map on the tumor; `area`: the same for a map spread evenly over the head."""
    area, near_area = (tumor & head).sum() / head.sum(), (around & head).sum() / head.sum()
    total = heat.sum()
    if total <= 0:                                   # empty map: as good as an even map
        return {"hit": near_area, "energy": area, "area": area, "hit_chance": near_area, "empty": 1.0}
    y, x = np.unravel_index(heat.argmax(), heat.shape)
    return {"hit": float(around[y, x]), "energy": heat[tumor].sum() / total, "area": area, "hit_chance": near_area, "empty": 0.0}


def outside_share(heat: np.ndarray, head: np.ndarray) -> tuple[float, float]:
    """(share of the map outside the head, share of the image outside the head)."""
    a = 1 - head.mean()
    return (float(heat[~head].sum() / heat.sum()) if heat.sum() > 0 else float(a)), float(a)


def map_correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spearman correlation of each pair of maps (n, 7, 7); 0 when a map is constant."""
    out = np.zeros(len(a))
    for i, (p, q) in enumerate(zip(a.reshape(len(a), -1), b.reshape(len(b), -1))):
        p, q = rankdata(p), rankdata(q)
        p, q = p - p.mean(), q - q.mean()
        d = np.sqrt((p @ p) * (q @ q))
        out[i] = p @ q / d if d > 0 else 0.0
    return out
