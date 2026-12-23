"""Re-check for copies on the repaired head crops.

The second audit's crop-based detectors ran on the faulty crop (decisions log, 23 Dec 2026), so a
damaged image may not have been matched with its copies. Here every image is compared with every
other one, under the 8 flips and rotations, by two measures:
  sscd  cosine similarity of SSCD descriptors (Pizzi et al., CVPR 2022), a learned copy detector;
  rank  correlation of rank-transformed images, which ignores brightness and contrast.
Each image has two views: the repaired crop, and a tighter crop with frame lines, text and grey
borders removed, because those also hide copies.

Thresholds come from the data: images of different known patients cannot be copies, so the threshold
is the 99.9th percentile of the best match an image finds among other patients.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from scipy.stats import rankdata

from .audit import N_VARIANTS, UnionFind, dihedral
from .preprocess import pad_square

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def tight_view(a: np.ndarray, frac: float = 0.15) -> np.ndarray:
    """Crop again after removing thin lines, text and a uniform border; same size as the input."""
    n = a.shape[0]
    blur = ndimage.gaussian_filter(a.astype(np.float32), 1.0)
    ring = np.r_[blur[2:6].ravel(), blur[-6:-2].ravel(), blur[:, 2:6].ravel(), blur[:, -6:-2].ravel()]
    base = float(np.median(ring)) if np.subtract(*np.percentile(ring, [80, 20])) < 20 and np.median(ring) < 90 else 0.0
    mask = ndimage.binary_opening(blur > base + frac * (np.percentile(blur, 99) - base), iterations=max(2, n // 64))
    lab, k = ndimage.label(mask)
    if k == 0:
        return a
    big = ndimage.binary_fill_holes(lab == 1 + np.argmax(np.bincount(lab.ravel())[1:]))
    ys, xs = np.nonzero(big)
    if len(ys) < 0.05 * n * n:
        return a
    p = 2
    sq = pad_square(np.where(ndimage.binary_dilation(big, iterations=p), a, 0)[
        max(0, ys.min() - p):ys.max() + p + 1, max(0, xs.min() - p):xs.max() + p + 1])
    return np.asarray(Image.fromarray(sq).resize((n, n), Image.BILINEAR))


def rank_maps(X: np.ndarray, size: int = 64) -> np.ndarray:
    """Unit-norm rank images of the head's inside; the background contributes nothing."""
    out = np.zeros((len(X), size, size), np.float32)
    for k, a in enumerate(X):
        s = np.asarray(Image.fromarray(a).resize((size, size), Image.BOX))
        m = ndimage.binary_fill_holes(s > 12)
        if m.mean() < 0.05:
            m[:] = True
        v = rankdata(s[m]).astype(np.float32)
        v -= v.mean()
        out[k][m] = v / max(np.linalg.norm(v), 1e-6)
    return out


def flips(x: torch.Tensor, k: int) -> torch.Tensor:
    """Same 8 variants as audit.dihedral, for a batch (n, H, W)."""
    x = torch.rot90(x, k % 4, (1, 2))
    return x.flip(2) if k >= 4 else x


@torch.no_grad()
def sscd_descriptors(model, X: np.ndarray, device: str, size: int = 288, batch: int = 128) -> torch.Tensor:
    """(n, 8, D) half-precision, unit norm."""
    mean, std = (torch.tensor(v, device=device)[None, :, None, None] for v in (MEAN, STD))
    out = []
    for s in range(0, len(X), batch):
        x = torch.from_numpy(X[s:s + batch]).to(device).float() / 255
        row = []
        for k in range(N_VARIANTS):
            z = F.interpolate(flips(x, k)[:, None], (size, size), mode="bilinear", align_corners=False)
            with torch.autocast(torch.device(device).type, dtype=torch.float16, enabled=device == "cuda"):
                d = model((z.expand(-1, 3, -1, -1) - mean) / std)
            row.append(F.normalize(d.float(), dim=1))
        out.append(torch.stack(row, 1).half())
    return torch.cat(out)


def rank_descriptors(R: np.ndarray, device: str) -> torch.Tensor:
    x = torch.from_numpy(R).to(device)
    return torch.stack([flips(x, k).reshape(len(x), -1) for k in range(N_VARIANTS)], 1).half()


@torch.no_grad()
def best_similarity(views: list[torch.Tensor], block: int = 512) -> np.ndarray:
    """(n, n) best similarity over the views and the 8 variants; diagonal -1.

    views = [repaired crop, tight view]. Two untrimmed crops are never compared with each other:
    two different heads inside the same kind of frame would look alike."""
    n = len(views[0])
    dtype = torch.float16 if views[0].is_cuda else torch.float32
    out = np.full((n, n), -1.0, np.float32)
    for a, q in enumerate(views):
        for b, r in enumerate(views):
            if len(views) > 1 and a == b == 0:
                continue
            for k in range(N_VARIANTS):
                ref = r[:, k].to(dtype).T
                for s in range(0, n, block):
                    c = (q[s:s + block, 0].to(dtype) @ ref).float().cpu().numpy()
                    np.maximum(out[s:s + block], c, out=out[s:s + block])
    out = np.maximum(out, out.T)
    np.fill_diagonal(out, -1)
    return out


def patient_threshold(sim: np.ndarray, patient: np.ndarray, q: float = 0.999) -> tuple[float, np.ndarray]:
    """Threshold (rounded up to 0.01) and each known-patient image's best match among other patients."""
    known = np.flatnonzero(patient != "")
    s, p = sim[np.ix_(known, known)], np.unique(patient[known], return_inverse=True)[1]
    best = np.where(p[:, None] != p[None, :], s, -1).max(1)
    return float(np.ceil(np.quantile(best, q) * 100) / 100), best


def new_links(sims: dict[str, np.ndarray], thr: dict[str, float], unit: np.ndarray) -> pd.DataFrame:
    """Image pairs in different units that reach a threshold."""
    unit = np.unique(unit, return_inverse=True)[1]          # numbers compare faster than names
    hit = np.zeros_like(next(iter(sims.values())), dtype=bool)
    for k, s in sims.items():
        hit |= s >= thr[k]
    i, j = np.nonzero(np.triu(hit & (unit[:, None] != unit[None, :]), 1))
    return pd.DataFrame({"i": i, "j": j, **{k: s[i, j] for k, s in sims.items()}})


def resolve(links: pd.DataFrame, label: np.ndarray, patient: np.ndarray, unit: np.ndarray) -> tuple[np.ndarray, set]:
    """Join units along the links. Returns (new unit per image, images to exclude).

    A link between two classes means one label is wrong, unless both images belong to known patients
    (their labels are confirmed by Figshare, so the match is a false alarm and is ignored). Otherwise
    the image without a known patient is excluded."""
    drop, uf = set(), UnionFind(sorted(set(unit)))
    for i, j in zip(links.i, links.j):
        if label[i] == label[j]:
            uf.union(unit[i], unit[j])
        elif not (patient[i] and patient[j]):
            drop |= {k for k in (i, j) if not patient[k]}
    return np.array([uf.find(u) for u in unit]), drop


def rebuild_units(links: pd.DataFrame, thr: dict[str, float], label, patient, unit, max_share: float):
    """`resolve`, raising both thresholds in steps of 0.01 while one unit holds too much of a class."""
    thr = dict(thr)
    while True:
        use = links[np.logical_or.reduce([links[k] >= t for k, t in thr.items()])] if len(links) else links
        new, drop = resolve(use, label, patient, unit)
        ok = np.ones(len(label), bool)
        ok[list(drop)] = False
        n = pd.DataFrame({"label": label[ok], "unit": new[ok]}).groupby(["label", "unit"]).size()
        share = float((n.groupby("label").max() / n.groupby("label").sum()).max())
        if share <= max_share or min(thr.values()) >= 0.99:
            return new, drop, use, thr, share
        thr = {k: round(t + 0.01, 2) for k, t in thr.items()}


def folds_with_exclusions(index: pd.DataFrame, new_unit: np.ndarray, drop: set, make) -> pd.DataFrame:
    """Nested folds for the kept images, in the original row order. Excluded rows stay in the table
    (so rows still match the image file) with outer = -1 and the role 'excluded' everywhere."""
    d = index.assign(unit=new_unit)
    keep = np.ones(len(d), bool)
    keep[list(drop)] = False
    f = make(d[keep].reset_index(drop=True)).set_index(d.index[keep]).reindex(d.index)
    f[["relpath", "label", "source"]] = d[["relpath", "label", "source"]]
    f["unit"], f["outer"] = f.unit.fillna(""), f.outer.fillna(-1).astype(int)
    roles = [c for c in f.columns if c.startswith("r") and c[1:].isdigit()]
    f[roles] = f[roles].fillna("excluded")
    return f


def load_torchscript(path, device: str):
    """torch.jit.load, which PyTorch 2.16 moved out of the public namespace."""
    load = getattr(torch.jit, "load", None)
    if load is None:
        from torch.jit._serialization import load
    return load(str(path), map_location=device).eval()
