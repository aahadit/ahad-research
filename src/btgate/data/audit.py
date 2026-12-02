"""Phase 1 audit: exact and near-duplicate images, Figshare patient IDs, and groups.

Every image is reduced to one grayscale thumbnail (default 128x128). From it come:
  * a pixel digest of the full-resolution grayscale image (exact duplicates),
  * eight 64-bit perceptual hashes, one per flip/90-degree rotation (candidates),
  * the thumbnail itself, for normalized cross-correlation (NCC) checks.

A pair is a verified near-duplicate only when its pHash distance is small AND the NCC of
the aligned thumbnails is high. Groups are connected components of the graph whose edges
are exact duplicates, verified near-duplicates and same-patient (Figshare) links.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

N_VARIANTS = 8  # 4 rotations x (no flip, horizontal flip)
FIGSHARE_LABELS = {1: "meningioma", 2: "glioma", 3: "pituitary"}


# --------------------------------------------------------------------------- images

def to_gray(img: Image.Image) -> np.ndarray:
    """Any PIL image (L, RGB, RGBA, P) -> 2-D uint8 grayscale."""
    if img.mode == "P":
        img = img.convert("RGBA")
    if img.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", img.size, (0, 0, 0))
        bg.paste(img.convert("RGBA"), mask=img.convert("RGBA").split()[-1])
        img = bg
    return np.asarray(img.convert("L"), dtype=np.uint8)


def scale_to_uint8(a: np.ndarray) -> np.ndarray:
    """Min-max scale any numeric 2-D array to uint8 (used for Figshare int16 slices)."""
    a = a.astype(np.float64)
    lo, hi = a.min(), a.max()
    if hi <= lo:
        return np.zeros(a.shape, dtype=np.uint8)
    return np.round((a - lo) / (hi - lo) * 255).astype(np.uint8)


def thumbnail(gray: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(Image.fromarray(gray).resize((size, size), Image.BOX), dtype=np.uint8)


def dihedral(a: np.ndarray, k: int) -> np.ndarray:
    """k = 0..7: rotate by 90*(k % 4) degrees, then mirror left-right if k >= 4."""
    out = np.rot90(a, k % 4)
    return np.fliplr(out) if k >= 4 else out


def pixel_digest(gray: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(gray.shape, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(gray).tobytes())
    return h.hexdigest()


def phash64(a: np.ndarray) -> np.uint64:
    """64-bit DCT perceptual hash (same method as imagehash.phash, hash_size 8)."""
    import imagehash

    bits = imagehash.phash(Image.fromarray(np.ascontiguousarray(a))).hash.flatten()
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


@dataclass
class Features:
    ids: list[str]                 # one id per image (relpath for Kaggle, file name for Figshare)
    digests: list[str]             # full-resolution grayscale pixel digest
    hashes: np.ndarray             # (N, 8) uint64, hashes[:, k] = pHash of dihedral(thumb, k)
    thumbs: np.ndarray             # (N, size, size) uint8

    def save(self, path: Path) -> None:
        np.savez_compressed(path, ids=np.array(self.ids), digests=np.array(self.digests),
                            hashes=self.hashes, thumbs=self.thumbs)

    @classmethod
    def load(cls, path: Path) -> "Features":
        z = np.load(path, allow_pickle=False)
        return cls(list(z["ids"]), list(z["digests"]), z["hashes"], z["thumbs"])


def features_from_arrays(ids: list[str], grays, size: int = 128, progress=None) -> Features:
    digests, hashes, thumbs = [], [], []
    it = zip(ids, grays)
    if progress:
        it = progress(it, total=len(ids))
    for _, g in it:
        digests.append(pixel_digest(g))
        t = thumbnail(g, size)
        thumbs.append(t)
        hashes.append([phash64(dihedral(t, k)) for k in range(N_VARIANTS)])
    return Features(list(ids), digests, np.array(hashes, dtype=np.uint64), np.stack(thumbs))


def kaggle_features(root: Path, relpaths: list[str], size: int = 128, progress=None) -> Features:
    root = Path(root)

    def grays():
        for rp in relpaths:
            with Image.open(root / rp) as im:
                yield to_gray(im)

    return features_from_arrays(relpaths, grays(), size, progress)


# --------------------------------------------------------------------------- Figshare

def read_figshare_mat(path: Path) -> dict:
    """Read one Cheng et al. .mat file (MATLAB v7.3 / HDF5)."""
    import h5py

    with h5py.File(path, "r") as f:
        cj = f["cjdata"]
        label = int(np.array(cj["label"]).squeeze())
        pid = "".join(chr(int(c)) for c in np.array(cj["PID"]).flatten() if int(c) > 0).strip()
        image = np.array(cj["image"]).T          # h5py returns MATLAB arrays transposed
        mask = np.array(cj["tumorMask"]).T.astype(bool)
    return {"label": FIGSHARE_LABELS.get(label, str(label)), "pid": pid, "image": image, "mask": mask}


def figshare_features(root: Path, relpaths: list[str], size: int = 128, progress=None):
    """Return (Features, index DataFrame with label and pid, packed masks dict)."""
    root = Path(root)
    rows, masks, grays = [], {}, []
    it = progress(relpaths) if progress else relpaths
    for rp in it:
        rec = read_figshare_mat(root / rp)
        name = Path(rp).name
        rows.append({"figshare_file": name, "figshare_label": rec["label"], "pid": rec["pid"],
                     "height": rec["image"].shape[0], "width": rec["image"].shape[1],
                     "mask_pixels": int(rec["mask"].sum())})
        masks[name] = np.packbits(rec["mask"], axis=None)
        grays.append(scale_to_uint8(rec["image"]))
    feats = features_from_arrays([r["figshare_file"] for r in rows], grays, size)
    return feats, pd.DataFrame(rows), masks


# --------------------------------------------------------------------------- pairs

def _popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).astype(np.int16)
    b = x.view(np.uint8).reshape(*x.shape, 8)
    return np.unpackbits(b, axis=-1).sum(-1).astype(np.int16)


def hash_candidates(query: np.ndarray, ref: np.ndarray, max_dist: int, same_set: bool,
                    chunk: int = 512, top_per_query: int | None = None) -> pd.DataFrame:
    """Pairs (i, j, k, dist): pHash of variant k of query i is within max_dist of the
    canonical pHash of ref j. With same_set, only i < j and the best k per pair is kept."""
    ref0 = ref[:, 0] if ref.ndim == 2 else ref
    out = []
    for s in range(0, len(query), chunk):
        q = query[s:s + chunk]                                  # (c, 8)
        d = _popcount(q[:, :, None] ^ ref0[None, None, :])      # (c, 8, M)
        best_k = d.argmin(1)                                    # (c, M)
        best = np.take_along_axis(d, best_k[:, None, :], 1)[:, 0, :]
        ii, jj = np.nonzero(best <= max_dist)
        if len(ii):
            out.append(pd.DataFrame({"i": ii + s, "j": jj, "k": best_k[ii, jj],
                                     "dist": best[ii, jj]}))
    df = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["i", "j", "k", "dist"])
    df = df.astype({"i": int, "j": int, "k": int, "dist": int})
    if same_set:
        df = df[df.i != df.j].copy()
        swap = df.i > df.j
        df.loc[swap, ["i", "j"]] = df.loc[swap, ["j", "i"]].to_numpy()
        df = df.sort_values("dist").drop_duplicates(["i", "j"]).sort_values(["i", "j"])
    if top_per_query:
        df = df.sort_values(["i", "dist"]).groupby("i").head(top_per_query).sort_values(["i", "j"])
    return df.reset_index(drop=True)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    a -= a.mean()
    b -= b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else (1.0 if np.array_equal(a, b) else 0.0)


def normalized(thumbs: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-norm float32 copies, so NCC is a plain dot product."""
    t = thumbs.reshape(len(thumbs), -1).astype(np.float32)
    t -= t.mean(1, keepdims=True)
    n = np.linalg.norm(t, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (t / n).reshape(thumbs.shape)


def add_ncc(pairs: pd.DataFrame, thumbs_q: np.ndarray, thumbs_r: np.ndarray,
            progress=None) -> pd.DataFrame:
    """NCC of every pair at the best of the 8 flip/rotation alignments of the query."""
    nq, nr = normalized(thumbs_q), normalized(thumbs_r)
    vals = np.empty(len(pairs), dtype=np.float32)
    it = enumerate(zip(pairs.i.to_numpy(), pairs.j.to_numpy()))
    if progress:
        it = progress(it, total=len(pairs))
    for n, (i, j) in it:
        r = nr[j].ravel()
        vals[n] = max(float(np.dot(np.ascontiguousarray(dihedral(nq[i], k)).ravel(), r))
                      for k in range(N_VARIANTS))
    pairs = pairs.copy()
    pairs["ncc"] = np.round(vals, 4)
    return pairs


# --------------------------------------------------------------------------- groups

class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def build_groups(ids: list[str], edges: list[tuple[str, str]]) -> pd.Series:
    """Group id (g00000, ...) for every image; groups ordered by their first image id."""
    uf = UnionFind(ids)
    for a, b in edges:
        uf.union(a, b)
    roots = pd.Series({x: uf.find(x) for x in ids})
    order = {r: f"g{n:05d}" for n, r in enumerate(sorted(roots.unique()))}
    return roots.map(order)


# --------------------------------------------------------------------------- pipeline steps

def exact_duplicate_sets(images: pd.DataFrame, feats: Features) -> pd.DataFrame:
    """One row per image that shares its full-resolution pixels with another image."""
    d = images.assign(digest=feats.digests)
    sets = d[d.duplicated("digest", keep=False)].copy()
    sets["exact_set"] = sets.groupby("digest").ngroup().map(lambda n: f"x{n:04d}")
    return sets.sort_values(["exact_set", "relpath"]).reset_index(drop=True)


def near_duplicate_pairs(images: pd.DataFrame, feats: Features, max_dist: int,
                         ncc_min: float, progress=None) -> pd.DataFrame:
    pairs = hash_candidates(feats.hashes, feats.hashes, max_dist, same_set=True)
    pairs = add_ncc(pairs, feats.thumbs, feats.thumbs, progress)
    a = images.iloc[pairs.i.to_numpy()].reset_index(drop=True)
    b = images.iloc[pairs.j.to_numpy()].reset_index(drop=True)
    out = pd.DataFrame({
        "relpath_a": a.relpath, "relpath_b": b.relpath,
        "split_a": a.split, "split_b": b.split, "label_a": a.label, "label_b": b.label,
        "phash_dist": pairs.dist.to_numpy(), "ncc": pairs.ncc.to_numpy(),
    })
    out["verified"] = out.ncc >= ncc_min
    out["cross_split"] = out.split_a != out.split_b
    out["label_conflict"] = out.label_a != out.label_b
    return out


def match_figshare(images: pd.DataFrame, kfeats: Features, ffeats: Features,
                   findex: pd.DataFrame, max_dist: int, ncc_min: float,
                   top_per_query: int = 20, progress=None) -> pd.DataFrame:
    """Best verified Figshare slice for each Kaggle tumor image (no-tumor images are skipped)."""
    tumor = np.flatnonzero(images.label.to_numpy() != "notumor")
    cand = hash_candidates(kfeats.hashes[tumor], ffeats.hashes, max_dist, same_set=False,
                           top_per_query=top_per_query)
    cand = add_ncc(cand, kfeats.thumbs[tumor], ffeats.thumbs, progress)
    cand["k_index"] = tumor[cand.i.to_numpy()]
    best = cand.sort_values("ncc", ascending=False).drop_duplicates("k_index")
    best = best[best.ncc >= ncc_min]
    m = images.iloc[best.k_index.to_numpy()][["relpath", "split", "label"]].reset_index(drop=True)
    f = findex.iloc[best.j.to_numpy()].reset_index(drop=True)
    out = pd.concat([m, f[["figshare_file", "figshare_label", "pid"]]], axis=1)
    out["match_ncc"] = best.ncc.to_numpy()
    out["label_agrees"] = out.label == out.figshare_label
    return out


def assemble_groups(images: pd.DataFrame, exact: pd.DataFrame, pairs: pd.DataFrame,
                    matches: pd.DataFrame) -> pd.DataFrame:
    """Every Kaggle image with its group, patient ID (if matched) and audit flags."""
    edges = []
    for _, s in exact.groupby("exact_set"):
        rp = s.relpath.tolist()
        edges += [(rp[0], x) for x in rp[1:]]
    v = pairs[pairs.verified]
    edges += list(zip(v.relpath_a, v.relpath_b))
    for _, s in matches.groupby("pid"):
        rp = s.relpath.tolist()
        edges += [(rp[0], x) for x in rp[1:]]

    g = images[["relpath", "split", "label"]].copy()
    g["group"] = build_groups(g.relpath.tolist(), edges).reindex(g.relpath).to_numpy()
    g = g.merge(matches[["relpath", "pid", "figshare_file", "match_ncc"]], on="relpath", how="left")
    g = g.merge(exact[["relpath", "exact_set"]], on="relpath", how="left")

    # Same image under two classes (exact or verified near-duplicate): every copy is flagged.
    conflict_pairs = pd.concat([
        v.loc[v.label_conflict, ["relpath_a", "relpath_b"]],
        exact.groupby("exact_set").filter(lambda s: s.label.nunique() > 1)
             .assign(relpath_b=lambda s: s.relpath).rename(columns={"relpath": "relpath_a"})
             [["relpath_a", "relpath_b"]],
    ])
    conflicted = set(conflict_pairs.relpath_a) | set(conflict_pairs.relpath_b)
    g["label_conflict"] = g.relpath.isin(conflicted)

    sizes = g.group.value_counts()
    g["group_size"] = g.group.map(sizes)
    splits = g.groupby("group").split.agg(lambda s: frozenset(s))
    g["group_in_train"] = g.group.map(splits).map(lambda s: "train" in s)
    g["group_in_test"] = g.group.map(splits).map(lambda s: "test" in s)
    # Official test image whose group also has a training image = leaked under Protocol A.
    g["official_test_leaked"] = (g.split == "test") & g.group_in_train
    return g


def audit_summary(g: pd.DataFrame, exact: pd.DataFrame, pairs: pd.DataFrame,
                  matches: pd.DataFrame) -> pd.DataFrame:
    test = g[g.split == "test"]
    rows = [
        ("Kaggle images (files)", len(g)),
        ("Images in exact-duplicate sets", len(exact)),
        ("Exact-duplicate sets", exact.exact_set.nunique() if len(exact) else 0),
        ("Distinct images (exact duplicates merged)", len(g) - len(exact) + (exact.exact_set.nunique() if len(exact) else 0)),
        ("Near-duplicate candidate pairs (pHash)", len(pairs)),
        ("Verified near-duplicate pairs (NCC)", int(pairs.verified.sum())),
        ("Verified pairs across official train/test", int((pairs.verified & pairs.cross_split).sum())),
        ("Images with a label conflict", int(g.label_conflict.sum())),
        ("Tumor images matched to Figshare", len(matches)),
        ("Figshare matches whose label disagrees", int((~matches.label_agrees).sum()) if len(matches) else 0),
        ("Patients among matched images", matches.pid.nunique() if len(matches) else 0),
        ("Groups (pseudo-patients)", g.group.nunique()),
        ("Largest group (images)", int(g.group_size.max())),
        ("Official test images", len(test)),
        ("Official test images leaked (group also in train)", int(test.official_test_leaked.sum())),
        ("Official test images clean", int((~test.official_test_leaked).sum())),
    ]
    return pd.DataFrame(rows, columns=["measure", "value"])
