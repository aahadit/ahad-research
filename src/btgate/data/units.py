"""Final units: sets of images that every split must keep on one side.

A unit joins every link found by either audit of Kaggle v1:
  * this repo's notebook 02 (exact copies, pHash + NCC near-duplicates, Figshare patient IDs);
  * aahadit/safura-research notebook 03c (head-crop rank correlation, SSCD copy detector,
    sibling Figshare IDs treated as one patient).
A missed link leaks an image into the test set; a false link only makes the split coarser,
so the union of the two is the cautious choice. If the union chains one class into an
oversized unit, the second audit's units are used alone (rule fixed before the result).
"""
from __future__ import annotations

import pandas as pd

from .audit import UnionFind


def first_audit_edges(exact: pd.DataFrame, pairs: pd.DataFrame, matches: pd.DataFrame) -> list[tuple[str, str]]:
    edges = []
    for df, key in ((exact, "exact_set"), (matches, "pid")):
        for _, s in df.groupby(key):
            r = s.relpath.tolist()
            edges += [(r[0], x) for x in r[1:]]
    v = pairs[pairs.verified.astype(bool)]
    return edges + list(zip(v.relpath_a, v.relpath_b))


def exclusions(groups: pd.DataFrame, matches: pd.DataFrame, shared: pd.DataFrame) -> pd.Series:
    """Reason per image ('' = keep). An image is dropped if either audit doubts its label."""
    disagree = set(matches.loc[~matches.label_agrees.astype(bool), "relpath"])
    conflict = set(groups.loc[groups.label_conflict.astype(bool), "relpath"])
    other = shared.set_index("relpath").excluded.fillna("").to_dict()

    def reason(r):
        if r in disagree:
            return "label_differs_from_figshare"
        if r in conflict:
            return "same_image_two_labels"
        return other.get(r, "")

    return groups.relpath.map(reason)


def _connect(images: pd.DataFrame, edges) -> pd.Series:
    uf = UnionFind(images.relpath.tolist())
    known = set(uf.parent)
    for a, b in edges:
        if a in known and b in known:
            uf.union(a, b)
    root = images.relpath.map(uf.find)
    order = {r: f"u{n:04d}" for n, r in enumerate(sorted(root.unique()))}
    return root.map(order)


def largest_share(images: pd.DataFrame, unit: pd.Series) -> pd.Series:
    """Per class: share of the class's images held by its largest unit."""
    d = pd.DataFrame({"label": images.label.to_numpy(), "unit": unit.to_numpy()})
    n = d.groupby(["label", "unit"]).size()
    return (n.groupby("label").max() / n.groupby("label").sum()).round(3)


def build_units(images: pd.DataFrame, edges: list, shared: pd.DataFrame, max_share: float = 0.15):
    """images: relpath, split, label, excluded. Returns (images with a unit column, info dict).

    Excluded images get unit ''. Any unit left with two labels is excluded as well."""
    keep = images[images.excluded == ""].copy()
    su = keep.relpath.map(shared.set_index("relpath").unit_id)
    if su.isna().any():
        raise ValueError(f"{int(su.isna().sum())} images are missing from the second audit's table")
    shared_edges = [(g.iloc[0], x) for _, g in keep.groupby(su.to_numpy()).relpath for x in g.iloc[1:]]

    options = {"both audits": _connect(keep, list(edges) + shared_edges),
               "second audit only": _connect(keep, shared_edges),
               "notebook 02 only": _connect(keep, edges)}
    shares = pd.DataFrame({k: largest_share(keep, u) for k, u in options.items()}).T
    shares.insert(0, "units", [u.nunique() for u in options.values()])
    used = "both audits" if shares.loc["both audits"].iloc[1:].max() <= max_share else "second audit only"

    keep["unit"] = options[used]
    mixed = keep.groupby("unit").label.nunique()
    mixed = set(mixed[mixed > 1].index)
    out = images.merge(keep[["relpath", "unit"]], on="relpath", how="left")
    two = out.unit.isin(mixed)
    out.loc[two, "excluded"] = "unit_with_two_labels"
    out["unit"] = out.unit.where(out.excluded == "", "").fillna("")
    return out, {"used": used, "options": shares, "units_with_two_labels": len(mixed)}
