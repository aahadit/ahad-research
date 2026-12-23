"""Nested cross-validation by unit.

Outer loop: K folds of whole units; each fold is the test set of one round.
Inner loop: inside a round's development part, K folds give out-of-fold predictions for fitting
the fusion rules. Each inner run stops early on its own validation units, taken from its training
part, so the inner held-out fold is only ever predicted.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ROLES = ("train", "val", "heldout", "test")


def assign_folds(units: pd.DataFrame, k: int, seed: int) -> pd.Series:
    """units: index = unit, columns label, source, n. Folds balanced in images, per class and source.

    Largest unit first, each to the fold with the fewest images of that class and source; ties go
    to the fold with fewest images of the class, then to a seeded random order."""
    rng = np.random.default_rng(seed)
    fold = {}
    for label, cls in units.groupby("label"):
        total = np.zeros(k)
        for _, part in cls.groupby("source"):
            load = np.zeros(k)
            part = part.iloc[rng.permutation(len(part))].sort_values("n", ascending=False, kind="stable")
            for unit, n in part.n.items():
                f = min(range(k), key=lambda j: (load[j], total[j], rng.random()))
                fold[unit] = f
                load[f] += n
                total[f] += n
    return pd.Series(fold).reindex(units.index)


def pick_validation(units: pd.DataFrame, share: float, seed: int, tries: int = 500) -> set:
    """Per class: random units whose image count is as close as possible to `share` of the class."""
    rng = np.random.default_rng(seed)
    chosen = set()
    for _, cls in units.groupby("label"):
        n = cls.n.to_numpy()
        best, err = None, np.inf
        for _ in range(tries):
            perm = rng.permutation(len(n))
            cs = np.cumsum(n[perm])
            j = int(np.argmin(np.abs(cs - share * n.sum())))
            j = min(j, len(n) - 2)                       # never take every unit of a class
            if abs(cs[j] - share * n.sum()) < err:
                best, err = perm[:j + 1], abs(cs[j] - share * n.sum())
        chosen |= set(cls.index[best])
    return chosen


def nested_folds(index: pd.DataFrame, k_outer: int, k_inner: int, val_share: float, seed: int) -> pd.DataFrame:
    """index: relpath, label, unit, source. Returns it with `outer` and one role column per run,
    r{outer}{inner}, holding train / val / heldout / test."""
    units = index.groupby("unit").agg(label=("label", "first"), source=("source", "max"), n=("unit", "size"))
    out = index[["relpath", "label", "unit", "source"]].copy()
    outer = assign_folds(units, k_outer, seed)
    out["outer"] = out.unit.map(outer).astype(int)
    for o in range(k_outer):
        dev = units[outer != o]
        inner = assign_folds(dev, k_inner, seed + 100 * (o + 1))
        for i in range(k_inner):
            fit = dev[inner != i]
            val = pick_validation(fit, val_share, seed + 100 * (o + 1) + i + 1)
            role = {u: "val" if u in val else "train" for u in fit.index}
            role.update({u: "heldout" for u in dev.index[inner == i]})
            out[f"r{o}{i}"] = out.unit.map(role).fillna("test")
    return out


def check(f: pd.DataFrame, k_outer: int, k_inner: int) -> None:
    """Raise if any image, copy or patient could leak between roles."""
    runs = [f"r{o}{i}" for o in range(k_outer) for i in range(k_inner)]
    for r in runs:
        assert (f.groupby("unit")[r].nunique() == 1).all(), f"{r}: a unit has two roles"
        assert set(f[r]) == set(ROLES), f"{r}: missing role"
        assert (f.groupby(r).label.nunique() == f.label.nunique()).all(), f"{r}: a role lacks a class"
        assert ((f[r] == "test") == (f.outer == int(r[1]))).all(), f"{r}: test is not the outer fold"
    for o in range(k_outer):
        held = sum((f[f"r{o}{i}"] == "heldout").astype(int) for i in range(k_inner))
        assert (held == (f.outer != o).astype(int)).all(), f"round {o}: not every development image held out once"


@dataclass
class Run:
    """What one training run may see. Labels of the round's test images are hidden (-1)."""
    outer: int
    inner: int
    rows: dict[str, np.ndarray]
    labels: np.ndarray

    @classmethod
    def load(cls, folds: pd.DataFrame, outer: int, inner: int, classes: list[str]) -> "Run":
        role = folds[f"r{outer}{inner}"].to_numpy()
        y = pd.Categorical(folds.label, categories=classes).codes.astype(np.int64)
        return cls(outer, inner, {r: np.flatnonzero(role == r) for r in ROLES}, np.where(role == "test", -1, y))
