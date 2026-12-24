"""Read the members' saved logits; write and read the frozen rules."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from btgate.data.folds import Run
from btgate.train.members import run_dir

from .rules import log_softmax

MEMBERS = ("resnet101", "densenet169")


def used_lr(registry: pd.DataFrame, member: str, outer: int) -> float:
    lr = registry[registry.used.astype(bool) & (registry.member == member) & (registry.outer == outer)].backbone_lr.unique()
    assert len(lr) == 1, f"{member} round {outer}: expected one learning rate, found {lr}"
    return float(lr[0])


def out_of_fold(runs: Path, registry: pd.DataFrame, folds: pd.DataFrame, outer: int, classes: list[str], k_inner: int):
    """(rows, y, {member: log-probabilities}) of a round's development images. Test logits are not read."""
    dev = np.flatnonzero((folds.outer != outer) & (folds.outer >= 0))
    pos = np.full(len(folds), -1)
    pos[dev] = np.arange(len(dev))
    y = Run.load(folds, outer, 0, classes).labels[dev]
    logp = {}
    for m in MEMBERS:
        L = np.full((len(dev), len(classes)), np.nan)
        for i in range(k_inner):
            with np.load(run_dir(runs, m, outer, i, used_lr(registry, m, outer)) / "logits.npz") as z:
                rows, val = z["heldout_rows"], z["heldout_logits"]
            assert (rows == Run.load(folds, outer, i, classes).rows["heldout"]).all(), f"{m} round {outer} run {i}: rows differ"
            assert np.isnan(L[pos[rows]]).all()
            L[pos[rows]] = log_softmax(val)
        assert np.isfinite(L).all(), f"{m} round {outer}: missing predictions"
        logp[m] = L
    return dev, y, logp


def save_rules(path: Path, rules: dict[int, dict]) -> None:
    flat = {}
    for o, rs in rules.items():
        for name, r in rs.items():
            flat[f"{o}/{name}/T"] = np.array(r["T"])
            for k, v in r["params"].items():
                flat[f"{o}/{name}/p/{k}"] = np.array(v)
    np.savez(path, **flat)


def load_rules(path: Path) -> dict[int, dict]:
    out = {}
    with np.load(path) as z:
        for key in z.files:
            o, name, *rest = key.split("/")
            r = out.setdefault(int(o), {}).setdefault(name, {"params": {}})
            v = z[key][()] if z[key].ndim == 0 else z[key]
            if rest[0] == "T":
                r["T"] = float(v)
            else:
                r["params"][rest[1]] = str(v) if rest[1] == "member" else v
    return out


def read_json(p: Path) -> dict:
    return json.loads(Path(p).read_text())
