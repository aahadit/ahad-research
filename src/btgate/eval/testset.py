"""Fused test predictions of the frozen rules, and the planned comparisons."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from btgate.data.folds import Run
from btgate.fusion import rules as F
from btgate.fusion.store import MEMBERS, used_lr
from btgate.train.members import run_dir

from . import metrics as M
from .paired import holm, macro_f1_bootstrap, mcnemar_exact, sign_flip_p, unit_bootstrap


def test_predictions(runs: Path, registry: pd.DataFrame, folds: pd.DataFrame, rules: dict, classes, k_outer, k_inner):
    """({rule: {'raw': P, 'scaled': P}}, gate weight of ResNet101 per image). No label is read here.

    Each rule fuses each of the round's five model pairs; its temperature, if used, is applied to each fused
    output; the five outputs are averaged."""
    n, C = len(folds), len(classes)
    out = {k: {v: np.zeros((n, C)) for v in ("raw", "scaled")} for k in F.NAMES}
    weight = np.zeros(n)
    seen = np.zeros(n, int)
    for o in range(k_outer):
        rows = Run.load(folds, o, 0, classes).rows["test"]
        seen[rows] += 1
        for i in range(k_inner):
            lp = []
            for m in MEMBERS:
                with np.load(run_dir(runs, m, o, i, used_lr(registry, m, o)) / "logits.npz") as z:
                    assert (z["test_rows"] == rows).all()
                    lp.append(F.log_softmax(z["test_logits"]))
            for k in F.NAMES:
                p = F.apply_rule(k, rules[o][k]["params"], *lp)
                out[k]["raw"][rows] += p / k_inner
                out[k]["scaled"][rows] += F.temper(p, rules[o][k]["T"]) / k_inner
            weight[rows] += F.gate_weights(rules[o]["gate"]["params"], np.hstack([np.exp(l) for l in lp])) / k_inner
    kept = folds.outer.to_numpy() >= 0
    assert (seen[kept] == 1).all() and (seen[~kept] == 0).all(), "every kept image must be tested exactly once"
    return out, weight


def loss(kind: str, P: dict, y: np.ndarray) -> np.ndarray:
    return {"error": lambda: M.errors(P["raw"], y), "error_scaled": lambda: M.errors(P["scaled"], y),
            "brier": lambda: M.brier(P["raw"], y), "brier_scaled": lambda: M.brier(P["scaled"], y)}[kind]()


def unit_means(x: np.ndarray, unit: np.ndarray) -> np.ndarray:
    code = np.unique(unit, return_inverse=True)[1]
    return np.bincount(code, x) / np.bincount(code)


def compare(P: dict, y, unit, kind: str, other: str, cfg: dict, method: str = "gate", units_equal: bool = False) -> dict:
    """`method` minus `other`; negative favours `method`. Errors are given in percentage points.

    units_equal: every unit counts once, whatever its number of images."""
    a, b = loss(kind, P[method], y), loss(kind, P[other], y)
    image_level = a, b
    if units_equal:
        a, b = unit_means(a, unit), unit_means(b, unit)
        unit = np.arange(len(a))
    d, scale = a - b, 100.0 if kind.startswith("error") else 1.0
    lo, hi = unit_bootstrap(d, unit, cfg["bootstrap_resamples"], cfg["seed"])
    r = {"score": kind, "against": other, method: a.mean() * scale, "other": b.mean() * scale, "difference": d.mean() * scale,
         "low": lo * scale, "high": hi * scale, "p": sign_flip_p(d, unit, cfg["sign_flip_draws"], cfg["seed"])}
    if kind.startswith("error"):
        r[f"only_{method}_wrong"], r["only_other_wrong"], r["mcnemar_p"] = mcnemar_exact(*image_level)
        r["no_relevant_difference"] = bool(max(abs(r["low"]), abs(r["high"])) <= cfg["margin_points"])
    return r


def planned_tests(P: dict, y, unit, cfg: dict, units_equal: bool = False) -> tuple[pd.DataFrame, dict]:
    """The six Holm-corrected comparisons and the decision for each hypothesis."""
    rows = [{"hypothesis": h, **compare(P, y, unit, kind, other, cfg, units_equal=units_equal)} for h, cs in cfg["hypotheses"].items() for kind, other in cs]
    t = pd.DataFrame(rows)
    assert len(t) == 6
    t["p_holm"] = holm(t.p)
    t["favours_gate"] = (t.difference < 0) & (t.p_holm < cfg["alpha"])
    t["favours_other"] = (t.difference > 0) & (t.p_holm < cfg["alpha"])
    return t, {h: bool(t[t.hypothesis == h].favours_gate.all()) for h in ("H1", "H2", "H3")}


def tumor_only(P: dict, y, keep: np.ndarray, tumor: list[int]) -> tuple[dict, np.ndarray]:
    """Restrict to `keep` images and the tumor classes, probabilities rescaled to sum to 1."""
    def cut(p):
        q = np.clip(p[np.ix_(keep, tumor)], 1e-12, None)
        return q / q.sum(1, keepdims=True)
    return {k: {v: cut(p) for v, p in d.items()} for k, d in P.items()}, np.searchsorted(tumor, y[keep])


def f1_difference(P: dict, y, unit, other: str, cfg: dict, method: str = "gate") -> dict:
    a, b = P[method]["raw"], P[other]["raw"]
    d, lo, hi = macro_f1_bootstrap(a.argmax(1), b.argmax(1), y, unit, a.shape[1], cfg["bootstrap_resamples"], cfg["seed"])
    return {"against": other, "macro_f1_difference": d, "low": lo, "high": hi}
