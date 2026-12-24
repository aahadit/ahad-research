"""Paired comparison of two methods when images come in units (patients and their copies)."""
from __future__ import annotations

import numpy as np


def unit_sums(diff: np.ndarray, unit: np.ndarray) -> np.ndarray:
    _, code = np.unique(unit, return_inverse=True)
    return np.bincount(code, weights=diff)


def sign_flip_p(diff: np.ndarray, unit: np.ndarray, draws: int = 100_000, seed: int = 0) -> float:
    """Two-sided p for 'the two methods are exchangeable', swapping them for whole units.

    diff: per-image difference in loss (error or Brier), method A minus method B."""
    s = unit_sums(np.asarray(diff, float), unit)
    s = s[s != 0]
    if len(s) == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    obs, hits = abs(s.sum()), 0
    for start in range(0, draws, 5000):
        n = min(5000, draws - start)
        flips = rng.integers(0, 2, (n, len(s)), dtype=np.int8) * 2.0 - 1
        hits += int((np.abs(flips @ s) >= obs - 1e-9).sum())
    return (hits + 1) / (draws + 1)


def power_table(sizes: np.ndarray, discordant=(0.02, 0.04), gains=(0.0, 0.005, 0.01, 0.015, 0.02),
                icc: float = 0.3, alpha: float = 0.05, sims: int = 2000, seed: int = 0) -> list[dict]:
    """Power of the unit-level test for a true accuracy gain, by simulation on the real unit sizes.

    Units differ in how often the methods disagree (beta-binomial, intra-unit correlation `icc`), and
    in which method wins there. Normal approximation of the sign-flip test."""
    from scipy.stats import norm
    rng = np.random.default_rng(seed)
    crit, ab = norm.isf(alpha / 2), (1 - icc) / icc
    out = []
    for d in discordant:
        for g in gains:
            if g > d:
                continue
            q, win = np.clip(rng.beta(d * ab, (1 - d) * ab, (sims, len(sizes))), 0, 1), (d + g) / (2 * d)
            p = np.ones((sims, len(sizes))) if win >= 1 else rng.beta(win * ab, (1 - win) * ab, (sims, len(sizes)))
            m = rng.binomial(sizes, q)
            net = 2 * rng.binomial(m, p) - m
            z = net.sum(1) / np.sqrt(np.maximum((net.astype(float) ** 2).sum(1), 1e-9))
            out.append({"images_disagreeing": d, "true_gain": g, "power": round(float((np.abs(z) > crit).mean()), 3)})
    return out


def unit_bootstrap(diff: np.ndarray, unit: np.ndarray, draws: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of the mean per-image difference, resampling whole units."""
    _, code = np.unique(unit, return_inverse=True)
    s, n = np.bincount(code, weights=np.asarray(diff, float)), np.bincount(code)
    rng, means = np.random.default_rng(seed), []
    for start in range(0, draws, 1000):
        w = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), min(1000, draws - start))
        means.append((w @ s) / (w @ n))
    lo, hi = np.percentile(np.concatenate(means), [2.5, 97.5])
    return float(lo), float(hi)


def macro_f1_bootstrap(pred_a, pred_b, y, unit, classes: int, draws: int = 10_000, seed: int = 0):
    """Difference in macro-F1 (a minus b) with a 95% interval, resampling whole units."""
    from .metrics import macro_f1
    _, code = np.unique(unit, return_inverse=True)
    U, C = code.max() + 1, classes
    cms = [np.bincount(code * C * C + y * C + p, minlength=U * C * C).reshape(U, C * C) for p in (pred_a, pred_b)]
    f = lambda w: macro_f1((w @ cms[0]).reshape(-1, C, C)) - macro_f1((w @ cms[1]).reshape(-1, C, C))
    rng = np.random.default_rng(seed)
    d = np.concatenate([f(rng.multinomial(U, np.full(U, 1 / U), min(1000, draws - s))) for s in range(0, draws, 1000)])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(f(np.ones((1, U)))[0]), float(lo), float(hi)


def mcnemar_exact(err_a: np.ndarray, err_b: np.ndarray) -> tuple[int, int, float]:
    """(images only a gets wrong, only b gets wrong, two-sided exact p)."""
    from scipy.stats import binomtest
    a, b = int(((err_a == 1) & (err_b == 0)).sum()), int(((err_a == 0) & (err_b == 1)).sum())
    return a, b, float(binomtest(a, a + b, 0.5).pvalue) if a + b else 1.0


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    order, adj, top = np.argsort(p), np.empty(len(p)), 0.0
    for r, k in enumerate(order):
        top = max(top, min(1.0, (len(p) - r) * p[k]))
        adj[k] = top
    return adj
