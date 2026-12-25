"""Follow-up analyses of docs/followup_plan.md (notebook 10). Exploratory; uses saved predictions only."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from btgate.eval import metrics as M
from btgate.eval.paired import unit_bootstrap
from btgate.fusion import rules as F
from btgate.fusion.store import MEMBERS, used_lr
from btgate.train.members import run_dir

R, D = 0, 1                                       # position of ResNet101 and DenseNet169 in the arrays below


def test_log_probabilities(runs: Path, registry: pd.DataFrame, n: int, k_outer: int, k_inner: int, classes: int = 4):
    """(2 networks, k_inner runs, n images, classes): what each trained network says about its round's test images."""
    L = np.full((2, k_inner, n, classes), np.nan)
    for a, m in enumerate(MEMBERS):
        for o in range(k_outer):
            for i in range(k_inner):
                with np.load(run_dir(runs, m, o, i, used_lr(registry, m, o)) / "logits.npz") as z:
                    assert np.isnan(L[a, i, z["test_rows"]]).all()
                    L[a, i, z["test_rows"]] = F.log_softmax(z["test_logits"])
    return L


def interval(x, unit, cfg) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    return (x.mean(), *unit_bootstrap(x, unit, cfg["bootstrap_resamples"], cfg["seed"]))


# ------------------------------------------------------------------ A: equal numbers of networks

def groups(k: int) -> dict:
    """{(kind, size): list of groups}; a group is a tuple of (network, inner fold), all folds different."""
    out = {}
    for n in range(1, k + 1):
        for name, a in (("ResNet101", R), ("DenseNet169", D)):
            out[(name, n)] = [tuple((a, i) for i in c) for c in combinations(range(k), n)]
        if n > 1:
            mixed = []
            for r in {n // 2, n - n // 2}:
                for c in combinations(range(k), n):
                    for q in combinations(c, r):
                        mixed.append(tuple((R if i in q else D, i) for i in c))
            out[("mixed", n)] = sorted(set(mixed))
    out[("mixed, as trained", 2)] = [((R, i), (D, i)) for i in range(k)]
    out[("all networks", 2 * k)] = [tuple((a, i) for a in (R, D) for i in range(k))]
    return out


def group_errors(P: np.ndarray, y: np.ndarray) -> dict:
    """{(kind, size): error of every image, mean over all groups}. P: probabilities (2, k, images, classes)."""
    out = {}
    for key, gs in groups(P.shape[1]).items():
        e = np.zeros(len(y))
        for g in gs:
            e += M.errors(np.mean([P[a, i] for a, i in g], axis=0), y)
        out[key] = e / len(gs)
    return out


# ------------------------------------------------------------------ B: wider tuning

def refit(lr: np.ndarray, ld: np.ndarray, y: np.ndarray, unit: np.ndarray, cfg: dict, cv_folds: int, seed: int) -> dict:
    """Gate and MLP on one round's out-of-fold predictions, with the wider grid of configs/followup.yaml.

    `seed` and `cv_folds` are those of notebook 06, so the cross-validation folds are the same."""
    from sklearn.model_selection import StratifiedGroupKFold
    folds = list(StratifiedGroupKFold(cv_folds, shuffle=True, random_state=seed).split(lr, y, unit))
    pr, pd_ = np.exp(lr), np.exp(ld)
    P, soft = np.hstack([pr, pd_]), round(F.nll((pr + pd_) / 2, y), 5)
    out = {}
    for k, kind in enumerate(("mlp", "gate")):
        params, _, info = F.fit_network(kind, P, y, folds, cfg["network"], seed + 1000 * (k + 1))
        out[kind] = {"params": params, **info, "soft_voting_nll": soft, "use_soft_voting": kind == "gate" and info["cv_nll"] >= soft}
    return out


def apply_refit(kind: str, r: dict, lr: np.ndarray, ld: np.ndarray) -> np.ndarray:
    return F.apply_rule("soft_voting", {}, lr, ld) if r["use_soft_voting"] else F.apply_rule(kind, r["params"], lr, ld)


# ------------------------------------------------------------------ C: which network is right?

def one_right(lr: np.ndarray, ld: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(images on which exactly one network is right, is it ResNet101?)."""
    a, b = lr.argmax(1) == y, ld.argmax(1) == y
    return a != b, a[a != b]


def fit_choosers(lr: np.ndarray, ld: np.ndarray, y: np.ndarray, unit: np.ndarray, cfg: dict, seed: int) -> dict:
    """Rules that say how likely it is that ResNet101 is the right one, fitted on out-of-fold cases."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    case, t = one_right(lr, ld, y)
    X, u = _inputs(lr[case], ld[case]), unit[case]
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, t, u))
    model = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    loss = {}
    for C in cfg["logistic_c"]:
        p = np.zeros(len(t))
        for tr, te in folds:
            p[te] = model(C).fit(X[tr], t[tr]).predict_proba(X[te])[:, 1]
        loss[C] = round(float(-np.log(np.clip(np.where(t, p, 1 - p), 1e-12, None)).mean()), 6)
    C = min(loss, key=lambda c: (loss[c], c))
    return {"cases": len(t), "resnet101_right": float(t.mean()), "C": C, "logistic": model(C).fit(X, t),
            "boosting": HistGradientBoostingClassifier(random_state=seed, **cfg["boosting"]).fit(X, t)}


def _inputs(lr, ld):
    return np.hstack([lr, ld]).clip(np.log(1e-12))


def choose(c: dict, lr: np.ndarray, ld: np.ndarray, gate: dict) -> dict:
    """{rule: score of ResNet101 per case}; above 0.5 the rule picks ResNet101."""
    X, a, b = _inputs(lr, ld), np.exp(lr).max(1), np.exp(ld).max(1)
    return {"logistic": c["logistic"].predict_proba(X)[:, 1], "boosting": c["boosting"].predict_proba(X)[:, 1],
            "more confident network": a / (a + b), "fixed preference": np.full(len(lr), c["resnet101_right"]),
            "planned gate": F.gate_weights(gate, np.hstack([np.exp(lr), np.exp(ld)]))}


def picked_right(score: np.ndarray, resnet_right: np.ndarray) -> np.ndarray:
    """1 if the rule picks the right network, 0 if the other, 0.5 for a tie."""
    return np.where(score == 0.5, 0.5, (score > 0.5) == resnet_right)
