"""Shortcut probe: can the class be guessed without looking at the anatomy?

A small classifier sees only file properties (before preprocessing) or only global image
statistics (after). Chance is 0.25 balanced accuracy for four classes and 0.50 for tumor vs
no tumor. Folds keep units whole, so copies cannot inflate the score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .preprocess import head_mask


def file_features(m: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame({"width": m.width, "height": m.height, "aspect": m.width / m.height,
                      "log_bytes": np.log10(m.bytes), "is_png": (m.format == "PNG").astype(int)})
    for mode in ("L", "RGB", "RGBA", "P"):
        f[f"mode_{mode}"] = (m["mode"] == mode).astype(int)
    return f.reset_index(drop=True)


def image_features(X: np.ndarray, mask_fn=None) -> pd.DataFrame:
    mask_fn = mask_fn or (lambda a: head_mask(a, sigma=1.0))
    rows = []
    for a in X:
        m = mask_fn(a)
        ys, xs = np.nonzero(m)
        h = ys.max() - ys.min() + 1 if len(ys) else 1
        w = xs.max() - xs.min() + 1 if len(xs) else 1
        p5, p50, p95 = np.percentile(a, [5, 50, 95])
        rows.append({"mean": a.mean(), "std": a.std(), "dark_share": (a < 10).mean(), "p05": p5, "p50": p50,
                     "p95": p95, "head_share": m.mean(), "head_aspect": w / h})
    return pd.DataFrame(rows)


def run_probe(F: pd.DataFrame, label: np.ndarray, unit: np.ndarray, seed: int = 0, folds: int = 5) -> list[dict]:
    """Out-of-fold scores of two classifiers, for four classes and for tumor vs no tumor."""
    X, label = F.to_numpy(float), np.asarray(label)
    cv = list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(X, label, unit))
    models = {
        "logistic regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced")),
        "gradient boosting": lambda: HistGradientBoostingClassifier(random_state=seed, class_weight="balanced"),
    }
    out = []
    for task, y in (("4 classes", label), ("tumor vs no tumor", np.where(label == "notumor", "no", "tumor"))):
        for name, make in models.items():
            pred = np.empty(len(y), dtype=object)
            for tr, te in cv:
                pred[te] = make().fit(X[tr], y[tr]).predict(X[te])
            pred = pred.astype(str)
            out.append({"task": task, "classifier": name, "accuracy": round(float((pred == y).mean()), 3),
                        "balanced_accuracy": round(balanced_accuracy_score(y, pred), 3),
                        "macro_f1": round(f1_score(y, pred, average="macro"), 3),
                        "chance_balanced": 0.25 if task == "4 classes" else 0.5})
    return out
