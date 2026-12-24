"""Scores for class probabilities p (n x C) and true classes y."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score


def errors(p, y):
    return (p.argmax(1) != y).astype(float)


def brier(p, y):
    """Multiclass Brier score per image: squared distance to the one-hot truth (0 to 2)."""
    return ((p - np.eye(p.shape[1])[y]) ** 2).sum(1)


def nll(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None))


def reliability(p, y, bins=15):
    """Per bin of the highest probability: images, mean confidence, accuracy (equal-width bins)."""
    conf, ok = p.max(1), p.argmax(1) == y
    b = np.minimum((conf * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins)
    with np.errstate(invalid="ignore"):
        return n, np.bincount(b, conf, bins) / n, np.bincount(b, ok, bins) / n


def ece(p, y, bins=15):
    n, c, a = reliability(p, y, bins)
    k = n > 0
    return float((n[k] / n.sum() * np.abs(c[k] - a[k])).sum())


def confusion(p, y):
    C = p.shape[1]
    return np.bincount(y * C + p.argmax(1), minlength=C * C).reshape(C, C)


def macro_f1(cm):
    """From confusion matrices (..., C, C), rows = truth."""
    cm = np.asarray(cm, float)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    den = cm.sum(-1) + cm.sum(-2)
    return np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0).mean(-1)


def summary(p, y, unit, bins=15) -> dict:
    C, cm, e = p.shape[1], confusion(p, y), errors(p, y)
    onehot = np.eye(C)[y]
    code = np.unique(unit, return_inverse=True)[1]
    return {"errors": int(e.sum()), "accuracy": 1 - e.mean(), "macro_f1": float(macro_f1(cm)),
            "mcc": matthews_corrcoef(y, p.argmax(1)), "balanced_accuracy": float((np.diag(cm) / cm.sum(1)).mean()),
            "accuracy_units_equal": float(1 - (np.bincount(code, e) / np.bincount(code)).mean()),
            "auroc": roc_auc_score(onehot, p, average="macro"), "auprc": average_precision_score(onehot, p, average="macro"),
            "nll": float(nll(p, y).mean()), "brier": float(brier(p, y).mean()), "ece": ece(p, y, bins)}


def per_class(p, y, classes) -> list[dict]:
    cm = confusion(p, y)
    n = cm.sum()
    out = []
    for c, name in enumerate(classes):
        tp, fn, fp = cm[c, c], cm[c].sum() - cm[c, c], cm[:, c].sum() - cm[c, c]
        out.append({"class": name, "images": int(cm[c].sum()), "recall": tp / (tp + fn), "precision": tp / max(tp + fp, 1),
                    "specificity": (n - tp - fn - fp) / (n - tp - fn), "f1": 2 * tp / max(2 * tp + fp + fn, 1)})
    return out
