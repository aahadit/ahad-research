"""The fusion rules of the analysis plan, fitted on out-of-fold predictions only.

Every rule maps the log-probabilities of ResNet101 and DenseNet169 (n x 4 each) to fused
probabilities (n x 4). Settings are chosen by cross-validation by unit, scored by NLL.

  resnet101, densenet169   one network alone
  best_single              the one with fewer out-of-fold errors (tie: lower NLL)
  soft_voting              equal weights
  fixed_weight             one weight for all images, grid search on NLL
  confidence               weight proportional to each network's highest probability
  logistic                 multinomial logistic regression on the 8 log-probabilities, 36 parameters
  mlp                      8 -> 13 -> 4 on the 8 probabilities, 173 parameters
  gate                     8 -> 16 -> 2 on the 8 probabilities, 178 parameters: per-image convex weights

Gate and MLP share input, optimiser, grids and restarts, so they differ only in what they may do.
"""
from __future__ import annotations

import warnings

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

NAMES = ("resnet101", "densenet169", "best_single", "soft_voting", "fixed_weight", "confidence",
         "logistic", "mlp", "gate")
EPS = 1e-12


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float64)
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def nll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(p[np.arange(len(y)), y], EPS, None)).mean())


def temper(p: np.ndarray, T: float) -> np.ndarray:
    return np.exp(log_softmax(np.log(np.clip(p, EPS, None)) / T))


def fit_temperature(p: np.ndarray, y: np.ndarray) -> float:
    r = minimize_scalar(lambda t: nll(temper(p, np.exp(t)), y), bounds=(np.log(0.05), np.log(20)), method="bounded")
    return float(np.exp(r.x))


# ------------------------------------------------------------------ small networks

SHAPES = {"gate": (16, 2), "mlp": (13, 4)}


def _forward(kind: str, W: dict, P: torch.Tensor) -> torch.Tensor:
    """P: (n, 8). Parameters have a leading axis m (many networks at once). Returns (m, n, 4)."""
    h = torch.relu(torch.einsum("nd,mdh->mnh", P, W["W1"]) + W["b1"][:, None])
    s = torch.softmax(torch.einsum("mnh,mho->mno", h, W["W2"]) + W["b2"][:, None], -1)
    if kind == "mlp":
        return s
    return s[..., :1] * P[None, :, :4] + s[..., 1:] * P[None, :, 4:]


def _train(kind: str, P: np.ndarray, y: np.ndarray, masks: np.ndarray, decay: np.ndarray, lr: float,
           marks: list[int], seed: int):
    """Train len(masks) networks side by side, each on the images its mask selects. Yields
    (epoch, parameters, outputs, training NLL) at every epoch in `marks`."""
    hid, out = SHAPES[kind]
    g = torch.Generator().manual_seed(seed)
    m = len(masks)
    X, t = torch.as_tensor(P, dtype=torch.float32), torch.as_tensor(y)
    M = torch.as_tensor(masks, dtype=torch.float32)
    M = M / M.sum(1, keepdim=True)
    bound = (6 / 8) ** 0.5                                   # He initialisation for 8 inputs
    W = {"W1": (torch.rand(m, 8, hid, generator=g) * 2 - 1) * bound, "b1": torch.zeros(m, hid),
         "W2": torch.randn(m, hid, out, generator=g) * (0.0 if kind == "gate" else hid ** -0.5),
         "b2": torch.zeros(m, out)}                          # the gate starts as soft voting
    W = {k: v.requires_grad_() for k, v in W.items()}
    opt = torch.optim.Adam(W.values(), lr=lr)
    dec = torch.as_tensor(decay, dtype=torch.float32)[:, None, None]
    idx = torch.arange(len(t))

    def losses():
        p = _forward(kind, W, X)
        return p, -(torch.log(p[:, idx, t].clamp_min(EPS)) * M).sum(1)

    for ep in range(1, max(marks) + 1):
        _, L = losses()
        opt.zero_grad(set_to_none=True)
        L.sum().backward()
        opt.step()
        with torch.no_grad():                                # decoupled decay of the weights, not the biases
            for k in ("W1", "W2"):
                W[k].mul_(1 - lr * dec)
        if ep in marks:
            with torch.no_grad():
                p, L = losses()
            yield ep, {k: v.detach().clone() for k, v in W.items()}, p.numpy().astype(np.float64), L.numpy()


def fit_network(kind: str, P: np.ndarray, y: np.ndarray, folds: list, cfg: dict, seed: int):
    """Choose weight decay and epochs by cross-validation, then refit on all images.

    In every fit the restart with the lowest training NLL is used."""
    R, marks, wds, n = cfg["restarts"], cfg["epochs"], cfg["weight_decay"], len(y)
    combos = [(f, w, r) for f in range(len(folds)) for w in range(len(wds)) for r in range(R)]
    masks = np.zeros((len(combos), n))
    for c, (f, _, _) in enumerate(combos):
        masks[c, folds[f][0]] = 1
    decay = np.array([wds[w] for _, w, _ in combos])
    table, cross = {}, {}
    for ep, _, p, L in _train(kind, P, y, masks, decay, cfg["learning_rate"], marks, seed):
        for w in range(len(wds)):
            out = np.zeros((n, 4))
            for f in range(len(folds)):
                c = min((c for c, (a, b, _) in enumerate(combos) if a == f and b == w), key=lambda c: L[c])
                out[folds[f][1]] = p[c][folds[f][1]]
            table[(w, ep)], cross[(w, ep)] = nll(out, y), out
    # ties: fewer epochs, then stronger decay
    w, ep = min(table, key=lambda k: (round(table[k], 6), k[1], -wds[k[0]]))
    for _, W, _, L in _train(kind, P, y, np.ones((R, n)), np.full(R, wds[w]), cfg["learning_rate"], [ep], seed + 1):
        b = int(np.argmin(L))
        params = {k: v[b].numpy() for k, v in W.items()}
    return params, cross[(w, ep)], {"weight_decay": wds[w], "epochs": ep, "cv_nll": round(table[(w, ep)], 5)}


def gate_weights(params: dict, P: np.ndarray) -> np.ndarray:
    """Weight of ResNet101 for every image."""
    h = np.maximum(P @ params["W1"].astype(np.float64) + params["b1"], 0)
    return np.exp(log_softmax(h @ params["W2"].astype(np.float64) + params["b2"]))[:, 0]


# ------------------------------------------------------------------ all rules

def _mix(pr, pd_, w):
    w = np.asarray(w)[..., None]
    return w * pr + (1 - w) * pd_


def apply_rule(name: str, par: dict, lr: np.ndarray, ld: np.ndarray) -> np.ndarray:
    """Fused probabilities, before temperature scaling, for the log-probabilities of one model pair."""
    pr, pd_ = np.exp(lr), np.exp(ld)
    if name == "best_single":
        name = par["member"]
    if name == "resnet101":
        return pr
    if name == "densenet169":
        return pd_
    if name == "soft_voting":
        return _mix(pr, pd_, np.full(len(pr), 0.5))
    if name == "fixed_weight":
        return _mix(pr, pd_, np.full(len(pr), par["w"]))
    if name == "confidence":
        a, b = pr.max(1), pd_.max(1)
        return _mix(pr, pd_, a / (a + b))
    if name == "logistic":
        X = (np.hstack([lr, ld]).clip(np.log(EPS)) - par["mean"]) / par["sd"]
        return np.exp(log_softmax(X @ par["coef"].T + par["intercept"]))
    P = np.hstack([pr, pd_])
    if name == "gate":
        return _mix(pr, pd_, gate_weights(par, P))
    h = np.maximum(P @ par["W1"].astype(np.float64) + par["b1"], 0)
    return np.exp(log_softmax(h @ par["W2"].astype(np.float64) + par["b2"]))


def _fit_logistic(X, y, C):
    mean, sd = X.mean(0), X.std(0) + 1e-9
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        m = LogisticRegression(C=C, max_iter=5000, tol=1e-6).fit((X - mean) / sd, y)
    return {"mean": mean, "sd": sd, "coef": m.coef_, "intercept": m.intercept_}


def fit_rules(lr: np.ndarray, ld: np.ndarray, y: np.ndarray, unit: np.ndarray, cfg: dict, seed: int) -> dict:
    """Fit every rule and its temperature. Returns {name: {params, T, info, oof}}; `oof` holds the
    cross-fitted (or, for rules without parameters, plain) out-of-fold outputs used for T."""
    assert y.min() >= 0 and set(np.unique(y)) == {0, 1, 2, 3}, "hidden test labels must never reach the rules"
    folds = list(StratifiedGroupKFold(cfg["cv_folds"], shuffle=True, random_state=seed).split(lr, y, unit))
    pr, pd_ = np.exp(lr), np.exp(ld)
    out = {}

    def add(name, params, oof=None, **info):
        oof = apply_rule(name, params, lr, ld) if oof is None else oof
        out[name] = {"params": params, "T": fit_temperature(oof, y), "info": info, "oof": oof}

    err = {m: (int((p.argmax(1) != y).sum()), nll(p, y)) for m, p in (("resnet101", pr), ("densenet169", pd_))}
    add("resnet101", {})
    add("densenet169", {})
    add("best_single", {"member": min(err, key=err.get)}, member=min(err, key=err.get))
    add("soft_voting", {})

    grid = np.round(np.arange(0, 1 + 1e-9, cfg["fixed_weight_step"]), 6)
    best_w = lambda idx: float(grid[np.argmin([nll(_mix(pr[idx], pd_[idx], np.full(len(idx), w)), y[idx]) for w in grid])])
    oof = np.zeros_like(pr)
    for tr, te in folds:
        oof[te] = _mix(pr[te], pd_[te], np.full(len(te), best_w(tr)))
    w = best_w(np.arange(len(y)))
    add("fixed_weight", {"w": w}, oof, weight_of_resnet101=w)
    add("confidence", {})

    X, scores, outs = np.hstack([lr, ld]).clip(np.log(EPS)), {}, {}
    for C in cfg["logistic_c"]:
        o = np.zeros_like(pr)
        for tr, te in folds:
            o[te] = apply_rule("logistic", _fit_logistic(X[tr], y[tr], C), lr[te], ld[te])
        scores[C], outs[C] = nll(o, y), o
    C = min(scores, key=lambda c: (round(scores[c], 6), c))
    add("logistic", _fit_logistic(X, y, C), outs[C], C=C, cv_nll=round(scores[C], 5))

    P = np.hstack([pr, pd_])
    for k, kind in enumerate(("mlp", "gate")):
        params, oof, info = fit_network(kind, P, y, folds, cfg["network"], seed + 1000 * (k + 1))
        add(kind, params, oof, **info)
    return out


def parameter_count(name: str, params: dict) -> int:
    if name == "fixed_weight":
        return 1
    if name == "logistic":
        return params["coef"].size + params["intercept"].size
    return sum(v.size for v in params.values()) if name in SHAPES else 0


def headroom(lr: np.ndarray, ld: np.ndarray, y: np.ndarray) -> dict:
    """How often the networks differ, and what an ideal chooser could reach."""
    a, b = lr.argmax(1) == y, ld.argmax(1) == y
    po, pe = (lr.argmax(1) == ld.argmax(1)).mean(), sum((lr.argmax(1) == c).mean() * (ld.argmax(1) == c).mean() for c in range(4))
    return {"images": len(y), "resnet101_accuracy": a.mean(), "densenet169_accuracy": b.mean(),
            "only_resnet101_right": int((a & ~b).sum()), "only_densenet169_right": int((~a & b).sum()),
            "both_wrong": int((~a & ~b).sum()), "ideal_chooser_accuracy": (a | b).mean(), "agreement_kappa": (po - pe) / (1 - pe)}
