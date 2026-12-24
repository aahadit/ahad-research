import numpy as np
import pytest

from btgate.fusion import rules as F
from btgate.fusion.store import load_rules, save_rules

CFG = {"cv_folds": 3, "fixed_weight_step": 0.05, "logistic_c": [0.1, 1.0],
       "network": {"learning_rate": 0.01, "weight_decay": [0.0, 0.01], "epochs": [100, 400], "restarts": 2}}


def _data(n=1500, seed=0, expert=False):
    """Two noisy predictors. With expert=True each is reliable for two classes only and is unsure otherwise,
    so weighting per image pays."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, n)
    z = [rng.normal(0, 1, (n, 4)) for _ in range(2)]
    for k in range(2):
        good = np.isin(y, (0, 1) if k == 0 else (2, 3)) if expert else np.ones(n, bool)
        z[k][np.arange(n), y] += np.where(good, 4.0, 0.0) if expert else 2.0
    return F.log_softmax(z[0]), F.log_softmax(z[1]), y, np.arange(n) // 3


@pytest.fixture(scope="module")
def fitted():
    lr, ld, y, u = _data(expert=True)
    return F.fit_rules(lr, ld, y, u, CFG, 0), (lr, ld, y)


def test_all_rules_give_probabilities_and_have_the_planned_size(fitted):
    r, (lr, ld, y) = fitted
    assert tuple(r) == F.NAMES
    for k, v in r.items():
        p = F.apply_rule(k, v["params"], lr, ld)
        assert p.shape == (len(y), 4) and np.allclose(p.sum(1), 1) and (p >= 0).all(), k
        assert 0.05 < v["T"] < 20
    size = {k: F.parameter_count(k, v["params"]) for k, v in r.items()}
    assert (size["fixed_weight"], size["logistic"], size["mlp"], size["gate"]) == (1, 36, 173, 178)


def test_numpy_and_torch_forward_agree(fitted):
    import torch
    r, (lr, ld, _) = fitted
    P = np.hstack([np.exp(lr), np.exp(ld)])
    for k in ("gate", "mlp"):
        W = {a: torch.as_tensor(b)[None] for a, b in r[k]["params"].items()}
        q = F._forward(k, W, torch.as_tensor(P, dtype=torch.float32))[0].numpy()
        assert np.abs(q - F.apply_rule(k, r[k]["params"], lr, ld)).max() < 1e-4


def test_gate_is_convex_and_beats_fixed_weights_when_it_should(fitted):
    r, _ = fitted
    lr, ld, y, _ = _data(seed=9, expert=True)
    pr, pd_ = np.exp(lr), np.exp(ld)
    p = F.apply_rule("gate", r["gate"]["params"], lr, ld)
    assert (p <= np.maximum(pr, pd_) + 1e-9).all() and (p >= np.minimum(pr, pd_) - 1e-9).all()
    assert F.nll(p, y) < F.nll(F.apply_rule("fixed_weight", r["fixed_weight"]["params"], lr, ld), y) - 0.02


def test_cross_validated_score_is_honest_and_twins_give_no_gain():
    lr, ld, y, u = _data(n=3000, seed=1)
    r = F.fit_rules(lr, ld, y, u, CFG, 0)
    a, b, t, _ = _data(n=6000, seed=2)
    for k in ("logistic", "mlp", "gate"):
        assert abs(F.nll(F.apply_rule(k, r[k]["params"], a, b), t) - r[k]["info"]["cv_nll"]) < 0.04, k
    # two identical networks: every convex rule must return exactly that network
    for k in ("gate", "fixed_weight", "confidence"):
        assert np.allclose(F.apply_rule(k, r[k]["params"], a, a), np.exp(a))


def test_temperature_recovers_a_known_value():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, (20000, 4))
    p = np.exp(F.log_softmax(z))
    y = (p.cumsum(1) > rng.random((len(p), 1))).argmax(1)
    assert abs(F.fit_temperature(np.exp(F.log_softmax(z * 2.5)), y) - 2.5) < 0.1


def test_hidden_labels_are_refused_and_rules_survive_saving(fitted, tmp_path):
    r, (lr, ld, y) = fitted
    with pytest.raises(AssertionError):
        F.fit_rules(lr, ld, np.where(np.arange(len(y)) == 0, -1, y), np.arange(len(y)), CFG, 0)
    save_rules(tmp_path / "r.npz", {3: r})
    back = load_rules(tmp_path / "r.npz")[3]
    for k in F.NAMES:
        assert np.allclose(F.apply_rule(k, back[k]["params"], lr, ld), F.apply_rule(k, r[k]["params"], lr, ld))
        assert back[k]["T"] == r[k]["T"]
