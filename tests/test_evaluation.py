import numpy as np
import yaml
from pathlib import Path
from sklearn.metrics import f1_score

from btgate.eval import metrics as M
from btgate.eval import testset as T
from btgate.eval.paired import holm, macro_f1_bootstrap, mcnemar_exact, sign_flip_p, unit_bootstrap
from btgate.fusion.rules import NAMES

CFG = {**yaml.safe_load((Path(__file__).parents[1] / "configs" / "evaluation.yaml").read_text()),
       "sign_flip_draws": 4000, "bootstrap_resamples": 1000}


def _p(rng, y, acc, sharp=0.9):
    """Probabilities whose top class is right with chance `acc`."""
    top = np.where(rng.random(len(y)) < acc, y, (y + rng.integers(1, 4, len(y))) % 4)
    p = np.full((len(y), 4), (1 - sharp) / 3)
    p[np.arange(len(y)), top] = sharp
    return p


def test_scores_on_hand_made_cases():
    y = np.array([0, 1, 2, 3])
    perfect, flat = np.eye(4), np.full((4, 4), 0.25)
    assert M.brier(perfect, y).sum() == 0 and np.allclose(M.brier(flat, y), 0.75)
    assert np.allclose(M.nll(flat, y), np.log(4)) and M.errors(perfect, y).sum() == 0
    p = np.tile([0.8, 0.1, 0.06, 0.04], (10, 1))
    t = np.array([0] * 6 + [1] * 4)
    assert abs(M.ece(p, t) - 0.2) < 1e-12                       # says 80%, is right 60% of the time
    rng = np.random.default_rng(0)
    t = rng.integers(0, 4, 500)
    q = _p(rng, t, 0.7)
    assert abs(M.macro_f1(M.confusion(q, t)) - f1_score(t, q.argmax(1), average="macro")) < 1e-12
    r = M.per_class(q, t, list("abcd"))[0]
    assert abs(r["recall"] - ((q.argmax(1) == 0) & (t == 0)).sum() / (t == 0).sum()) < 1e-12


def test_holm_and_mcnemar():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    a, b = np.r_[np.ones(15), np.zeros(5), np.ones(3)], np.r_[np.zeros(15), np.ones(5), np.ones(3)]
    x, y, p = mcnemar_exact(a, b)
    assert (x, y) == (15, 5) and abs(p - 0.0414) < 1e-3


def test_bootstrap_interval_covers_and_widens_with_units():
    rng = np.random.default_rng(1)
    d = np.repeat(rng.normal(0.1, 1, 200), 5)                   # 5 identical images per unit
    lo, hi = unit_bootstrap(d, np.arange(1000) // 5, 2000)
    lo2, hi2 = unit_bootstrap(d, np.arange(1000), 2000)
    assert lo < d.mean() < hi and (hi - lo) > 1.8 * (hi2 - lo2)
    t = rng.integers(0, 4, 400)
    a, b = _p(rng, t, 0.9).argmax(1), _p(rng, t, 0.7).argmax(1)
    f, lo, hi = macro_f1_bootstrap(a, b, t, np.arange(400) // 2, 4, 1000)
    assert abs(f - (f1_score(t, a, average="macro") - f1_score(t, b, average="macro"))) < 1e-12 and 0 < lo < f < hi


def _study(gate_acc, other_acc, seed=0, n=3000):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, n)
    P = {k: {v: _p(np.random.default_rng([seed, i]), y, gate_acc if k == "gate" else other_acc) for v in ("raw", "scaled")}
         for i, k in enumerate(NAMES)}
    return P, y, np.arange(n) // 3


def test_decisions_have_the_right_direction():
    t, d = T.planned_tests(*_study(0.95, 0.88), CFG)
    assert d == {"H1": True, "H2": True, "H3": True} and (t.difference < 0).all() and (t.high < 0).all()
    t, d = T.planned_tests(*_study(0.88, 0.95), CFG)
    assert not any(d.values()) and t.favours_other.all()
    assert list(t.against) == ["soft_voting", "fixed_weight", "soft_voting", "logistic", "mlp", "best_single"]


def test_no_false_support_when_rules_are_equal():
    hits = sum(any(T.planned_tests(*_study(0.93, 0.93, s, 900), {**CFG, "sign_flip_draws": 1000, "bootstrap_resamples": 50})[1].values())
               for s in range(30))
    assert hits <= 4


def test_tumor_only_rescales_and_renumbers():
    P, y, unit = _study(0.9, 0.9, n=400)
    keep = np.flatnonzero(y != 2)
    Q, t = T.tumor_only(P, y, keep, [0, 1, 3])
    assert Q["gate"]["raw"].shape == (len(keep), 3) and np.allclose(Q["gate"]["raw"].sum(1), 1)
    assert set(t) == {0, 1, 2} and (t[y[keep] == 3] == 2).all()


def test_equal_units_ignore_unit_size():
    P, y, _ = _study(0.9, 0.9, n=400)
    bad = np.full((400, 4), 0.1); bad[np.arange(400), (y + 1) % 4] = 0.7
    good = np.full((400, 4), 0.1); good[np.arange(400), y] = 0.7
    unit = np.r_[np.zeros(200, int), np.arange(1, 201)]          # one unit holds half of all images
    first = (unit == 0)[:, None]
    P["gate"]["raw"], P["soft_voting"]["raw"] = np.where(first, bad, good), good
    plain = T.compare(P, y, unit, "error", "soft_voting", CFG)
    equal = T.compare(P, y, unit, "error", "soft_voting", CFG, units_equal=True)
    assert abs(plain["difference"] - 50) < 1e-9 and abs(equal["difference"] - 100 / 201) < 1e-9
    assert plain["p"] > 0.9 and plain["mcnemar_p"] < 1e-6            # one unit is no evidence; McNemar is fooled
