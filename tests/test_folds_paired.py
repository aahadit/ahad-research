import numpy as np
import pandas as pd

from btgate.data.folds import Run, check, nested_folds
from btgate.eval.paired import power_table, sign_flip_p


def _index(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for lab, n in (("glioma", 65), ("meningioma", 190), ("notumor", 290), ("pituitary", 75)):
        for u in range(n):
            size = int(min(80, 1 + rng.pareto(1.0) * 4))
            rows += [(f"{lab}{u}_{j}", lab, f"{lab}{u}", "figshare" if u % 4 else "other") for j in range(size)]
    return pd.DataFrame(rows, columns=["relpath", "label", "unit", "source"])


def test_nested_folds_are_leak_free_and_balanced():
    idx = _index()
    f = nested_folds(idx, 5, 5, 0.12, seed=2026)
    check(f, 5, 5)
    share = pd.crosstab(f.label, f.outer, normalize="index")
    assert share.min().min() > 0.15 and share.max().max() < 0.25
    val = (f.r00 == "val").sum() / f.r00.isin(["train", "val"]).sum()
    assert 0.09 < val < 0.15
    assert nested_folds(idx, 5, 5, 0.12, seed=2026).equals(f)


def test_check_catches_a_leak():
    f = nested_folds(_index(), 5, 5, 0.12, seed=1)
    u = f[f.unit.map(f.unit.value_counts()) > 3].unit.iloc[0]
    f.loc[f.index[f.unit == u][0], "r00"] = "train" if f.loc[f.unit == u, "r00"].iloc[0] != "train" else "test"
    try:
        check(f, 5, 5)
    except AssertionError:
        return
    raise AssertionError("leak not caught")


def test_test_labels_are_hidden():
    f = nested_folds(_index(), 5, 5, 0.12, seed=1)
    run = Run.load(f, 2, 3, ["glioma", "meningioma", "notumor", "pituitary"])
    assert (run.labels[run.rows["test"]] == -1).all()
    assert (run.labels[np.concatenate([run.rows[r] for r in ("train", "val", "heldout")])] >= 0).all()


def test_sign_flip_respects_units():
    # 20 images won, 5 lost. As independent images: clear. All wins inside one patient: no evidence.
    diff = np.r_[np.ones(20), -np.ones(5)]
    assert sign_flip_p(diff, np.arange(25)) < 0.01
    assert sign_flip_p(diff, np.r_[np.zeros(20), np.arange(1, 6)]) > 0.05
    rng = np.random.default_rng(0)
    null = [sign_flip_p(rng.choice([-1, 0, 1], 60), np.arange(60) // 3, 2000, s) for s in range(200)]
    assert np.mean(np.array(null) < 0.05) < 0.10


def test_power_rises_with_the_gain():
    t = power_table(np.repeat([1, 5, 40], [100, 60, 20]), discordant=(0.04,), sims=500)
    p = [r["power"] for r in t]
    assert p[0] < 0.08 and p[-1] > p[2] and p[-1] > 0.2
