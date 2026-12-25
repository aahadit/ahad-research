import numpy as np
from btgate import followup as U


def test_groups_use_different_folds_and_right_sizes():
    g = U.groups(5)
    assert [len(g[("ResNet101", n)]) for n in range(1, 6)] == [5, 10, 10, 5, 1]
    assert [len(g[("mixed", n)]) for n in range(2, 6)] == [20, 60, 30, 20]
    for (kind, n), gs in g.items():
        assert all(len(x) == n for x in gs)
        if kind in ("mixed", "ResNet101", "DenseNet169"):
            assert all(len({i for _, i in x}) == n for x in gs)          # no inner fold twice
        if kind == "mixed":
            assert all({a for a, _ in x} == {U.R, U.D} for x in gs)


def test_group_errors_by_hand():
    rng = np.random.default_rng(0)
    P, y = rng.dirichlet(np.ones(4), (2, 5, 30)), rng.integers(0, 4, 30)
    E = U.group_errors(P, y)
    by_hand = np.mean([((P[0, i] + P[1, j]).argmax(1) != y) for i in range(5) for j in range(5) if i != j], axis=0)
    assert np.allclose(E[("mixed", 2)], by_hand)
    assert np.allclose(E[("all networks", 10)], P.mean((0, 1)).argmax(1) != y)


def test_picks():
    assert (U.picked_right(np.array([.9, .2, .5, .6]), np.array([True, False, True, False])) == [1, 1, .5, 0]).all()
