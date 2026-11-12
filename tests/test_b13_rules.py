"""Brief 13 C3: the second rule family (scripts/audit_20261112/b13_rules.py)."""
import importlib.util
import os

import numpy as np

_p = os.path.join(os.path.dirname(__file__), "..", "scripts", "audit_20261112", "b13_rules.py")
_spec = importlib.util.spec_from_file_location("b13_rules", _p)
br = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(br)


def _q(n=900, seed=0):
    rng = np.random.default_rng(seed)
    return br.rule_quantities(rng.lognormal(3, 1, n), rng.normal(size=(n, 3)) * [3, 1, 0.5])


def test_threshold_rules_are_thirds():
    q = _q()
    for rule in ("volume_threshold", "centroid_threshold"):
        t = br.rule_effect(rule, q)
        assert set(np.unique(t)) == {-1.0, 0.0, 1.0}
        assert all(abs((t == v).mean() - 1 / 3) < 0.01 for v in (-1, 0, 1))
        x = q[rule.split("_")[0]]
        assert x[t == 1].min() > x[t == 0].max() >= x[t == 0].min() > x[t == -1].max()


def test_graded_rules_are_linear_in_rank():
    q = _q()
    for rule in ("volume_graded", "centroid_graded"):
        t = br.rule_effect(rule, q)
        x = q[rule.split("_")[0]]
        assert t.min() == -1 and t.max() == 1
        np.testing.assert_allclose(np.sort(t), np.linspace(-1, 1, len(t)))
        assert np.all(np.diff(t[np.argsort(x)]) > 0)


def test_null_rule_and_principal_axis():
    q = _q()
    assert np.all(br.rule_effect("null", q) == 0)
    c = np.random.default_rng(1).normal(size=(5000, 3)) * [0.5, 3, 1]       # most variance along y
    pc = br.rule_quantities(np.ones(5000), c)["centroid"]
    assert abs(np.corrcoef(pc, c[:, 1])[0, 1]) > 0.98


def test_outcomes_have_the_stated_means_and_share_the_draws():
    n = 200_000
    W, u = br.draws(3, 4, n)
    assert abs(W.mean() - 0.5) < 0.005
    for tau in (-1.0, -0.4, 0.0, 0.6, 1.0):
        Y = br.outcomes(np.full(n, tau), W, u)
        assert abs(Y[W == 1].mean() - (0.5 + tau / 2)) < 0.006
        assert abs(Y[W == 0].mean() - (0.5 - tau / 2)) < 0.006
    W2, u2 = br.draws(3, 4, n)
    np.testing.assert_array_equal(W, W2); np.testing.assert_array_equal(u, u2)
    assert not np.array_equal(W, br.draws(3, 5, n)[0])


def test_spread_of_the_estimated_effect():
    s = br.spread(np.array([0.1, -0.1, 0.3]))
    assert abs(s["tau_hat_mean"] - 0.1) < 1e-12 and abs(s["tau_hat_sd"] - 0.2) < 1e-12
