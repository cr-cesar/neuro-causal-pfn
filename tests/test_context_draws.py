"""Arm-balanced context draws shared by every estimator (Brief 13, analysis 3)."""
import numpy as np
import pandas as pd

from neurocausalpfn.prior import giles_replica as gr
from test_giles_replica import _fake_pair, _labels


def test_draw_is_balanced_deterministic_and_varies_with_the_draw():
    W = np.r_[np.ones(300, int), np.zeros(250, int)]
    a = gr.draw_context(W, 64, (3, 1, 64, 0))
    assert len(a) == 64 and (W[a] == 1).sum() == 32 and (W[a] == 0).sum() == 32
    assert len(np.unique(a)) == 64 and np.all(np.diff(a) > 0)
    np.testing.assert_array_equal(a, gr.draw_context(W, 64, (3, 1, 64, 0)))
    assert not np.array_equal(a, gr.draw_context(W, 64, (3, 1, 64, 1)))


def test_small_arm_and_small_slice():
    W = np.r_[np.ones(10, int), np.zeros(200, int)]
    a = gr.draw_context(W, 64, (0, 1, 64, 0))
    assert (W[a] == 1).sum() == 10 and (W[a] == 0).sum() == 32
    np.testing.assert_array_equal(gr.draw_context(W[:40], 64, (0, 1, 64, 0)), np.arange(40))
    np.testing.assert_array_equal(gr.draw_context(W, 0, (0, 1, 0, 0)), np.arange(len(W)))


def _score(monkeypatch, cap=None, draw=None, classifiers=("logistic_regression",)):
    for var, val in (("GILES_CONTEXT_CAP", cap), ("GILES_CONTEXT_DRAW", draw)):
        if val is None:
            monkeypatch.delenv(var, raising=False)
        else:
            monkeypatch.setenv(var, str(val))
    df = _labels(240)
    Z = np.random.default_rng(0).normal(size=(240, 4))
    return gr.evaluate_representation(Z, df, {1: _fake_pair()}, gr.HEADLINE_SCENARIOS["ideal"], n_folds=4,
                                      deficits=[1], classifiers=list(classifiers))


def test_unset_cap_leaves_the_scoring_unchanged(monkeypatch):
    a = _score(monkeypatch)
    b = _score(monkeypatch, cap=0, draw=3)
    assert "context_cap" not in a.columns and "context_cap" not in b.columns
    pd.testing.assert_frame_equal(a, b)


def test_cap_applies_to_every_estimator_with_the_same_rows(monkeypatch):
    seen = {}

    def spy(name):
        def fn(Xtr, W, Y, Xte):
            seen.setdefault(name, []).append((Xtr.copy(), W.copy(), Y.copy()))
            return np.full(len(Xte), 0.6), np.full(len(Xte), 0.4)
        return fn

    gr.register_estimator("spy_a", spy("a"))
    gr.register_estimator("spy_b", spy("b"))
    try:
        r = _score(monkeypatch, cap=20, draw=2, classifiers=("logistic_regression", "spy_a", "spy_b"))
    finally:
        gr.ESTIMATORS.pop("spy_a"); gr.ESTIMATORS.pop("spy_b")
    assert (r["n_train"] <= 20).all() and (r["context_cap"] == 20).all() and (r["context_draw"] == 2).all()
    for (xa, wa, ya), (xb, wb, yb) in zip(seen["a"], seen["b"]):
        np.testing.assert_array_equal(xa, xb); np.testing.assert_array_equal(wa, wb)
        np.testing.assert_array_equal(ya, yb)
        assert len(wa) <= 20
        if len(wa) == 20:                                                  # both arms large enough: 10 and 10
            assert int(wa.sum()) == 10
