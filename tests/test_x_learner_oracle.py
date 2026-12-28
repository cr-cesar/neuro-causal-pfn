"""Paper B estimators (28 Dec 2026): the X-learner, the DR-learner for any base
with a regressor twin, the built-in and TabICL regressor twins, and the
representation term (M-e: a regressor fitted to the true effects).

TabPFN / TabICL are not needed offline: ``sk_test`` is a small sklearn random
forest registered through the replica's classifier and regressor interfaces.
TEST-ONLY: it stands in for the panel here and is never used by the real scoring."""
import sys
import types

import numpy as np
import pandas as pd
import pytest

from neurocausalpfn.prior import giles_replica as gr
from tests.test_giles_replica import _fake_pair, _labels


@pytest.fixture
def sk_test(monkeypatch):
    """TEST-ONLY stand-ins for a panel member (classifier and regressor of one name)."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    monkeypatch.setattr(gr, "CLASSIFIERS", {})
    monkeypatch.setattr(gr, "REGRESSORS", {})
    gr.register_classifier("sk_test", lambda: RandomForestClassifier(
        n_estimators=60, min_samples_leaf=3, random_state=0))
    gr.register_regressor("sk_test", lambda: RandomForestRegressor(
        n_estimators=100, min_samples_leaf=5, random_state=0))
    return "sk_test"


def _info_latents(labels, seed=2):
    sl = gr.deficit_slice(labels, 1)
    y = labels["filename"].map(dict(zip(sl["filename"], sl["y_true"]))).to_numpy(float)
    rng = np.random.default_rng(seed)
    return np.stack([y + 0.1 * rng.normal(size=len(y)), rng.normal(size=len(y))], axis=1)


# --------------------------------------------------------------------------- X-learner
def test_x_learner_steps_with_mean_models(monkeypatch):
    """Mean-only models make every stage explicit: mu_w = arm mean, tau_w = mean
    imputed effect, tau = 0.5 tau0 + 0.5 tau1 = m1 - m0."""
    seen = {"clf": [], "reg": []}

    class _MeanClf:
        def fit(self, X, y):
            seen["clf"].append(len(y)); self.classes_ = np.array([0, 1]); self.m = float(np.mean(y)); return self

        def predict_proba(self, X):
            return np.tile([1 - self.m, self.m], (len(X), 1))

    class _MeanReg:
        def fit(self, X, y):
            seen["reg"].append(np.asarray(y, float).copy()); self.m = float(np.mean(y)); return self

        def predict(self, X):
            return np.full(len(X), self.m)

    monkeypatch.setattr(gr, "CLASSIFIERS", {"mean": _MeanClf})
    monkeypatch.setattr(gr, "REGRESSORS", {"mean": _MeanReg})
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3)); W = np.array([1, 0] * 25); Y = rng.integers(0, 2, 50)
    Y[:4] = [1, 0, 0, 1]                                    # both arms hold both outcomes
    tau, p0 = gr._fit_predict_x(X, W, Y, X[:7], "mean")
    m1, m0 = Y[W == 1].mean(), Y[W == 0].mean()
    assert np.allclose(tau, m1 - m0) and np.allclose(p0, 0.0)
    assert sorted(seen["clf"]) == [25, 25]                  # one outcome model per arm
    d1, d0 = seen["reg"][0], seen["reg"][1]                 # imputed effects, from the other arm's model
    assert np.allclose(d1, Y[W == 1] - m0) and np.allclose(d0, m1 - Y[W == 0])


def test_x_learner_empty_arm_gives_no_effect(sk_test):
    X = np.random.default_rng(0).normal(size=(20, 2))
    tau, p0 = gr._fit_predict_x(X, np.ones(20, int), np.r_[np.ones(10), np.zeros(10)].astype(int),
                                X[:5], sk_test)
    assert np.all(tau == 0) and np.all(p0 == 0)


def test_x_recovers_a_known_heterogeneous_effect(sk_test):
    rng = np.random.default_rng(0)
    n, n_te = 3000, 500
    X = rng.normal(size=(n + n_te, 3))
    tau = 0.4 * np.tanh(2 * X[:, 0])
    base = 0.5 + 0.1 * np.tanh(X[:, 1]) - tau / 2
    W = rng.integers(0, 2, n + n_te)
    Y = (rng.random(n + n_te) < base + tau * W).astype(int)
    tau_hat, p0 = gr._fit_predict_x(X[:n], W[:n], Y[:n], X[n:], sk_test)
    pehe_x = gr.pehe(tau_hat - p0, tau[n:])
    pehe_const = gr.pehe(np.full(n_te, tau[:n].mean()), tau[n:])
    assert pehe_x < 0.9 * pehe_const
    assert np.corrcoef(tau_hat, tau[n:])[0, 1] > 0.6


def test_x_in_the_replica_is_secondary_and_leaves_other_rows_unchanged(sk_test):
    labels = _labels(240)
    Z = _info_latents(labels)
    scen = dict(gr.HEADLINE_SCENARIOS["ideal"])
    gr.register_builtin_regressors()
    clfs = ["logistic_regression", "extra_trees", sk_test]
    base = gr.evaluate_representation(Z, labels, {1: _fake_pair()}, scen, n_folds=5, deficits=[1],
                                      classifiers=clfs, learners=("one", "two"))
    preds = []
    res = gr.evaluate_representation(Z, labels, {1: _fake_pair()}, scen, n_folds=5, deficits=[1],
                                     classifiers=clfs, learners=("one", "two", "x"),
                                     oracle=[sk_test], collect_preds=preds)
    x = res[res["learner"] == "x"]
    assert set(x["classifier"]) == set(clfs) and (x["analysis"] == "secondary").all()
    assert np.isfinite(x["pehe_paper"]).all()
    # the S- and T-rows are the same, value for value, with the X-learner and the
    # representation term added (extra_trees included: its draws come after them)
    st = res[res["learner"].isin(["one", "two"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(st, base)
    agg, agg0 = gr.headline_row(res), gr.headline_row(base)
    assert agg["learner"] in ("one", "two")
    pd.testing.assert_series_equal(pd.Series(agg, dtype=object), pd.Series(agg0, dtype=object))
    p = pd.DataFrame(preds)
    assert set(p["learner"]) == {"one", "two", "x", "oracle"}


def test_x_classifiers_and_needs_a_twin(sk_test):
    labels = _labels(120)
    scen = dict(gr.HEADLINE_SCENARIOS["ideal"])
    with pytest.raises(ValueError, match="X-learner needs a regressor twin"):
        gr.evaluate_representation(np.zeros((120, 2)), labels, {1: _fake_pair()}, scen, n_folds=5,
                                   deficits=[1], classifiers=["logistic_regression", sk_test],
                                   learners=("one", "x"))
    res = gr.evaluate_representation(_info_latents(labels), labels, {1: _fake_pair()}, scen, n_folds=5,
                                     deficits=[1], classifiers=["logistic_regression", sk_test],
                                     learners=("one", "x"), x_classifiers=[sk_test])
    assert set(res.loc[res["learner"] == "x", "classifier"]) == {sk_test}


def test_x_refused_under_allocation_bias(sk_test):
    with pytest.raises(ValueError, match="propensity"):
        gr.evaluate_representation(np.zeros((40, 2)), _labels(40), {1: _fake_pair()},
                                   dict(gr.HEADLINE_SCENARIOS["location_bias"]), n_folds=5,
                                   deficits=[1], classifiers=[sk_test], learners=("one", "x"))


# --------------------------------------------------------------------------- DR for any base
def test_dr_classifiers_explicit_and_built_in_twins(sk_test):
    labels = _labels(240)
    Z = _info_latents(labels)
    scen = dict(gr.HEADLINE_SCENARIOS["ideal"])
    gr.register_builtin_regressors()                        # twins registered for every built-in ...
    res = gr.evaluate_representation(Z, labels, {1: _fake_pair()}, scen, n_folds=5, deficits=[1],
                                     classifiers=["logistic_regression", "extra_trees", sk_test],
                                     learners=("one", "dr"), dr_classifiers=[sk_test])
    assert set(res.loc[res["learner"] == "dr", "classifier"]) == {sk_test}   # ... DR only as asked
    res = gr.evaluate_representation(Z, labels, {1: _fake_pair()}, scen, n_folds=5, deficits=[1],
                                     classifiers=["logistic_regression", "extra_trees"],
                                     learners=("dr",), dr_classifiers=["logistic_regression", "extra_trees"])
    assert set(res["classifier"]) == {"logistic_regression", "extra_trees"}
    assert (res["analysis"] == "secondary").all() and np.isfinite(res["pehe_paper"]).all()
    # no primary row at all: the headline is empty, not wrong
    assert gr.headline_row(res)["classifier"] == ""
    with pytest.raises(ValueError, match="DR-learner needs a regressor twin"):
        gr.evaluate_representation(Z, labels, {1: _fake_pair()}, scen, n_folds=5, deficits=[1],
                                   classifiers=["logistic_regression"], learners=("dr",),
                                   dr_classifiers=["tabicl"])


def test_builtin_regressor_twins(monkeypatch):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge
    monkeypatch.setattr(gr, "REGRESSORS", {})
    gr.register_builtin_regressors(["logistic_regression"])
    assert set(gr.REGRESSORS) == {"logistic_regression"}
    r = gr._regressor("logistic_regression")
    assert isinstance(r, Ridge) and r.alpha == 1.0
    gr.register_builtin_regressors()
    e = gr._regressor("extra_trees")
    assert isinstance(e, ExtraTreesRegressor) and e.get_params() == ExtraTreesRegressor().get_params()
    with pytest.raises(ValueError, match="no built-in regressor twin"):
        gr.register_builtin_regressors(["tabpfn"])


# --------------------------------------------------------------------------- representation term
def test_oracle_rows_bound_and_informative(sk_test):
    labels = _labels(240)
    scen = dict(gr.HEADLINE_SCENARIOS["ideal"])
    out = {}
    for tag, Z in (("info", _info_latents(labels)), ("noise", np.random.default_rng(3).normal(size=(240, 2)))):
        res = gr.evaluate_representation(Z, labels, {1: _fake_pair()}, scen, n_folds=5, deficits=[1],
                                         classifiers=[sk_test], learners=("one",), oracle=[sk_test])
        o = res[res["learner"] == "oracle"]
        s = res[res["learner"] == "one"]
        assert (o["analysis"] == "bound").all() and set(o["classifier"]) == {sk_test}
        assert o["n_test"].tolist() == s["n_test"].tolist() and o["n_train"].tolist() == s["n_train"].tolist()
        assert gr.headline_row(res)["learner"] == "one"
        out[tag] = o["pehe_paper"].mean()
    assert out["info"] < out["noise"] - 0.3                 # the true effect is readable from the latents


def test_oracle_fits_the_true_effect_of_the_training_images(monkeypatch):
    got = []

    class _Rec:
        def fit(self, X, y):
            got.append(np.asarray(y, float).copy()); self.m = float(np.mean(y)); return self

        def predict(self, X):
            return np.full(len(X), self.m)

    monkeypatch.setattr(gr, "REGRESSORS", {"rec": _Rec})
    tau, p0 = gr._fit_predict_oracle(np.zeros((4, 1)), np.array([0.0, 0.5, 1.0, 1.0]), np.zeros((2, 1)), "rec")
    assert got[0].tolist() == [-1.0, 0.0, 1.0, 1.0]          # tau = 2 y_true - 1
    assert np.allclose(tau, 0.25) and np.allclose(p0, 0)
    with pytest.raises(ValueError, match="representation term needs"):
        gr.evaluate_representation(np.zeros((40, 2)), _labels(40), {1: _fake_pair()},
                                   dict(gr.HEADLINE_SCENARIOS["ideal"]), n_folds=5, deficits=[1],
                                   classifiers=["logistic_regression"], oracle=["missing"])


def test_headline_ignores_x_and_oracle_rows():
    rows = []
    for d in ("hearing", "language"):
        for learner, v in (("one", 0.5), ("x", 0.1), ("oracle", 0.05)):
            rows.append({"deficit": d, "fold": 0, "classifier": "tabpfn", "learner": learner,
                         "pehe": v, "pehe_paper": v, "prescriptive_balacc": 0.5, "pehe_xor": v})
    agg = gr.headline_row(pd.DataFrame(rows))
    assert agg["learner"] == "one" and agg["pehe_paper_mean"] == pytest.approx(0.5)


# --------------------------------------------------------------------------- panel twins
def test_panel_regressor_twins_tabicl(monkeypatch):
    from neurocausalpfn.pfn import panel

    class _FakeReg:
        made = []
        checkpoint_version = "tabicl-regressor-test.ckpt"

        def __init__(self, **kw):
            self.kw = kw; _FakeReg.made.append(kw)

        def fit(self, X, y):
            self.m = float(np.mean(y)); return self

        def predict(self, X):
            return np.full(len(X), self.m)

    class _FakeClf(_FakeReg):
        classes_ = np.array([0, 1])

        def predict_proba(self, X):
            return np.tile([0.5, 0.5], (len(X), 1))

    tp = types.ModuleType("tabpfn"); tp.TabPFNClassifier = _FakeClf; tp.TabPFNRegressor = _FakeReg
    tps = types.ModuleType("tabpfn.settings")
    tps.settings = types.SimpleNamespace(tabpfn=types.SimpleNamespace(model_version="v3.5"))
    ti = types.ModuleType("tabicl"); ti.TabICLClassifier = _FakeClf; ti.TabICLRegressor = _FakeReg
    for k, v in (("tabpfn", tp), ("tabpfn.settings", tps), ("tabicl", ti)):
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.setattr(panel, "_version", lambda dist: "9.9")
    monkeypatch.setattr(panel, "REPORTED", {})
    monkeypatch.setattr(gr, "CLASSIFIERS", {})
    monkeypatch.setattr(gr, "REGRESSORS", {})
    monkeypatch.delenv("TABPFN_MODEL_PATH", raising=False)
    # --dr's registration is unchanged: TabPFN's twin only, even with TabICL in the panel
    panel.register_panel(["tabpfn", "tabicl"], device="cpu", seed=3, regressors=True)
    assert set(gr.REGRESSORS) == {"tabpfn"}
    # twins by name, warmed up now
    n_before = len(_FakeReg.made)
    panel.register_regressors(["tabicl"], device="cpu", seed=3, warm_up=True)
    assert len(_FakeReg.made) == n_before + 1               # built once, at registration
    r1, r2 = gr._regressor("tabicl"), gr._regressor("tabicl")
    assert r1 is r2 and r1.name == "tabicl_regressor" and r1.n_fits == 0
    kw = _FakeReg.made[-1]
    assert kw["device"] == "cpu" and kw["random_state"] == 3 and kw["n_estimators"] == 8
    assert r1.fit(np.zeros((4, 2)), np.arange(4.0)).predict(np.zeros((3, 2))).tolist() == [1.5] * 3
    with pytest.raises(ValueError, match="no regressor twin"):
        panel.register_regressors(["tabpfn_ft"])
