"""DR-learner (secondary estimator, 11 Dec): pseudo-outcome, cross-fitting,
recovery of a known heterogeneous effect, its place in the replica (scored
like the S-learner, never in the headline), and TabPFN's regressor twin.

TabPFN is not needed offline: ``sk_test`` is a small sklearn random forest
registered through the replica's classifier and regressor interfaces.
TEST-ONLY: it stands in for TabPFN here and is never used by the real scoring."""
import sys
import types

import numpy as np
import pandas as pd
import pytest

from neurocausalpfn.prior import giles_replica as gr
from tests.test_giles_replica import _fake_pair, _labels


@pytest.fixture
def sk_test(monkeypatch):
    """TEST-ONLY stand-ins for TabPFN (classifier and regressor of one name)."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    monkeypatch.setattr(gr, "CLASSIFIERS", {})
    monkeypatch.setattr(gr, "REGRESSORS", {})
    gr.register_classifier("sk_test", lambda: RandomForestClassifier(
        n_estimators=60, min_samples_leaf=3, random_state=0))
    gr.register_regressor("sk_test", lambda: RandomForestRegressor(
        n_estimators=100, min_samples_leaf=5, random_state=0))
    return "sk_test"


def test_pseudo_outcome_formula():
    W = np.array([1, 0, 1, 0]); Y = np.array([1.0, 0.0, 0.0, 1.0])
    mu0 = np.array([0.2, 0.2, 0.4, 0.4]); mu1 = np.array([0.7, 0.7, 0.1, 0.1])
    phi = gr.dr_pseudo_outcome(W, Y, mu0, mu1)
    # e = 0.5: weight (W - 0.5) / 0.25 = +2 treated, -2 control
    expect = mu1 - mu0 + np.array([2 * (1 - 0.7), -2 * (0 - 0.2), 2 * (0 - 0.1), -2 * (1 - 0.4)])
    assert np.allclose(phi, expect)
    # with perfect nuisances the pseudo-outcome is unbiased for tau
    rng = np.random.default_rng(0)
    n = 200000
    x = rng.normal(size=n); W = rng.integers(0, 2, n)
    m0, tau = 0.3 * x, 1.0 + x
    Y = m0 + tau * W + rng.normal(size=n)
    phi = gr.dr_pseudo_outcome(W, Y, m0, m0 + tau)
    assert abs((phi - tau).mean()) < 0.02


def test_cross_fitting_fit_count_and_out_of_fold(monkeypatch):
    clf_fits, reg_fits = [], []

    class _CountClf:
        """outcome models: the classifier, fitted on binary Y, read by predict_proba"""
        def fit(self, X, y):
            assert set(np.unique(y)) <= {0, 1}
            clf_fits.append(set(np.round(X[:, 0], 9)))
            self.classes_ = np.array([0, 1]); self.m = float(np.mean(y)); return self

        def predict_proba(self, X):
            return np.tile([1 - self.m, self.m], (len(X), 1))

    class _CountReg:
        """final stage: the regressor, fitted on the continuous pseudo-outcome"""
        def fit(self, X, y):
            reg_fits.append((set(np.round(X[:, 0], 9)), np.asarray(y)))
            self.m = float(np.mean(y)); return self

        def predict(self, X):
            return np.full(len(X), self.m)

    monkeypatch.setattr(gr, "CLASSIFIERS", {"cnt": _CountClf})
    monkeypatch.setattr(gr, "REGRESSORS", {"cnt": _CountReg})
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 2)); W = np.tile([0, 1], 30); Y = rng.integers(0, 2, 60).astype(float)
    tau, zero, phi = gr._fit_predict_dr(X, W, Y, X[:7], "cnt", k_folds=5, seed=3, return_phi=True)
    assert len(clf_fits) == 2 * 5 and len(reg_fits) == 1     # mu0, mu1 per fold + one final stage
    assert reg_fits[0][0] == set(np.round(X[:, 0], 9))       # final stage: whole training slice
    assert np.allclose(reg_fits[0][1], phi)                  # ... on the out-of-fold pseudo-outcome
    for s in clf_fits:
        assert len(s) < 60 * 0.5                             # an arm of 4/5 of the slice
    assert tau.shape == (7,) and np.all(zero == 0) and phi.shape == (60,)
    # seeded: the same folds every time
    tau2, _ = gr._fit_predict_dr(X, W, Y, X[:7], "cnt", k_folds=5, seed=3)
    assert np.allclose(tau, tau2)


def test_dr_recovers_a_known_heterogeneous_effect(sk_test):
    # binary outcome, as in the virtual trial: P(Y=1) = base + tau(x) * W
    rng = np.random.default_rng(0)
    n, n_te = 3000, 500
    X = rng.normal(size=(n + n_te, 3))
    tau = 0.4 * np.tanh(2 * X[:, 0])                   # heterogeneous true effect in [-0.4, 0.4]
    base = 0.5 + 0.1 * np.tanh(X[:, 1]) - tau / 2
    W = rng.integers(0, 2, n + n_te)                   # randomised, propensity 0.5
    Y = (rng.random(n + n_te) < base + tau * W).astype(int)
    tau_hat, p0 = gr._fit_predict_dr(X[:n], W[:n], Y[:n], X[n:], sk_test, k_folds=5, seed=0)
    pehe_dr = gr.pehe(tau_hat - p0, tau[n:])
    pehe_const = gr.pehe(np.full(n_te, tau[:n].mean()), tau[n:])   # the average effect only
    pehe_perm = gr.pehe(rng.permutation(tau_hat), tau[n:])          # chance ordering
    assert pehe_dr < 0.9 * pehe_const and pehe_dr < 0.6 * pehe_perm
    assert np.corrcoef(tau_hat, tau[n:])[0, 1] > 0.6


def test_dr_in_the_replica_is_secondary_and_scored_like_s(sk_test):
    labels = _labels(240)
    sl = gr.deficit_slice(labels, 1)
    y = labels["filename"].map(dict(zip(sl["filename"], sl["y_true"]))).to_numpy(float)
    rng = np.random.default_rng(2)
    Z_info = np.stack([y + 0.1 * rng.normal(size=len(y)), rng.normal(size=len(y))], axis=1)
    Z_noise = rng.normal(size=(len(y), 2))
    scen = dict(gr.HEADLINE_SCENARIOS["ideal"])
    out = {}
    for tag, Z in (("info", Z_info), ("noise", Z_noise)):
        res = gr.evaluate_representation(Z, labels, {1: _fake_pair()}, scen, n_folds=5, deficits=[1],
                                         classifiers=["logistic_regression", sk_test],
                                         learners=("one", "dr"))
        # DR only for the family with a regressor; same trials and test sets as S
        dr = res[res["learner"] == "dr"]
        s = res[(res["learner"] == "one") & (res["classifier"] == sk_test)]
        assert set(dr["classifier"]) == {sk_test} and (dr["analysis"] == "secondary").all()
        assert (res.loc[res["learner"] != "dr", "analysis"] == "primary").all()
        assert dr["n_test"].tolist() == s["n_test"].tolist()
        assert np.isfinite(dr["pehe_paper"]).all()
        out[tag] = dr["pehe_paper"].mean()
        agg = gr.headline_row(res)
        assert agg["learner"] != "dr" and agg.get("learner_paper") != "dr"
    assert out["info"] < out["noise"] - 0.2              # informative latents help the DR-learner


def test_headline_never_selects_the_dr_learner():
    rows = []
    for d in ("hearing", "language"):
        for learner, v in (("one", 0.5), ("dr", 0.1)):
            rows.append({"deficit": d, "fold": 0, "classifier": "tabpfn", "learner": learner,
                         "pehe": v, "pehe_paper": v, "prescriptive_balacc": 0.5, "pehe_xor": v})
    agg = gr.headline_row(pd.DataFrame(rows))
    assert agg["learner"] == "one" and agg["pehe_paper_mean"] == pytest.approx(0.5)


def test_dr_refused_under_allocation_bias(sk_test):
    with pytest.raises(ValueError, match="propensity"):
        gr.evaluate_representation(np.zeros((40, 2)), _labels(40), {1: _fake_pair()},
                                   dict(gr.HEADLINE_SCENARIOS["location_bias"]), n_folds=5,
                                   deficits=[1], classifiers=[sk_test], learners=("one", "dr"))


def test_panel_registers_the_tabpfn_regressor_twin(monkeypatch):
    from neurocausalpfn.pfn import panel

    class _FakeReg:
        made = []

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
    monkeypatch.setitem(sys.modules, "tabpfn", tp)
    monkeypatch.setitem(sys.modules, "tabpfn.settings", tps)
    monkeypatch.setattr(panel, "_version", lambda dist: "9.9")
    monkeypatch.setattr(panel, "REPORTED", {})
    monkeypatch.setattr(gr, "CLASSIFIERS", {})
    monkeypatch.setattr(gr, "REGRESSORS", {})
    monkeypatch.delenv("TABPFN_MODEL_PATH", raising=False)
    panel.register_panel(["tabpfn"], device="cpu", seed=7)
    assert "tabpfn" not in gr.REGRESSORS                # only on request
    panel.register_panel(["tabpfn"], device="cpu", seed=7, regressors=True)
    r1, r2 = gr._regressor("tabpfn"), gr._regressor("tabpfn")
    assert r1 is r2                                     # one instance, refitted
    assert r1.fit(np.zeros((5, 2)), np.arange(5.0)).predict(np.zeros((2, 2))).tolist() == [2.0, 2.0]
    clf_kw, reg_kw = _FakeReg.made[0], _FakeReg.made[-1]
    for key in ("device", "n_estimators", "random_state", "ignore_pretraining_limits"):
        assert clf_kw[key] == reg_kw[key]               # same settings as the classifier
    monkeypatch.setenv("TABPFN_MODEL_PATH", "/x/ft.pth")
    with pytest.raises(ValueError, match="final stage"):
        panel.make_tabpfn_regressor(device="cpu")
