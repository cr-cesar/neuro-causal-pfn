"""Trials whose allocation depends on lesion location (Paper B, 31 Dec 2026): the 0.4 scenario, the simulator's
true propensity, the propensity estimated from the latents (cross-fitted, clipped), the allocation AUC, and the
DR- and X-learners with a per-patient propensity. Synthetic data only."""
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
        n_estimators=40, min_samples_leaf=3, random_state=0))
    gr.register_regressor("sk_test", lambda: RandomForestRegressor(
        n_estimators=60, min_samples_leaf=5, random_state=0))
    return "sk_test"


def _slice(n=60, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"filename": [f"l{i}" for i in range(n)], "centroid_x": rng.uniform(0, 20, n),
                         "centroid_y": rng.uniform(0, 22, n), "centroid_z": rng.uniform(0, 20, n),
                         "y_true": rng.choice([0.0, 0.5, 1.0], n)})


def test_scenario_04():
    sc = gr.HEADLINE_SCENARIOS["location_bias_040"]
    assert sc == {"TE": 1.0, "RE": 0.0, "BIAS": 0.4, "BIASTYPE": "observed"}
    for b in ("025", "050", "075", "095"):
        assert f"location_bias_{b}" in gr.HEADLINE_SCENARIOS


@pytest.mark.parametrize("bias", [0.0, 0.25, 0.4, 0.5, 0.75])
def test_true_propensity_matches_the_simulator(bias):
    """The allocation frequency over many trial seeds equals the true propensity, row by row; rows the
    simulator allocates deterministically get exactly 0 or 1."""
    sl = _slice()
    cents = _fake_pair().centroids
    e, _ = gr.GilesTrial(1.0, 0.0, bias, "observed", 0).propensity(sl, cents)
    draws = np.array([gr.GilesTrial(1.0, 0.0, bias, "observed", k).simulate(sl, cents)[0] for k in range(600)])
    freq = draws.mean(axis=0)
    assert np.abs(freq - e).max() < 0.09
    det = (e == 0) | (e == 1)
    assert np.array_equal(freq[det], e[det])
    if bias == 0:
        assert np.all(e == 0.5)
    if 0 < bias <= 0.5:
        assert e.min() == pytest.approx(0.5 - bias) and e.max() == pytest.approx(0.5 + bias)
    if bias == 0.75:
        assert det.any() and (~det).any()


@pytest.mark.parametrize("bias", [0.25, 0.4, 0.75])
def test_true_propensity_when_arm_1_has_the_lower_centroid(bias):
    """The other branch of the location allocation (audit of 31 Dec): the pair's subnetwork with the higher centroid
    is index 0, so the allocated rows (the upper end of the axis) get group 0 and P(W = 1) = 1 - q. The propensity is
    the mirror of _fake_pair's, row by row, and matches the simulator's allocation frequency."""
    sl, ev = _slice(), _slice(n=25, seed=1)
    up = _fake_pair().centroids
    low = tuple([c[1], c[0]] for c in up)
    assert int(np.argmax(up[0])) == 1 and int(np.argmax(low[0])) == 0
    e_up, ev_up = gr.GilesTrial(1.0, 0.0, bias, "observed", 0).propensity(sl, up, ev)
    e, e_ev = gr.GilesTrial(1.0, 0.0, bias, "observed", 0).propensity(sl, low, ev)
    assert np.allclose(e, 1 - e_up) and np.allclose(e_ev, 1 - ev_up)
    draws = np.array([gr.GilesTrial(1.0, 0.0, bias, "observed", k).simulate(sl, low)[0] for k in range(600)])
    freq = draws.mean(axis=0)
    assert np.abs(freq - e).max() < 0.09
    det = (e == 0) | (e == 1)
    assert np.array_equal(freq[det], e[det])
    # equal spans on the three axes: the trial's axis is x; arm 1 is now less likely the higher the centroid
    o = np.argsort(sl["centroid_x"].to_numpy())
    assert (np.diff(e[o]) <= 1e-12).all() and e[o][0] > e[o][-1]
    if bias <= 0.5:
        assert e.min() == pytest.approx(0.5 - bias) and e.max() == pytest.approx(0.5 + bias)
    else:
        assert det.any() and (~det).any()


def test_true_propensity_of_evaluation_rows_and_unobserved_bias():
    sl, ev = _slice(seed=0), _slice(n=25, seed=1)
    cents = _fake_pair().centroids
    tr = gr.GilesTrial(1.0, 0.0, 0.4, "observed", 0)
    e, e_ev = tr.propensity(sl, cents, ev)
    assert e_ev.shape == (25,) and set(np.round(e_ev, 12)) <= set(np.round(e, 12))
    # monotone in the centroid along the trial's axis, as the training rows are
    axis = "xyz"[int(np.argmax([abs(c[0] - c[1]) for c in cents]))]
    o = np.argsort(ev[f"centroid_{axis}"].to_numpy())
    d = np.diff(e_ev[o])
    assert (d >= -1e-12).all() or (d <= 1e-12).all()
    eu, eu_ev = gr.GilesTrial(1.0, 0.0, 0.8, "unobserved", 0).propensity(sl, cents, ev)
    want = np.where(sl["y_true"] == 1, 0.8, np.where(sl["y_true"] == 0, 0.2, 0.5))
    assert np.allclose(eu, want) and eu_ev.shape == (25,)


def test_estimated_propensity_is_cross_fitted_and_auc():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5))
    W_loc = (rng.random(400) < 1 / (1 + np.exp(-2.5 * X[:, 0]))).astype(int)
    W_rand = rng.integers(0, 2, 400)
    e, e_te = gr.estimate_propensity(X, W_loc, X[:30])
    assert e.shape == (400,) and e_te.shape == (30,)
    assert gr._auc(e, W_loc) > 0.8
    e0, _ = gr.estimate_propensity(X, W_rand, X[:30])
    assert abs(gr._auc(e0, W_rand) - 0.5) < 0.1
    # out of fold: a row's estimate does not come from a model that saw it (differs from the full fit)
    from sklearn.linear_model import LogisticRegression
    full = LogisticRegression(max_iter=1000).fit(X, W_loc).predict_proba(X)[:, 1]
    assert not np.allclose(e, full)
    assert np.allclose(gr.clip_propensity([0.0, 0.5, 1.0]), [0.05, 0.5, 0.95])
    # an arm smaller than the folds: the arm share
    W_tiny = np.zeros(400, int); W_tiny[:3] = 1
    e2, e2_te = gr.estimate_propensity(X, W_tiny, X[:4])
    assert np.allclose(e2, 3 / 400) and np.isnan(gr._auc(e2, W_tiny))


def test_estimated_propensity_of_each_row_comes_from_a_fit_without_its_fold():
    """Out of fold, checked fit by fit (audit of 31 Dec): with the module's folds (PROPENSITY_FOLDS stratified,
    PROPENSITY_SEED), each training row's estimate equals the prediction of a logistic regression fitted on the
    other folds only, never that of a fit that saw the row; every row is held out exactly once; the evaluation
    rows' estimate is that of one fit on every training row."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    rng = np.random.default_rng(3)
    X = rng.normal(size=(250, 4))
    W = (rng.random(250) < 1 / (1 + np.exp(-2.0 * X[:, 0]))).astype(int)
    Xte = rng.normal(size=(15, 4))
    e, e_te = gr.estimate_propensity(X, W, Xte)
    held_out = np.zeros(250, int)
    full = LogisticRegression(max_iter=1000).fit(X, W)
    folds = StratifiedKFold(n_splits=gr.PROPENSITY_FOLDS, shuffle=True, random_state=gr.PROPENSITY_SEED)
    for fit_idx, held in folds.split(X, W):
        held_out[held] += 1
        without = LogisticRegression(max_iter=1000).fit(X[fit_idx], W[fit_idx]).predict_proba(X[held])[:, 1]
        np.testing.assert_allclose(e[held], without, rtol=0, atol=1e-10)
        assert np.abs(e[held] - full.predict_proba(X[held])[:, 1]).max() > 1e-4
    assert (held_out == 1).all()
    np.testing.assert_allclose(e_te, full.predict_proba(Xte)[:, 1], rtol=0, atol=1e-10)


def test_dr_and_x_with_a_constant_propensity_array_are_unchanged(sk_test):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 3)); W = rng.integers(0, 2, 300); Y = rng.integers(0, 2, 300)
    a, _ = gr._fit_predict_dr(X, W, Y, X[:20], sk_test)
    b, _ = gr._fit_predict_dr(X, W, Y, X[:20], sk_test, e=np.full(300, 0.5))
    assert np.allclose(a, b)
    a, _ = gr._fit_predict_x(X, W, Y, X[:20], sk_test)
    b, _ = gr._fit_predict_x(X, W, Y, X[:20], sk_test, e=np.full(20, 0.5))
    assert np.allclose(a, b)
    # a per-patient propensity changes the pseudo-outcome as the formula says
    mu0, mu1, e = np.full(4, 0.3), np.full(4, 0.6), np.array([0.2, 0.5, 0.8, 0.5])
    Wd, Yd = np.array([1, 1, 0, 0]), np.array([1.0, 0.0, 1.0, 0.0])
    phi = gr.dr_pseudo_outcome(Wd, Yd, mu0, mu1, e)
    want = 0.3 + (Wd - e) / (e * (1 - e)) * (Yd - np.where(Wd == 1, mu1, mu0))
    assert np.allclose(phi, want)


@pytest.mark.parametrize("scenario", ["location_bias_040", "location_bias_075", "ideal"])
def test_replica_with_both_propensities(sk_test, scenario):
    labels = _labels(300)
    sl = gr.deficit_slice(labels, 1)
    y = labels["filename"].map(dict(zip(sl["filename"], sl["y_true"]))).to_numpy(float)
    rng = np.random.default_rng(2)
    # latents carry the effect and the centroid that drives the allocation
    Z = np.stack([y + 0.1 * rng.normal(size=300), labels["centroid_x"].to_numpy() / 10.0,
                  rng.normal(size=300)], axis=1)
    sc = dict(gr.HEADLINE_SCENARIOS[scenario])
    kw = dict(n_folds=5, deficits=[1], classifiers=[sk_test], learners=("one", "two", "dr", "x"),
              dr_classifiers=[sk_test], x_classifiers=[sk_test])
    out = {}
    for prop in ("estimated", "simulator"):
        res = gr.evaluate_representation(Z, labels, {1: _fake_pair()}, sc, propensity=prop, **kw)
        assert set(res["learner"]) == {"one", "two", "dr", "x"} and (res["propensity"] == prop).all()
        assert np.isfinite(res["pehe_paper"]).all()
        assert res["share_clipped"].between(0, 1).all()
        out[prop] = res
    # S/T do not use the propensity; the allocation AUC columns are the same under both versions
    # (share_clipped is the version's own)
    st = lambda r: r[r["learner"].isin(["one", "two"])].drop(columns=["propensity", "share_clipped"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(st(out["estimated"]), st(out["simulator"]))
    if scenario == "ideal":
        assert out["simulator"]["alloc_auc_true"].isna().all()                 # constant 0.5
        fixed = gr.evaluate_representation(Z, labels, {1: _fake_pair()}, sc, **kw)
        a = out["simulator"][out["simulator"]["learner"].isin(["dr", "x"])]["pehe_paper"].to_numpy()
        b = fixed[fixed["learner"].isin(["dr", "x"])]["pehe_paper"].to_numpy()
        assert np.allclose(a, b)                                            # simulator = 0.5 = fixed
        assert "propensity" not in fixed.columns                            # default: no new column
    else:
        assert (out["simulator"]["alloc_auc_true"] > 0.6).all()                 # location drives allocation
        assert out["estimated"]["alloc_auc"].mean() > 0.6                   # and the latents carry location
        with pytest.raises(ValueError, match="propensity"):
            gr.evaluate_representation(Z, labels, {1: _fake_pair()}, sc, **kw)
    with pytest.raises(ValueError, match="propensity must be one of"):
        gr.evaluate_representation(Z, labels, {1: _fake_pair()}, sc, propensity="nope", **kw)
