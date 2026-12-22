"""Clinical baseline with the DR-learner (César, 19 Dec 2026): the three fits
are also scored with the secondary DR-learner, on the same kept patients as
the S- and T-learners, through the replica's own ``_fit_predict_dr``.

TabPFN is not needed offline: ``sk_test`` is a small sklearn random forest
registered through the replica's classifier and regressor interfaces.
TEST-ONLY: it stands in for TabPFN here and is never used by the real scoring."""
import numpy as np
import pytest

from neurocausalpfn.prior import clinical_baseline as cb
from neurocausalpfn.prior import giles_replica as gr
from tests.test_clinical_baseline import SCEN, _cohort
from tests.test_giles_replica import _fake_pair


@pytest.fixture
def sk_test(monkeypatch):
    """TEST-ONLY stand-ins for TabPFN (classifier and regressor of one name)."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    monkeypatch.setattr(gr, "CLASSIFIERS", {})
    monkeypatch.setattr(gr, "REGRESSORS", {})
    gr.register_classifier("sk_test", lambda: RandomForestClassifier(
        n_estimators=40, min_samples_leaf=3, random_state=0))
    gr.register_regressor("sk_test", lambda: RandomForestRegressor(
        n_estimators=40, min_samples_leaf=5, random_state=0))
    return "sk_test"


def _run(sk, learner, **kw):
    labels, Z, C, _ = _cohort()
    folds = gr.image_folds(len(labels), 5)
    res = cb.evaluate_clinical_baseline(Z, C, labels, {1: _fake_pair()}, SCEN, folds, deficits=[1],
                                        classifier=sk, learner=learner, allow_missing=True, **kw)
    return res, (labels, Z, C, folds)


def test_learners_listed():
    assert cb.LEARNERS == ("one", "two", "dr")


def test_dr_scores_the_three_fits_on_the_s_learners_patients(sk_test):
    s, _ = _run(sk_test, "one")
    d, _ = _run(sk_test, "dr")
    ds, dd = s[s["skipped"] == ""], d[d["skipped"] == ""]
    assert set(dd["features"]) == set(cb.FEATURE_SETS)
    assert set(dd["learner"]) == {"dr"} and set(dd["learner_analysis"]) == {"secondary"}
    assert set(ds["learner_analysis"]) == {"primary"}
    assert set(dd["dr_folds"]) == {5} and set(dd["dr_seed"]) == {0}
    # same trials, same kept patients, same counts as the S-learner
    key = ["fold", "features"]
    a, b = ds.set_index(key).sort_index(), dd.set_index(key).sort_index()
    for col in ("subset_md5", "n_train", "n_eval", "n_arm1_train", "n_arm0_train", "d_in"):
        assert (a[col] == b[col]).all(), col
    assert np.isfinite(dd["pehe_paper"]).all()
    # per-trial summary and paired comparisons work on DR rows as on S rows
    t = cb.per_trial(d, "receptor")
    assert np.isfinite(t[[f"pehe_paper_{w}" for w in cb.FEATURE_SETS]].to_numpy()).all()


def test_dr_rows_are_the_replicas_dr_learner(sk_test):
    """Fold 0, clinical features: the row equals ``_fit_predict_dr`` refitted on
    the kept subset with the primary trial's W and Y."""
    d, (labels, Z, C, folds) = _run(sk_test, "dr", dr_folds=3, dr_seed=7)
    row = d[(d["fold"] == 0) & (d["features"] == "clinical")].iloc[0]
    tr, te = folds[0]
    df_tr, df_te = labels.iloc[tr], labels.iloc[te]
    sl_tr = gr.deficit_slice(df_tr.reset_index(drop=True), 1)
    sl_te = gr.deficit_slice(df_te.reset_index(drop=True), 1)
    trial = gr.GilesTrial(SCEN["TE"], SCEN["RE"], SCEN["BIAS"], SCEN["BIASTYPE"], 0)
    W, Y = trial.simulate(sl_tr, _fake_pair().centroids)
    name = gr.DEFICIT_NAMES[0]
    m_tr = ((df_tr[f"{name}_W0"] == 1) | (df_tr[f"{name}_W1"] == 1)).to_numpy()
    m_te = ((df_te[f"{name}_W0"] == 1) | (df_te[f"{name}_W1"] == 1)).to_numpy()
    ok = cb.keep_mask(C)
    k_tr, k_te = ok[np.asarray(tr)[m_tr]], ok[np.asarray(te)[m_te]]
    Ctr, Cte = C[np.asarray(tr)[m_tr]][k_tr], C[np.asarray(te)[m_te]][k_te]
    p1, p0 = gr._fit_predict_dr(Ctr, W[k_tr], Y[k_tr], Cte, sk_test, 3, 7)
    want = gr.score_predictions(p1, p0, sl_te["y_true"].to_numpy()[k_te])
    assert row["pehe_paper"] == pytest.approx(want["pehe_paper"])
    assert row["dr_folds"] == 3 and row["dr_seed"] == 7


def test_dr_refused_without_regressor_with_bias_and_unknown_learner(sk_test, monkeypatch):
    with pytest.raises(ValueError, match="learner must be one of"):
        _run(sk_test, "x")
    with pytest.raises(ValueError, match="propensity 0.5"):
        labels, Z, C, _ = _cohort()
        cb.evaluate_clinical_baseline(Z, C, labels, {1: _fake_pair()}, {**SCEN, "BIAS": 0.5},
                                      gr.image_folds(len(labels), 5), deficits=[1],
                                      classifier=sk_test, learner="dr", allow_missing=True)
    monkeypatch.setattr(gr, "REGRESSORS", {})
    with pytest.raises(ValueError, match="needs a regressor"):
        _run(sk_test, "dr")
