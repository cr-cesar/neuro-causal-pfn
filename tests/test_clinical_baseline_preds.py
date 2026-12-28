"""The clinical baseline's ``collect_preds`` (28 Dec 2026, the external
clinical read): the per-patient predictions of every scored fit, so that a
subset's per-fold value can be read from the same fits.

- Without the list the rows are exactly today's; with it they are the same.
- One prediction per kept evaluation patient, fit and fold; none for a
  skipped fold or a dropped patient.
- The value re-scored from the predictions equals the row's, for every
  learner and feature set.

TabPFN is not needed offline: ``sk_test`` (a small sklearn random forest,
TEST-ONLY) stands in for it through the replica's interfaces."""
import numpy as np
import pandas as pd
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
        n_estimators=30, min_samples_leaf=3, random_state=0))
    gr.register_regressor("sk_test", lambda: RandomForestRegressor(
        n_estimators=30, min_samples_leaf=5, random_state=0))
    return "sk_test"


def _run(sk, learner, preds=None):
    labels, Z, C, miss = _cohort()
    folds = gr.image_folds(len(labels), 5)
    kw = {} if preds is None else {"collect_preds": preds}
    res = cb.evaluate_clinical_baseline(Z, C, labels, {1: _fake_pair()}, SCEN, folds, deficits=[1],
                                        classifier=sk, learner=learner, allow_missing=True, **kw)
    return res, labels, C, folds


@pytest.mark.parametrize("learner", cb.LEARNERS)
def test_rows_are_unchanged_by_collecting(sk_test, learner):
    a, *_ = _run(sk_test, learner)
    preds = []
    b, *_ = _run(sk_test, learner, preds)
    pd.testing.assert_frame_equal(a, b)
    assert len(preds) > 0


@pytest.mark.parametrize("learner", cb.LEARNERS)
def test_predictions_rescore_to_the_rows(sk_test, learner):
    preds = []
    res, labels, C, folds = _run(sk_test, learner, preds)
    P = pd.DataFrame(preds)
    done = res[res["skipped"] == ""]
    assert set(P["learner"]) == {learner} and set(P["features"]) == set(cb.FEATURE_SETS)
    # one prediction per kept evaluation patient, per fit and fold
    for r in done.itertuples():
        g = P[(P["fold"] == r.fold) & (P["features"] == r.features)]
        assert len(g) == r.n_eval and g["filename"].is_unique
        m = gr.score_predictions(g["p1"].to_numpy(float), g["p0"].to_numpy(float), g["y_true"].to_numpy(float))
        assert m["pehe_paper"] == pytest.approx(r.pehe_paper, abs=1e-12)
        assert m["pehe"] == pytest.approx(r.pehe, abs=1e-12)
    # only kept patients (NIHSS recorded), each in its own fold's evaluation side
    kept = set(labels["filename"][cb.keep_mask(C)])
    assert set(P["filename"]) <= kept
    fold_of = {f: k for k, (_tr, te) in enumerate(folds) for f in labels["filename"].iloc[te]}
    assert all(fold_of[f] == k for f, k in zip(P["filename"], P["fold"]))
    # no prediction for a skipped fold
    skipped = set(res.loc[res["skipped"] != "", "fold"])
    assert not (set(P["fold"]) & skipped)
