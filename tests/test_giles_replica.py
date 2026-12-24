"""The Giles virtual-trial replica: labelling, trial simulation, PEHE scale."""
import numpy as np
import pandas as pd
import pytest

from neurocausalpfn.prior import giles_replica as gr


def _fake_pair(shape=(20, 22, 20)):
    arr = np.zeros(shape)
    arr[2:8, 2:8, 2:8] = 1      # subnetwork 1 (larger -> treatment "1")
    arr[12:16, 12:16, 12:16] = 2
    masks = [(arr == 1).astype(int), (arr == 2).astype(int)]
    vols = [int(m.sum()) for m in masks]
    treatments = ["1", "0"] if int(np.argmax(vols)) == 0 else ["0", "1"]
    cents = ([5.0, 14.0], [5.0, 14.0], [5.0, 14.0])
    return gr.RoiPair(masks, vols, treatments, cents)


def _labels(n=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        w1, w0 = rng.random() < 0.45, rng.random() < 0.45
        y = 0.5 if (w1 and w0) else (1.0 if w1 else (0.0 if w0 else np.nan))
        if np.isnan(y):
            w1 = True
            y = 1.0
        rows.append({"filename": f"lesion{i:04d}.nii.gz", "vol": int(rng.integers(50, 500)),
                     "centroid_x": float(rng.uniform(0, 20)),
                     "centroid_y": float(rng.uniform(0, 22)),
                     "centroid_z": float(rng.uniform(0, 20)),
                     "hearing_W1": int(w1), "hearing_W0": int(w0)})
    return pd.DataFrame(rows)


def test_deficit_slice_y_true_encoding():
    df = _labels()
    sl = gr.deficit_slice(df, 1)
    assert set(np.unique(sl["y_true"])) <= {0.0, 0.5, 1.0}
    both = (sl["hearing_W0"] == 1) & (sl["hearing_W1"] == 1)
    assert (sl.loc[both, "y_true"] == 0.5).all()


def test_trial_is_deterministic_per_fold():
    df = gr.deficit_slice(_labels(), 1)
    pair = _fake_pair()
    W1, Y1 = gr.GilesTrial(0.75, 0.25, 0.5, "observed", k=3).simulate(df, pair.centroids)
    W2, Y2 = gr.GilesTrial(0.75, 0.25, 0.5, "observed", k=3).simulate(df, pair.centroids)
    W3, _ = gr.GilesTrial(0.75, 0.25, 0.5, "observed", k=4).simulate(df, pair.centroids)
    assert (W1 == W2).all() and (Y1 == Y2).all()
    assert not (W1 == W3).all()          # a different fold reseeds


def test_random_allocation_and_full_te():
    df = gr.deficit_slice(_labels(200), 1)
    pair = _fake_pair()
    W, Y = gr.GilesTrial(1.0, 0.0, 0.0, "observed", k=0).simulate(df, pair.centroids)
    # TE=1, RE=0: exactly the treated-susceptible respond
    susceptible = ((W == df["y_true"].to_numpy()) | (df["y_true"].to_numpy() == 0.5))
    assert (Y[~susceptible] == 0).all()
    assert Y[susceptible].mean() == 1.0
    assert 0.3 < W.mean() < 0.7          # roughly balanced allocation


def test_score_predictions_scale():
    true = np.array([1.0, 0.0, 0.5, 1.0])
    perfect = gr.score_predictions(np.array([9, -9, 0, 9.0]),
                                   np.array([-9, 9, 0, -9.0]), true)
    poor = gr.score_predictions(np.zeros(4), np.zeros(4), true)
    assert perfect["pehe"] < 0.01 and perfect["prescriptive_balacc"] == 1.0
    assert poor["pehe"] == pytest.approx(np.sqrt(3 * 0.25 / 4), abs=1e-6)


def test_pehe_paper_convention():
    # tau_hat = raw probability difference, tau in {-1, 0, +1}, all patients
    true = np.array([1.0, 0.0, 0.5])          # tau = +1, -1, 0
    p1 = np.array([1.0, 0.0, 0.5])
    p0 = np.array([0.0, 1.0, 0.5])            # tau_hat = +1, -1, 0 (perfect)
    s = gr.score_predictions(p1, p0, true)
    assert s["pehe_paper"] == pytest.approx(0.0, abs=1e-9)
    # an uninformative model (p1 = p0) errs by |tau|: RMSE over {1, 1, 0}
    s0 = gr.score_predictions(np.full(3, 0.5), np.full(3, 0.5), true)
    assert s0["pehe_paper"] == pytest.approx(np.sqrt(2 / 3), abs=1e-9)
    # the sigmoid-compressed code metric cannot reach zero on decidable cases
    assert s["pehe_xor"] > 0.25


def test_callable_representation_refits_per_fold():
    df = _labels(120)
    pair = _fake_pair()
    Zfull = np.random.default_rng(0).normal(size=(120, 4))
    calls = []

    def refit(tr_idx, te_idx):
        calls.append((len(tr_idx), len(te_idx)))
        return Zfull[tr_idx], Zfull[te_idx]

    fixed = gr.evaluate_representation(Zfull, df, {1: pair},
                                       gr.HEADLINE_SCENARIOS["ideal"], n_folds=4,
                                       deficits=[1], classifiers=["logistic_regression"])
    refitted = gr.evaluate_representation(refit, df, {1: pair},
                                          gr.HEADLINE_SCENARIOS["ideal"], n_folds=4,
                                          deficits=[1], classifiers=["logistic_regression"])
    assert len(calls) == 4                      # invoked once per fold
    assert all(tr + te == 120 for tr, te in calls)
    # identity refit must reproduce the fixed-Z path exactly
    np.testing.assert_allclose(fixed["pehe"].to_numpy(),
                               refitted["pehe"].to_numpy(), atol=1e-12)


def test_evaluate_representation_end_to_end():
    df = _labels(120)
    pair = _fake_pair()
    Z = np.hstack([df[["centroid_x", "centroid_y", "centroid_z"]].to_numpy(),
                   df["y_true_hint"].to_numpy()[:, None]]) if "y_true_hint" in df else \
        np.random.default_rng(0).normal(size=(120, 4))
    sims = []
    res = gr.evaluate_representation(Z, df, {1: pair},
                                     gr.HEADLINE_SCENARIOS["ideal"], n_folds=4,
                                     deficits=[1], classifiers=["logistic_regression"],
                                     collect_sims=sims)
    assert len(res) > 0 and np.isfinite(res["pehe"]).all()
    assert len(sims) > 0 and {"filename", "W", "Y", "y_true"} <= set(sims[0])
    agg = gr.headline_aggregate(res)
    assert np.isfinite(agg["pehe_mean"])


def test_headline_fixed_configuration_not_flattered_by_selection():
    df = _labels(120)
    pair = _fake_pair()
    Z = np.random.default_rng(0).normal(size=(120, 4))
    res = gr.evaluate_representation(Z, df, {1: pair},
                                     gr.HEADLINE_SCENARIOS["ideal"], n_folds=4,
                                     deficits=[1])
    agg = gr.headline_aggregate(res)
    # the paper-style headline fixes one classifier x learner globally; letting
    # each deficit pick its own best can only look better (or equal)
    assert agg["pehe_per_deficit_best"] <= agg["pehe_mean"] + 1e-12
    assert agg["classifier"] in {"logistic_regression", "extra_trees"}
    assert agg["learner"] in {"one", "two"}


def test_volume_strata_and_stratified_pehe_paper():
    vols_all = np.arange(1, 101)                       # quartile edges 25.75, 50.5, 75.25
    strata = gr.volume_strata(vols_all, [1, 26, 51, 76, 100])
    assert strata.tolist() == [0, 1, 2, 3, 3]
    true = np.array([1.0, 0.0, 0.5, 1.0])             # tau = +1, -1, 0, +1
    p = np.full(4, 0.5)                                # uninformative: error = |tau|
    s = gr.stratified_pehe_paper(p, p, true, np.array([0, 0, 1, 3]))
    assert s["pehe_paper_vq0"] == pytest.approx(1.0) and s["n_vq0"] == 2
    assert s["pehe_paper_vq1"] == pytest.approx(0.0) and s["n_vq1"] == 1
    assert np.isnan(s["pehe_paper_vq2"]) and s["n_vq2"] == 0
    assert s["pehe_paper_vq3"] == pytest.approx(1.0)


def test_evaluate_representation_reports_volume_equity():
    df = _labels(160)
    pair = _fake_pair()
    Z = np.random.default_rng(1).normal(size=(160, 4))
    res = gr.evaluate_representation(Z, df, {1: pair}, gr.HEADLINE_SCENARIOS["ideal"],
                                     n_folds=4, deficits=[1], classifiers=["logistic_regression"])
    vq = [f"pehe_paper_vq{s}" for s in range(gr.VOLUME_STRATA)]
    assert set(vq) <= set(res.columns)
    counts = res[[f"n_vq{s}" for s in range(gr.VOLUME_STRATA)]].sum(axis=1)
    assert (counts == res["n_test"]).all()            # every tested participant in one stratum
    agg = gr.headline_row(res)
    assert np.isfinite(agg["volume_ratio"]) and agg["volume_ratio"] >= 1.0
    assert all(np.isfinite(agg[f"{c}_mean"]) for c in vq)
    # the headline itself is untouched by the extra columns
    cfg = res[(res["classifier"] == agg["classifier"]) & (res["learner"] == agg["learner"])]
    assert agg["pehe_paper_mean"] == pytest.approx(
        float(cfg.groupby("deficit")["pehe_paper"].mean().mean()))


def test_effect_decomposition_separates_magnitude_from_ranking():
    true = np.array([1.0, 1.0, 0.5, 0.0, 0.0, 0.5])    # tau = +1, +1, 0, -1, -1, 0
    tau = 2 * true - 1
    perfect = gr.effect_decomposition((1 + tau) / 2, (1 - tau) / 2, true)
    assert perfect["tau_slope"] == pytest.approx(1.0) and perfect["mse_between"] == pytest.approx(0.0)
    assert perfect["pehe_paper_rescaled"] == pytest.approx(0.0, abs=1e-12)
    assert (perfect["n_pos"], perfect["n_zero"], perfect["n_neg"]) == (2, 2, 2)
    # right order, half the magnitude: all of the error is between the group means
    half = gr.effect_decomposition(0.5 + tau / 4, 0.5 - tau / 4, true)
    assert half["tau_slope"] == pytest.approx(0.5) and half["tau_hat_pos"] == pytest.approx(0.5)
    assert half["tau_hat_neg"] == pytest.approx(-0.5) and half["mse_within"] == pytest.approx(0.0)
    assert half["rescale_factor"] == pytest.approx(2.0) and half["pehe_paper_rescaled"] == pytest.approx(0.0, abs=1e-12)
    # in general between + within is the squared headline and rescaling never hurts
    rng = np.random.default_rng(0)
    true = rng.choice([0.0, 0.5, 1.0], 200)
    p1, p0 = rng.random(200), rng.random(200)
    d = gr.effect_decomposition(p1, p0, true)
    s = gr.score_predictions(p1, p0, true)
    assert d["mse_between"] + d["mse_within"] == pytest.approx(s["pehe_paper"] ** 2)
    assert d["pehe_paper_rescaled"] <= s["pehe_paper"] + 1e-12
    # one tau value only: no slope, empty groups are nan
    one = gr.effect_decomposition(np.ones(3), np.zeros(3), np.ones(3))
    assert np.isnan(one["tau_slope"]) and np.isnan(one["tau_hat_neg"]) and one["n_neg"] == 0


def test_evaluate_representation_reports_the_effect_decomposition():
    df = _labels(120)
    Z = np.random.default_rng(2).normal(size=(120, 4))
    res = gr.evaluate_representation(Z, df, {1: _fake_pair()}, gr.HEADLINE_SCENARIOS["ideal"],
                                     n_folds=4, deficits=[1], classifiers=["logistic_regression"])
    assert {"tau_slope", "tau_hat_pos", "mse_between", "pehe_paper_rescaled"} <= set(res.columns)
    np.testing.assert_allclose(res["mse_between"] + res["mse_within"], res["pehe_paper"] ** 2)
    assert (res[["n_pos", "n_zero", "n_neg"]].sum(axis=1) == res["n_test"]).all()


def test_isotonic_pehe_recovers_a_monotone_distortion_but_not_a_shuffle():
    rng = np.random.default_rng(3)
    true = rng.choice([0.0, 0.5, 1.0], 600, p=[0.2, 0.6, 0.2]); tau = 2 * true - 1
    # right order, wrong shape: zeros at 0.1, +1 at 0.4, -1 at -0.2 (plus small noise)
    tau_hat = np.where(tau > 0, 0.4, np.where(tau < 0, -0.2, 0.1)) + 0.02 * rng.normal(size=600)
    d = gr.effect_decomposition((1 + tau_hat) / 2, (1 - tau_hat) / 2, true)
    assert d["pehe_paper_rescaled"] > 0.3            # one factor cannot fix an asymmetric shape
    assert d["pehe_paper_isotonic"] < 0.1             # a monotone map can
    # the same values with the groups shuffled: ranking is gone and isotonic cannot recover it
    bad = rng.permutation(tau_hat)
    d2 = gr.effect_decomposition((1 + bad) / 2, (1 - bad) / 2, true)
    assert d2["pehe_paper_isotonic"] > 0.6
    assert np.isnan(gr.isotonic_pehe(np.zeros(6), np.ones(6)))


def test_collect_preds_reproduces_every_row_and_scores_a_subset():
    """Per-image predictions: each row's pehe_paper is recomputed exactly from
    the records, the records cover each scored image once per cell, and the
    collection changes nothing in the results."""
    df = _labels(120)
    pair = _fake_pair()
    Z = np.random.default_rng(0).normal(size=(120, 4))
    kw = dict(n_folds=4, deficits=[1], classifiers=["logistic_regression"], learners=("one", "two"))
    preds = []
    res = gr.evaluate_representation(Z, df, {1: pair}, gr.HEADLINE_SCENARIOS["ideal"],
                                     collect_preds=preds, **kw)
    ref = gr.evaluate_representation(Z, df, {1: pair}, gr.HEADLINE_SCENARIOS["ideal"], **kw)
    pd.testing.assert_frame_equal(res, ref)
    P = pd.DataFrame(preds)
    assert {"filename", "deficit", "fold", "classifier", "learner", "analysis",
            "y_true", "p1", "p0", "tau_hat"} <= set(P.columns)
    assert len(P) == int(res["n_test"].sum())
    assert not P.duplicated(["filename", "deficit", "classifier", "learner"]).any()
    for _, r in res.iterrows():
        cell = P[(P.deficit == r.deficit) & (P.fold == r.fold) & (P.classifier == r.classifier)
                 & (P.learner == r.learner)]
        s = gr.score_predictions(cell.p1.to_numpy(), cell.p0.to_numpy(), cell.y_true.to_numpy())
        assert s["pehe_paper"] == pytest.approx(r.pehe_paper, abs=1e-12)
        assert np.allclose(cell.tau_hat, cell.p1 - cell.p0)


# --------------------------------------------------------------------------- #
# Monte Carlo redraws (Phase 1b design, Section 8.5)
# --------------------------------------------------------------------------- #
def test_redraw_zero_is_the_original_trial_and_redraws_differ():
    df = gr.deficit_slice(_labels(200), 1)
    pair = _fake_pair()
    for bias in (0.0, 0.5):
        W0, Y0 = gr.GilesTrial(1.0, 0.0, bias, "observed", k=2).simulate(df, pair.centroids)
        Wr0, Yr0 = gr.GilesTrial(1.0, 0.0, bias, "observed", k=2, redraw=0).simulate(df, pair.centroids)
        assert (W0 == Wr0).all() and (Y0 == Yr0).all()
        W1, _ = gr.GilesTrial(1.0, 0.0, bias, "observed", k=2, redraw=1).simulate(df, pair.centroids)
        W1b, _ = gr.GilesTrial(1.0, 0.0, bias, "observed", k=2, redraw=1).simulate(df, pair.centroids)
        W2, _ = gr.GilesTrial(1.0, 0.0, bias, "observed", k=2, redraw=2).simulate(df, pair.centroids)
        assert (W1 == W1b).all()                      # a redraw is reproducible
        assert not (W1 == W0).all() and not (W1 == W2).all()
    with pytest.raises(ValueError):
        gr.GilesTrial(1.0, 0.0, 0.0, "observed", k=0, redraw=-1)


def test_redraw_seed_streams_never_meet():
    """A trial uses at most n + 2 seeds; folds and redraws start far apart."""
    df = gr.deficit_slice(_labels(300), 1)
    pair = _fake_pair()
    t = gr.GilesTrial(0.75, 0.25, 0.75, "observed", k=9, redraw=3)
    start = t.seed
    t.simulate(df, pair.centroids)
    assert start == 9 * 10000 + 3 * gr.REDRAW_SEED_STRIDE
    assert t.seed - start <= len(df) + 2 < 10000


def test_redraw_rows_are_without_replacement_and_representation_free():
    rows = gr.redraw_rows(100, 0.5, k=1, deficit=3, redraw=1)
    assert len(rows) == 50 and len(set(rows)) == 50 and (np.diff(rows) > 0).all()
    assert (rows == gr.redraw_rows(100, 0.5, k=1, deficit=3, redraw=1)).all()
    assert not (rows == gr.redraw_rows(100, 0.5, k=1, deficit=3, redraw=2)).all()
    assert not (rows == gr.redraw_rows(100, 0.5, k=1, deficit=4, redraw=1)).all()
    assert (gr.redraw_rows(37, 1.0, k=0, deficit=1, redraw=2) == np.arange(37)).all()
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            gr.redraw_rows(10, bad, k=0, deficit=1, redraw=1)


def test_evaluate_representation_defaults_unchanged_by_the_redraw_arguments():
    df = _labels(120)
    pair = _fake_pair()
    Z = np.random.default_rng(1).normal(size=(120, 4))
    kw = dict(n_folds=4, deficits=[1], classifiers=["logistic_regression"], learners=("one",))
    ref = gr.evaluate_representation(Z, df, {1: pair}, gr.HEADLINE_SCENARIOS["ideal"], **kw)
    same = gr.evaluate_representation(Z, df, {1: pair}, gr.HEADLINE_SCENARIOS["ideal"],
                                      redraw=0, redraw_subset=1.0, **kw)
    pd.testing.assert_frame_equal(ref, same)
    assert "redraw" not in ref.columns


def test_evaluate_representation_redraw_and_subset():
    """A redraw scores the same trials with a new allocation; the subset enrols
    round(f * n) training patients, the same ones for every representation;
    the test side is untouched."""
    df = _labels(160)
    pair = _fake_pair()
    rng = np.random.default_rng(2)
    Za, Zb = rng.normal(size=(160, 4)), rng.normal(size=(160, 6))
    kw = dict(n_folds=4, deficits=[1], classifiers=["logistic_regression"], learners=("one",))
    sc = gr.HEADLINE_SCENARIOS["ideal"]
    ref = gr.evaluate_representation(Za, df, {1: pair}, sc, **kw)
    r1 = gr.evaluate_representation(Za, df, {1: pair}, sc, redraw=1, **kw)
    assert list(r1["fold"]) == list(ref["fold"])
    assert (r1["n_train"] == ref["n_train"]).all() and (r1["n_test"] == ref["n_test"]).all()
    assert (r1["redraw"] == 1).all() and (r1["redraw_subset"] == 1.0).all()
    assert not np.allclose(r1["pehe"], ref["pehe"])
    sims_a, sims_b = [], []
    sa = gr.evaluate_representation(Za, df, {1: pair}, sc, redraw=2, redraw_subset=0.6,
                                    collect_sims=sims_a, **kw)
    gr.evaluate_representation(Zb, df, {1: pair}, sc, redraw=2, redraw_subset=0.6,
                               collect_sims=sims_b, **kw)
    assert (sa["n_train"] == (0.6 * ref["n_train"]).round().astype(int)).all()
    assert (sa["n_test"] == ref["n_test"]).all()
    A, B = pd.DataFrame(sims_a), pd.DataFrame(sims_b)
    pd.testing.assert_frame_equal(A, B)              # same patients and allocation for both
    assert not A.duplicated(["filename", "fold"]).any()
    with pytest.raises(ValueError):
        gr.evaluate_representation(Za, df, {1: pair}, sc, redraw_subset=0.0, **kw)
