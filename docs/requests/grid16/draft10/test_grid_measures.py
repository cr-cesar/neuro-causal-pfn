"""Tests of grid_measures.py on synthetic arrays only."""
import math

import numpy as np
import pandas as pd
import pytest

import grid_measures as gm


def _rows(pehes, cell="c", est="M-e", n=10, n_train=20, rep=-1, seed=-1):
    """Cell rows with a chosen PEHE per (split, network, fold): tau = 0, tau_hat = pehe (constant)."""
    out = []
    for (s, k, f), p in pehes.items():
        r = gm.cell_row(np.zeros(n), np.full(n, p))
        out.append(dict(cell=cell, estimator=est, split=s, network=k, pseudo_fold=f, replicate=rep, seed=seed,
                        n_train_enrolled=n_train, **r))
    return out


def test_pehe_is_aggregated_as_b13_oracle():
    pe = {("receptor", "a", 0): 0.1, ("receptor", "a", 1): 0.3, ("receptor", "b", 0): 0.5,
          ("genetics", "a", 0): 0.2}
    tr = gm.trial_table(_rows(pe))
    got = tr.set_index(["split", "network"]).pehe
    assert np.isclose(got[("receptor", "a")], 0.2)          # mean over pseudo-folds, not pooled RMSE
    po = gm.pooled(tr).iloc[0]
    assert np.isclose(po.receptor, (0.2 + 0.5) / 2) and np.isclose(po.genetics, 0.2)
    assert np.isclose(po.pooled, ((0.2 + 0.5) / 2 + 0.2) / 2)


def test_cells_with_few_training_rows_are_dropped_and_small_trials_blanked():
    rows = _rows({("receptor", "a", 0): 0.1}, n_train=14) + _rows({("receptor", "a", 1): 0.3}, n_train=15)
    tr = gm.trial_table(rows)
    assert np.isclose(tr.pehe.iloc[0], 0.3) and tr.folds.iloc[0] == 1
    tr2 = gm.trial_table(_rows({("receptor", "a", 0): 0.1}, n=4))
    assert np.isnan(tr2.pehe.iloc[0])
    assert gm.small(4) == "<5" and gm.small(5) == 5 and gm.small(0) == 0


def test_replicates_are_averaged_after_folds_and_give_the_mc_se():
    rows = []
    for r, p in enumerate([0.2, 0.3, 0.4]):
        rows += _rows({("receptor", "a", 0): p, ("receptor", "a", 1): p}, rep=r, est="M-f1")
    tr = gm.trial_table(rows).iloc[0]
    assert np.isclose(tr.pehe, 0.3) and tr.replicates == 3
    assert np.isclose(tr.mc_sd, 0.1) and np.isclose(tr.mc_se, 0.1 / math.sqrt(3))


def test_ladder_measures():
    rows = []
    for est, p in (("M-a", 0.1), ("M-e", 0.3), ("M-f1", 0.5), ("M-b", 0.2), ("M-0", 0.8)):
        rows += _rows({("receptor", "a", 0): p}, est=est)
    lad = gm.ladder_table(gm.trial_table(rows)).iloc[0]
    assert np.isclose(lad.L, (0.3 - 0.1) / 0.8)
    assert np.isclose(lad.cost_f_minus_e, (0.5 - 0.3) / 0.8)
    assert np.isclose(lad.cost_b_minus_a, (0.2 - 0.1) / 0.8)
    assert np.isclose(lad.bound, math.sqrt(0.5 ** 2 - 0.3 ** 2))


def test_bound_is_zero_when_f_beats_e():
    rows = []
    for est, p in (("M-a", 0.1), ("M-e", 0.4), ("M-f1", 0.3), ("M-0", 0.8)):
        rows += _rows({("receptor", "a", 0): p}, est=est)
    assert gm.ladder_table(gm.trial_table(rows)).bound.iloc[0] == 0


def test_m0_pehe_is_the_cell_scale():
    tau = np.array([1, -1, 0, 0.5])
    r = gm.cell_row(tau, np.zeros(4))
    assert np.isclose(r["pehe"], math.sqrt((tau ** 2).mean())) and np.isclose(r["pehe"], r["pehe0"])


def test_band_share():
    tau = np.ones(6)
    th = np.array([0, 0, 1, 1, 1, 0.5])
    band = np.array([0, 0, 1, 1, 4, 4])
    r = gm.cell_row(tau, th, band)
    row = dict(cell="c", estimator="M-e", split="receptor", network="a", pseudo_fold=0, replicate=-1, seed=-1,
               n_train_enrolled=20, **r)
    tr = gm.trial_table([row]).iloc[0]
    assert np.isclose(tr.share_band0, 2 / 2.25) and np.isclose(tr.share_band4, 0.25 / 2.25)
    assert np.isclose(sum(tr[f"share_band{b}"] for b in range(5)), 1)
    d = gm.rel_distance([0.05, 0.10], [0.0, 0.049], 0.05, 0.05)
    assert np.allclose(d, [0.0, 0.02])
    assert list(gm.band_index([0.0, 0.25, 0.6, 1.5, 9.0, np.nan])) == [0, 1, 2, 3, 4, -1]


def test_regret_and_ties():
    tau = np.tile([1.0, -1.0, 0.5, 0.0], 2)                  # 8 rows: a trial under 5 would be blanked
    th = np.tile([-0.2, -0.3, 0.0, 0.7], 2)                  # wrong side, right side, tie, tau 0
    r = gm.cell_row(tau, th)
    assert np.isclose(r["regret_wrong"], 2.0) and np.isclose(r["regret_tie"], 1.0)
    row = dict(cell="c", estimator="x", split="receptor", network="a", pseudo_fold=0, replicate=-1, seed=-1,
               n_train_enrolled=20, **r)
    tr = gm.trial_table([row]).iloc[0]
    assert np.isclose(tr.regret, (1.0 + 0.25) / 4) and np.isclose(tr.regret_rel, 1.25 / 2.5)
    assert np.isclose(tr.invented, 0.7) and np.isclose(tr.wrong_side_all, 1 / 3)


def test_calibration_slope_and_offset():
    rng = np.random.default_rng(0)
    tau = rng.normal(size=200)
    for th, slope in ((tau, 1.0), (2 * tau, 0.5)):
        rows = []
        for f in range(2):                                    # two pseudo-folds pooled within the trial
            sl = slice(100 * f, 100 * (f + 1))
            rows.append(dict(cell="c", estimator="x", split="receptor", network="a", pseudo_fold=f, replicate=-1,
                             seed=-1, n_train_enrolled=20, **gm.cell_row(tau[sl], th[sl])))
        tr = gm.trial_table(rows).iloc[0]
        assert np.isclose(tr.calib_slope, slope)
        assert np.isclose(tr.calib_offset, tau.mean() - th.mean())


def test_paired_t_matches_the_formula():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=16), rng.normal(size=16)
    r = gm.paired_t(x, y)
    d = x - y
    half = 2.131449545559323 * d.std(ddof=1) / 4
    assert np.isclose(r["mean"], d.mean()) and np.isclose(r["hi"] - r["mean"], half) and r["n"] == 16


def test_deficit_values_average_the_two_splits():
    t = pd.DataFrame(dict(cell="c", split=["receptor", "genetics", "receptor"], network=["a", "a", "b"],
                          L=[0.2, 0.4, 0.3]))
    d = gm.deficit_values(t, "L").set_index("network").L
    assert np.isclose(d["a"], 0.3) and np.isnan(d["b"])


def test_replicate_rule():
    assert gm.reset_replicates(0.017) == 5                  # section 2.4's own figure
    assert gm.reset_replicates(0.001) == 3 and gm.reset_replicates(0.1) == 10
    assert gm.reset_replicates(0.0015 * math.sqrt(32) * 2) == 4


def test_sigma_hat_from_replicates():
    rows = []
    for net, ps in (("a", [0.2, 0.4]), ("b", [0.3, 0.3])):
        for r, p in enumerate(ps):
            rows += _rows({("receptor", net, 0): p}, rep=r, est="M-f1", cell="H-S0-T5-bin")
    tr = gm.trial_table(rows)
    assert np.isclose(gm.sigma_hat(tr), math.sqrt((0.02 + 0.0) / 2))


def test_anchor_gate():
    ok, _ = gm.anchor_gate({"M-a": 0.00958, "M-e": 0.24131, "M-f1": 0.26934, "M-f2": 0.27876})
    assert ok
    ok, rows = gm.anchor_gate({"M-a": 0.0096, "M-e": 0.2414, "M-f1": 0.2693, "M-f2": 0.2788})
    assert not ok and [r["equal"] for r in rows] == [True, False, True, True]
    assert not gm.anchor_gate({"M-a": 0.0096})[0]


def test_anchor_gate_accepts_m_a_within_the_decided_spread():
    # draft 8's step 0 on siena (30 Nov): M-a 0.009544, the other three equal to run 1
    ok, rows = gm.anchor_gate({"M-a": 0.009544, "M-e": 0.24131, "M-f1": 0.26934, "M-f2": 0.27876})
    assert ok and rows[0]["passed_by_decision"] and rows[0]["gap"] == -0.000102
    assert "rev 299" in rows[0]["accepted_by"]
    assert not gm.anchor_gate({"M-a": 0.00930, "M-e": 0.24131, "M-f1": 0.26934, "M-f2": 0.27876})[0]
    # the tolerance is for M-a only
    assert not gm.anchor_gate({"M-a": 0.009544, "M-e": 0.2414, "M-f1": 0.26934, "M-f2": 0.27876})[0]
    # without the decision draft 8's rule holds
    assert not gm.anchor_gate({"M-a": 0.009544, "M-e": 0.24131, "M-f1": 0.26934, "M-f2": 0.27876}, accepted={})[0]


def test_non_finite_estimates_are_refused():
    with pytest.raises(ValueError):
        gm.cell_row(np.zeros(3), np.array([0.0, np.nan, 0.0]))


def test_band_share_is_missing_not_zero_without_bands():
    rows = [dict(cell="V-S0-bin", estimator="M-e", split="receptor", network="a", pseudo_fold=f, replicate=-1,
                 seed=-1, n_train_enrolled=20, **gm.cell_row(np.ones(6), np.zeros(6))) for f in range(2)]
    band_row = dict(cell="H-S0-T5-bin", estimator="M-e", split="receptor", network="a", pseudo_fold=0, replicate=-1,
                    seed=-1, n_train_enrolled=20, **gm.cell_row(np.ones(6), np.zeros(6), np.zeros(6, int)))
    tr = gm.trial_table(rows + [band_row]).set_index("cell")
    assert np.isnan(tr.loc["V-S0-bin", "share_band0"]) and np.isclose(tr.loc["H-S0-T5-bin", "share_band0"], 1.0)


def test_paired_contrasts_align_on_deficit_names():
    nets = [f"n{i}" for i in range(16)]
    a = pd.DataFrame(dict(cell="x", network=nets, value=np.arange(16.0)))
    b = pd.DataFrame(dict(cell="y", network=nets[1:], value=np.arange(1, 16.0)))      # n0 missing in y
    va = gm.deficit_vector(pd.concat([a, b]), nets, cell="x")
    vb = gm.deficit_vector(pd.concat([a, b]), nets, cell="y")
    r = gm.paired_t(va, vb)
    assert r["n"] == 15 and np.isclose(r["mean"], 0.0)          # paired by name: every pair equal
    with pytest.raises(ValueError):
        gm.paired_t(va, vb.drop("n3"))
