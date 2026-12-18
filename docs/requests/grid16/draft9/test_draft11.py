"""Draft 11: rule C as Cesar decided it (18 Dec 2026, 20:17 London), one test per decision, and decomposition.py.
Synthetic arrays only; no file of the grid's data is read."""
import numpy as np
import pandas as pd
import pytest

import coverage_score_rule as csr
import decomposition as dc
import grid_measures as gm
import grid_run as gr
import rule_grid as rg
import test_grid_run as tg


def _inp():
    """Listing rows outside the validation set too (other folds' test images, coverage only), as on the grid."""
    inp, _ = tg._with_test_images(n_val=330, n_test=120, seed=5)
    return inp


@pytest.fixture(scope="module")
def calibrated():
    inp = _inp()
    inp.rule_c = gr.calibrate_rule_c(inp, rg.RULE_C)
    return inp


# ---------------------------------------------------------------- the spec
def test_rule_c_is_the_decided_spec():
    s = rg.RULE_C
    assert s is not None and not rg.rule_c_open()
    assert (s.scale_pool, s.target_scope, s.target_rows, s.discrete_scale, s.on_cap, s.m_a_inputs) == (
        "trial_validation", "pehe0", "trial_validation", "own_match", "cap", "continuous")
    assert s.read is rg.read_own_network and s.disc_frac is rg.frac_step_share
    assert set(rg.RULE_C_ANSWERS) == {"Q1", "Q2", "Q3", "Q4", "Q5"} and len(rg.RULE_C_QUESTIONS) == 5
    assert "degenerate" in rg.RULE_C_AMENDMENT and "Amendment" in rg.RULE_C_AMENDMENT
    rec = s.record()
    assert rec["name"].startswith("Cesar, 18 Dec 2026") and len(rec["read_md5"]) == len(rec["disc_frac_md5"]) == 32
    assert [c.name for c in rg.cells_from_names(["C-graded-bin", "C-graded-cont", "C-discrete-bin"])] == [
        "C-graded-bin", "C-graded-cont", "C-discrete-bin"]
    assert gr._rule_c_spec() is s


# ---------------------------------------------------------------- decision 1: the trial's own network, fixed weights
def test_decision1_own_network_halves_fixed_weights():
    rng = np.random.default_rng(0)
    cov = rng.uniform(0, 0.2, (50, 8))
    vols = np.array([100, 300, 200, 200, 50, 950, 10, 20])
    d, sa, sb = rg.read_own_network(cov, vols, 2, 5)
    assert np.array_equal(sa, cov[:, 2]) and np.array_equal(sb, cov[:, 5])
    assert np.allclose(d, (cov[:, 2] * 200 + cov[:, 5] * 950) / 1150)              # the whole network's coverage
    assert np.all((d >= np.minimum(sa, sb) - 1e-15) & (d <= np.maximum(sa, sb) + 1e-15))
    d2, sa2, sb2 = rg.read_own_network(cov, vols, 2, 5)                             # no random draw
    assert np.array_equal(d, d2) and np.array_equal(sa, sa2) and np.array_equal(sb, sb2)
    ds, sas, sbs = rg.read_own_network(cov, vols, 5, 2)                             # halves swap with the arms
    assert np.allclose(ds, d) and np.array_equal(sas, sb) and np.array_equal(sbs, sa)
    other = cov.copy()
    other[:, [0, 1, 3, 4, 6, 7]] = 0.9                                              # other networks are not read
    assert all(np.array_equal(x, y) for x, y in zip(rg.read_own_network(other, vols, 2, 5), (d, sa, sb)))


# ---------------------------------------------------------------- decision 2: the scaling pool
def test_decision2_scaling_from_enrolled_validation_images_only(calibrated):
    inp = calibrated
    is_val = np.zeros(inp.n_images, bool)
    is_val[inp.val_idx] = True
    assert (~is_val).sum() == 120
    for i, (s, k, j1, j0) in enumerate(inp.trials):
        cal = inp.rule_c["trials"][f"{s}|{k}"]
        pool = np.flatnonzero(inp.trial_rows(i) & is_val)
        d, sa, sb = rg.read_own_network(inp.cov[pool], inp.vols, j1, j0)
        assert (cal["scale_d"], cal["scale_sa"], cal["scale_sb"]) == (
            csr.pool_scale(d), csr.pool_scale(sa), csr.pool_scale(sb))
        assert cal["pool_n"] == len(pool)
    # a non-validation (test-fold) image cannot move a scale
    inp2 = _inp()
    inp2.cov[~is_val] = 1.0
    rec2 = gr.calibrate_rule_c(inp2, rg.RULE_C)
    for key, cal in inp.rule_c["trials"].items():
        assert all(rec2["trials"][key][k] == cal[k] for k in ("scale_d", "scale_sa", "scale_sb", "thr_a", "thr_b",
                                                             "frac_a", "frac_b"))


# ---------------------------------------------------------------- decision 3: one scale, the no-effect spread, cap kept
def test_decision3_one_scale_matched_to_reference_spread_cap_and_shortfall(calibrated):
    inp = calibrated
    rec = inp.rule_c
    step_m0 = gr._pooled_over_splits(inp, {i: gr._fold_pehe0(inp, i, gr.trial_truth(
        inp, i, rg.CELL_BY_NAME["H-S0-T5-bin"])[0]) for i in range(len(inp.trials))})
    for form in rg.C_FORMS:
        cals = list(rec["trials"].values())
        assert len({c[f"factor_{form}"] for c in cals}) == 1                      # one c for all trials
        m = rec["summary"]["match"][form]
        assert np.isclose(m["target_rms"], step_m0)                              # the reference cell's no-effect error
        assert m["factor"] <= csr.headroom_factor() + 1e-15                     # the cap is kept
        reached = gr._pooled_over_splits(inp, {i: gr._fold_pehe0(inp, i, gr.trial_truth(
            inp, i, rg.CELL_BY_NAME[f"C-{form}-bin"])[0]) for i in range(len(inp.trials))})
        assert np.isclose(reached, m["achieved_rms"])                            # what the C cell's M-0 will show
        if m["trials_capped"]:
            assert m["factor"] == csr.headroom_factor() and m["shortfall"] > 0
        else:
            assert np.isclose(m["shortfall"], 0.0, atol=1e-12)
    # the discrete form gets its own match
    assert rec["summary"]["match"]["graded"]["factor"] != rec["summary"]["match"]["discrete"]["factor"] or \
        rec["summary"]["match"]["graded"]["trials_capped"]
    assert rec["summary"]["capped"] == sorted(rec["summary"]["capped"])


def test_decision3_the_match_never_reads_an_estimator():
    """The calibration reads coverage only: it runs with no estimator and no latents at all."""
    inp = _inp()
    inp.e1 = inp.nmf = None
    rec = gr.calibrate_rule_c(inp, rg.RULE_C)
    assert rec["summary"]["trials"] == len(inp.trials)


# ---------------------------------------------------------------- decision 4: the discrete form
def test_decision4_fraction_per_arm_is_the_step_share_on_validation_images(calibrated):
    inp = calibrated
    is_val = np.zeros(inp.n_images, bool)
    is_val[inp.val_idx] = True
    for i, (s, k, j1, j0) in enumerate(inp.trials):
        cal = inp.rule_c["trials"][f"{s}|{k}"]
        r = inp.trial_rows(i) & is_val
        fa = rg.step_hits(inp.cov[r, j1], inp.vols[j1], 0.05).mean()
        fb = rg.step_hits(inp.cov[r, j0], inp.vols[j0], 0.05).mean()
        assert (cal["frac_a"], cal["frac_b"]) == (fa, fb)
        assert 0 < fa < 1 and 0 < fb < 1                                         # not degenerate (the sentence gave 1)
        assert fa + fb >= 1.0 - 1e-12                                             # every enrolled lesion has a half > 5 %
        d, sa, sb = rg.read_own_network(inp.cov[r], inp.vols, j1, j0)
        SA, SB = csr.scaled(sa, cal["scale_sa"]), csr.scaled(sb, cal["scale_sb"])
        assert cal["thr_a"] == np.quantile(SA, 1 - fa) and cal["thr_b"] == np.quantile(SB, 1 - fb)   # (1 - frac)
        assert np.isclose(cal["susceptible_a"], csr.binarise(SA, cal["thr_a"]).mean())
        assert abs(cal["susceptible_a"] - fa) <= 2.0 / r.sum() + 1e-12 or SA[SA > cal["thr_a"]].size < fa * r.sum()
    tau, p1, p0, X = gr.trial_truth(inp, 0, rg.CELL_BY_NAME["C-discrete-bin"])
    idx = np.flatnonzero(inp.trial_rows(0))
    t = tau[idx]
    cal = next(iter(inp.rule_c["trials"].values()))
    D = X[idx, 0]
    assert np.allclose(np.abs(t[t != 0]), cal["factor_discrete"] * csr.BETA * D[t != 0])   # 0 or +-c beta D


def test_decision4_a_half_no_image_covers_makes_no_one_susceptible():
    inp = _inp()
    s, k, j1, j0 = inp.trials[0]
    inp.cov[:, j0] = 0.001                                                       # half B never above 5 %
    inp._enrol = {}
    rec = gr.calibrate_rule_c(inp, rg.RULE_C)
    cal = rec["trials"][f"{s}|{k}"]
    assert cal["frac_b"] == 0.0 and cal["thr_b"] == float("inf") and cal["susceptible_b"] == 0.0
    assert cal["frac_a"] == 1.0                                                  # enrolment then needs half A


# ---------------------------------------------------------------- decision 5: the truth-fed fit's inputs
def test_decision5_truth_fed_fit_receives_the_continuous_scaled_scores(calibrated):
    inp = calibrated
    s, k, j1, j0 = inp.trials[1]
    cal = inp.rule_c["trials"][f"{s}|{k}"]
    idx = np.flatnonzero(inp.trial_rows(1))
    d, sa, sb = rg.read_own_network(inp.cov[idx], inp.vols, j1, j0)
    cont = np.column_stack([csr.scaled(d, cal["scale_d"]), csr.scaled(sa, cal["scale_sa"]),
                            csr.scaled(sb, cal["scale_sb"])])
    for form in rg.C_FORMS:
        X = gr.trial_truth(inp, 1, rg.CELL_BY_NAME[f"C-{form}-bin"])[3]
        assert np.array_equal(X[idx], cont)                                      # continuous, in the discrete form too
    assert len(np.unique(X[idx][:, 1])) > 2


def test_c_cells_run_with_rung_e_beside_the_others(calibrated):
    """Addition 1: the latent fit (M-e) runs in the C cells beside M-a, the learners and the final model."""
    inp = calibrated
    rows = gr.run_cells(inp, rg.cells_from_names(["C-graded-bin", "C-discrete-bin"]), tg.registry(), [0],
                        log=lambda *_: None)
    for c in ("C-graded-bin", "C-discrete-bin"):
        ests = {r["estimator"] for r in rows if r["cell"] == c}
        assert {"M-0", "M-a", "M-e", "M-b", "M-f1", "M-T", "M-K", "M-f2", "M-f2-ens"} <= ests   # M-eN needs NMF-50 inputs


# ---------------------------------------------------------------- decomposition.py
def _rows(seed=0, cells=("H-S0-T5-bin", "H-S1-T5-bin", "H-S2-T5-bin", "H-S3-T5-bin", "H-S4-T5-bin",
                         "C-graded-bin", "C-discrete-bin", "N-bin"), nets=16, reps=2):
    rng = np.random.default_rng(seed)
    out = []
    ests = ["M-0", "M-a", "M-e", "M-eN", "M-b", "M-f1", "M-f1N", "M-T", "M-K", "M-f2", "M-f2-ens"]
    for c in cells:
        for s in rg.SPLITS:
            for k in range(nets):
                for f in range(3):
                    tau = rng.normal(0, 0.5, 20) * (c != "N-bin")
                    for e in ests:
                        if c == "N-bin" and e in ("M-a", "M-e", "M-eN", "M-b"):
                            continue
                        noise = {"M-0": None, "M-a": 0.05, "M-e": 0.3, "M-eN": 0.32, "M-b": 0.1, "M-f1": 0.35,
                                 "M-f1N": 0.36, "M-T": 0.4, "M-K": 0.45, "M-f2": 0.38 + 0.01 * (c != "H-S0-T5-bin"),
                                 "M-f2-ens": 0.37}[e]
                        free = e in dc.FREE or e == "M-0"
                        for r in ([-1] if free else range(reps)):
                            for sd in ([0, 1, 2] if e == "M-f2" else [-1]):
                                th = np.zeros(20) if noise is None else tau + rng.normal(0, noise, 20)
                                out.append(dict(cell=c, estimator=e, split=s, network=f"n{k}", pseudo_fold=f,
                                                replicate=r, seed=sd, n_train_enrolled=40, **gm.cell_row(tau, th)))
    return pd.DataFrame(out)


def test_decomposition_is_exact_and_shares_are_of_the_no_effect_error():
    rows = _rows()
    t = dc.trial_mse(rows)
    terms = dc.trial_terms(t)
    w = t.pivot_table(index=["cell", "split", "network"], columns="estimator", values="mse").reset_index()
    m = terms.merge(w, on=["cell", "split", "network"])
    for x in ("M-f1", "M-T", "M-K", "M-f2", "M-f2-ens"):
        ok = m[x].notna() & m["M-e"].notna()
        assert np.allclose(m.loc[ok, "representation"] + m.loc[ok, f"estimation_{x}"], m.loc[ok, x], atol=1e-14)
    ok = m["M-f2"].notna() & m["M-e"].notna()
    assert np.allclose(m.loc[ok, "representation"] + m.loc[ok, "outcomes"] + m.loc[ok, "estimator_swap"],
                       m.loc[ok, "M-f2"], atol=1e-14)
    # the trial MSE pools the pseudo-folds' squared errors: sse / n, averaged over replicates and seeds
    one = rows[(rows.cell == "H-S1-T5-bin") & (rows.estimator == "M-f2") & (rows.split == "receptor")
               & (rows.network == "n3")]
    g = one.groupby(["replicate", "seed"])[["sse", "n"]].sum()
    assert np.isclose((g.sse / g.n).mean(), t.set_index(dc.KEYS).loc[("H-S1-T5-bin", "M-f2", "receptor", "n3"), "mse"])
    absolute, shares = dc.decompose(terms, n_boot=400, seed=1)
    a = absolute.set_index(["cell", "term"])
    sh = shares.set_index(["cell", "term"])
    for c in ("H-S0-T5-bin", "C-graded-bin"):
        z = a.loc[(c, "no_effect"), "value"]
        assert np.isclose(sh.loc[(c, "representation"), "share"], a.loc[(c, "representation"), "value"] / z)
        assert np.isclose(z, 0.5 * (a.loc[(c, "no_effect"), "receptor"] + a.loc[(c, "no_effect"), "genetics"]))
        for term in ("representation", "outcomes", "estimator_swap"):
            r = a.loc[(c, term)]
            assert r.lo <= r.value <= r.hi and r.trials == 32
    assert ("N-bin", "representation") not in a.index and ("N-bin", "mse_M-f1") in a.index
    assert not shares.cell.eq("N-bin").any()                                    # no effect: no share


def test_bootstrap_is_paired_and_reproducible():
    terms = dc.trial_terms(dc.trial_mse(_rows(seed=3)))
    a1, s1 = dc.decompose(terms, n_boot=300, seed=7)
    a2, s2 = dc.decompose(terms, n_boot=300, seed=7)
    pd.testing.assert_frame_equal(a1, a2)
    # paired: the interval of a difference term is narrower than the sum of its parts' half-widths
    a = a1.set_index(["cell", "term"])
    c = "H-S2-T5-bin"
    hw = lambda t: (a.loc[(c, t), "hi"] - a.loc[(c, t), "lo"]) / 2
    assert hw("estimator_swap") < hw("mse_M-f2") + hw("mse_M-f1")
    # one draw = 16 networks per split with replacement: all ones gives the point value
    cells = sorted(terms.cell.unique())
    cols = [k for k in terms.columns if k not in ("cell", "split", "network")]
    mats = dc._split_matrix(terms, cells, cols)
    pt = dc._pooled_from_counts({s: np.ones((1, 16)) for s in rg.SPLITS}, mats)[0]
    j = cells.index(c) * len(cols) + cols.index("representation")
    assert np.isclose(pt[j], a.loc[(c, "representation"), "value"])


def test_missing_rung_e_stops():
    rows = _rows(cells=("H-S1-T5-bin",), nets=2)
    with pytest.raises(SystemExit):
        dc.check_rung_e(rows[rows.estimator != "M-e"])
    assert "M-e" in dc.check_rung_e(rows)["H-S1-T5-bin"]


def test_predictions_8_and_10_as_registered():
    rows = _rows(seed=4)
    p = {r["prediction"]: r for r in dc.predictions(rows)}
    assert p["P8a"]["n"] == 16 and p["P8b"]["n"] == 16 and p["P10"]["n"] == 16
    tr = gm.trial_table(rows.to_dict("records"))
    dv = gm.deficit_values(tr, "pehe", by=("cell", "estimator"))
    nets = sorted(tr.network.unique())
    g_in = gm.deficit_vector(dv, nets, cell="H-S0-T5-bin", estimator="M-f2") - gm.deficit_vector(
        dv, nets, cell="H-S0-T5-bin", estimator="M-f1")
    assert np.isclose(p["P8a"]["mean"], g_in.mean())
    expect = "supported" if p["P8a"]["hi"] < 0.02 else ("refuted" if p["P8a"]["lo"] > 0.02 else "undecided")
    assert p["P8a"]["verdict"] == expect
    assert p["P8"]["verdict"] in ("supported", "refuted", "undecided")
    lad = gm.ladder_table(tr)
    dvl = gm.deficit_values(lad, "L")
    x = gm.deficit_vector(dvl, nets, cell="C-graded-bin") - gm.deficit_vector(dvl, nets, cell="C-discrete-bin")
    assert np.isclose(p["P10"]["mean"], x.mean())
    q = {r["prediction"]: r for r in dc.predictions(rows[~rows.cell.isin(["C-discrete-bin", "H-S3-T5-bin"])])}
    assert q["P8"]["verdict"].startswith("not graded") and q["P10"]["verdict"].startswith("not graded")


def test_verdict_rule():
    assert dc._verdict(True, False) == "supported" and dc._verdict(False, True) == "refuted"
    assert dc._verdict(False, False) == "undecided" and dc._verdict(True, True) == "refuted"
