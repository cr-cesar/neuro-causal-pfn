"""Draft 10: tests of coverage_score_rule.py (rule C, written once) and of its use by the grid, on synthetic arrays only.

- the module equals InterSynthTheoryDGP at 69250c3 (read from the repository by git show, as feature_rules.py is in
  test_rule_grid.py): scores, second arm, discrete form, headroom, CATE;
- the graded and the discrete forms;
- the scale check against the 5 % step (H-S0-T5);
- the common random numbers shared with the other rules.
The spec used here (SPEC_FOR_TESTS) is a test stand-in, not an answer to rule_grid.RULE_C_QUESTIONS.
"""
import os
import subprocess

import numpy as np
import pytest

import coverage_score_rule as csr
import grid_run as gr
import rule_grid as rg

REPO = os.environ.get("NCP_REPO", r"C:\Users\glady\OneDrive\Documentos\GitHub\neuro-causal-pfn")


# ---------------------------------------------------------------- the class, read from the repository at 69250c3
class _Atlas:
    def __init__(self, k):
        self.n_networks, self.shape = k, (10, 10, 10)


def _theory_module():
    try:
        src = subprocess.run(["git", "-C", REPO, "show", "69250c3:src/neurocausalpfn/prior/intersynth_theory.py"],
                             capture_output=True, text=True, check=True).stdout
    except Exception:
        if os.environ.get("GRID_ON_SIENA") == "1":
            pytest.fail("intersynth_theory.py at 69250c3 is not readable from NCP_REPO on siena")
        pytest.skip("the local repository at 69250c3 is not available here")
    src = src.replace("from .atlas import FunctionalAtlas", "FunctionalAtlas = object")
    ns = {"__name__": "intersynth_theory_69250c3"}
    exec(compile(src, "intersynth_theory@69250c3", "exec"), ns)
    return ns


def _pool(n=600, k=4, seed=0):
    rng = np.random.default_rng(seed)
    ov = rng.gamma(0.6, 0.06, size=(n, k, 2))
    ov[rng.random((n, k, 2)) < 0.3] = 0.0            # many lesions miss a half
    return np.clip(ov, 0, 1)


def _dgp(ns, shape, k=4, seed=1, **hyper):
    h = ns["TheoryHyperPrior"](two_arms=1.0, effect_headroom=True, shape_weights=shape, **hyper)
    rng = np.random.default_rng(seed)
    w = [rng.dirichlet(np.ones(k)) for _ in range(2)]
    return ns["InterSynthTheoryDGP"](_Atlas(k), rng, h, alpha=csr.ALPHA, beta=csr.BETA, gamma=0.5,
                                     mechanism="severity", w_d=w[0], w_s=w[1])


def test_registered_parameters_are_the_midpoints_of_the_class_ranges():
    ns = _theory_module()
    h = ns["TheoryHyperPrior"]()
    assert (csr.ALPHA_RANGE, csr.BETA_RANGE, csr.QUANTILE) == (h.alpha, h.beta, h.quantile)
    assert (csr.ALPHA, csr.BETA) == (0.25, 0.30) and csr.HEADROOM
    assert np.isclose(csr.ALPHA, csr.midpoint(h.alpha), rtol=0, atol=1e-15)
    assert np.isclose(csr.BETA, csr.midpoint(h.beta), rtol=0, atol=1e-15)
    assert np.isclose(csr.headroom_factor(), 2.5)


def test_graded_form_equals_the_class():
    ns = _theory_module()
    ov = _pool()
    dgp = _dgp(ns, (1.0, 0.0, 0.0)).calibrate(ov)
    assert dgp.two_arms and dgp.shape == "continuous" and dgp.effect_factor == 1.0
    d_raw, sa_raw, sb_raw = ov[:, :, 0] @ dgp.w_d, ov[:, :, 1] @ dgp.w_s, ov[:, :, 0] @ dgp.w_s2
    sd, ssa, ssb = csr.pool_scale(d_raw), csr.pool_scale(sa_raw), csr.pool_scale(sb_raw)
    assert (sd, ssa, ssb) == (dgp.scale_d, dgp.scale_s, dgp.scale_b)
    D, S = dgp.scores(ov)
    assert np.array_equal(D, csr.scaled(d_raw, sd)) and np.array_equal(S, csr.scaled(sa_raw, ssa))
    S_b = dgp.scores_b(ov)
    assert np.array_equal(S_b, csr.scaled(sb_raw, ssb))
    for factor in (1.0, 1.7, 2.5):
        dgp.effect_factor = factor
        tau, p1, p0 = csr.effect(D, S, S_b, factor)
        assert np.array_equal(tau, dgp.cate(D, S, S_b))
        assert np.array_equal(p1, dgp.mu1(D, S)) and np.array_equal(p0, dgp.mu_b(D, S_b))
        assert np.allclose(tau, factor * csr.BETA * D * (S - S_b), atol=1e-12)      # nothing clipped up to the cap
    # one arm (S_B None) is the class's control mu0
    assert np.array_equal(csr.effect(D, S, None, 1.0)[2], dgp.mu0(D))


def test_discrete_form_equals_the_class():
    ns = _theory_module()
    ov = _pool(seed=3)
    dgp = _dgp(ns, (0.0, 1.0, 0.0), seed=4).calibrate(ov)
    assert dgp.shape == "discrete"
    frac = dgp.disc_frac
    sa_raw, sb_raw = ov[:, :, 1] @ dgp.w_s, ov[:, :, 0] @ dgp.w_s2
    S_cont = csr.scaled(sa_raw, csr.pool_scale(sa_raw))
    Sb_cont = csr.scaled(sb_raw, csr.pool_scale(sb_raw))
    assert csr.discrete_threshold(S_cont, frac) == dgp.thr_s
    assert csr.discrete_threshold(Sb_cont, frac) == dgp.thr_b
    _, S = dgp.scores(ov)
    assert np.array_equal(S, csr.binarise(S_cont, dgp.thr_s))
    assert np.array_equal(dgp.scores_b(ov), csr.binarise(Sb_cont, dgp.thr_b))


def test_headroom_caps_the_factor_as_the_class_does():
    ns = _theory_module()
    ov = _pool(seed=5)
    dgp = _dgp(ns, (1.0, 0.0, 0.0), seed=6, effect_scale=(50.0, 60.0)).calibrate(ov)   # a target far above the cap
    assert np.isclose(dgp.effect_factor, csr.headroom_factor())
    D, S = dgp.scores(ov)
    f = csr.factor_for_rms(D, S, dgp.scores_b(ov), target_rms=10.0)
    assert f["capped"] and f["factor"] == csr.headroom_factor() and f["achieved_rms"] < 10.0
    tau, p1, p0 = csr.effect(D, S, dgp.scores_b(ov), f["factor"])
    assert p1.max() <= 1.0 and p0.max() <= 1.0 and np.array_equal(tau, dgp.cate(D, S, dgp.scores_b(ov)))


# ---------------------------------------------------------------- the two forms
def test_graded_and_discrete_forms():
    rng = np.random.default_rng(7)
    D, SA, SB = rng.uniform(0, 1, (3, 4000))
    tau, p1, p0 = csr.effect(D, SA, SB, 2.0)
    assert np.allclose(tau, 2.0 * 0.30 * D * (SA - SB)) and np.allclose(p1 - p0, tau)
    assert np.allclose(p0, csr.mu0(D) + 2.0 * 0.30 * SB * D)
    thr_a, thr_b = csr.discrete_threshold(SA, 0.4), csr.discrete_threshold(SB, 0.25)
    A, B = csr.binarise(SA, thr_a), csr.binarise(SB, thr_b)
    assert set(np.unique(A)) == {0.0, 1.0} and abs(A.mean() - 0.4) < 0.002 and abs(B.mean() - 0.25) < 0.002
    td = csr.effect(D, A, B, 2.0)[0]
    assert np.allclose(np.abs(td[A != B]), 2.0 * 0.30 * D[A != B]) and np.all(td[A == B] == 0)
    # the graded form is monotone in each half's susceptibility; the discrete one jumps at the threshold
    s = np.linspace(0, 1, 101)
    g = csr.effect(np.full(101, 0.8), s, np.zeros(101), 1.0)[0]
    assert np.all(np.diff(g) > 0)
    dsc = csr.effect(np.full(101, 0.8), csr.binarise(s, 0.5), np.zeros(101), 1.0)[0]
    assert len(np.unique(dsc)) == 2
    with pytest.raises(ValueError):
        csr.discrete_threshold(SA, 0.0)


def test_scale_is_matched_to_the_five_percent_step():
    """c makes the root mean square of tau equal H-S0-T5's on the same lesions when the cap does not bind; when it
    binds (a step's root mean square near 1 against |tau| <= 0.75), c is the cap and the shortfall is recorded."""
    rng = np.random.default_rng(8)
    n = 3000
    ca, cb = rng.gamma(2.0, 0.03, n), rng.gamma(2.0, 0.03, n)
    va, vb = 1500, 900
    en = rg.enrolled(ca, cb, va, vb)
    step = rg.truth(rg.CELL_BY_NAME["H-S0-T5-bin"], ca[en], cb[en], va, vb)[0]
    target = csr.rms(step)
    assert 0.3 < target <= 1.0
    D = csr.scaled(ca[en] + cb[en], csr.pool_scale(ca[en] + cb[en]))
    SA, SB = csr.scaled(ca[en], csr.pool_scale(ca[en])), csr.scaled(cb[en], csr.pool_scale(cb[en]))
    f = csr.factor_for_rms(D, SA, SB, target)
    assert f["capped"] and f["factor"] == csr.headroom_factor() and f["achieved_rms"] < target          # the cap binds here
    small = 0.2 * f["base_rms"] * 2.0                                                # a target the cap allows
    g = csr.factor_for_rms(D, SA, SB, small)
    assert not g["capped"] and np.isclose(g["achieved_rms"], small, rtol=1e-12)
    assert np.isclose(csr.rms(csr.effect(D, SA, SB, g["factor"])[0]), small, rtol=1e-12)
    nocap = csr.factor_for_rms(D, SA, SB, 0.5 * g["achieved_rms"], headroom=False)
    assert np.isclose(nocap["achieved_rms"], 0.5 * small)
    with pytest.raises(ValueError):
        csr.factor_for_rms(D, SA, SA, target)                                         # no effect at all


# ---------------------------------------------------------------- the grid's use, with a test spec
def _test_read(cov, vols, j1, j0):
    """TEST STAND-IN for Q1, not a decision: D the trial network's whole coverage, S_A and S_B its halves'."""
    ca, cb = np.asarray(cov[:, j1], float), np.asarray(cov[:, j0], float)
    return (ca * vols[j1] + cb * vols[j0]) / (vols[j1] + vols[j0]), ca, cb


def _test_frac(ctx):
    """TEST STAND-IN for Q4, not a decision: per arm, the share of the trial's rows with that half above 5 %."""
    s, k, j1, j0 = ctx["trials"][ctx["i"]]
    r = ctx["rows"](ctx["i"])
    cov, vols = ctx["cov"], ctx["vols"]
    return float(rg.step_hits(cov[r, j1], vols[j1], 0.05).mean()), float(rg.step_hits(cov[r, j0], vols[j0], 0.05).mean())


def spec_for_tests(**kw):
    base = dict(name="TEST ONLY", read=_test_read, scale_pool="trial", target_scope="trial", target_rows="trial",
                discrete_scale="own_match", on_cap="cap", disc_frac=_test_frac, m_a_inputs="as_read")
    base.update(kw)
    return rg.RuleCSpec(**base)


def test_spec_has_no_defaults_and_checks_its_choices():
    with pytest.raises(TypeError):
        rg.RuleCSpec(name="x")
    with pytest.raises(ValueError):
        spec_for_tests(target_scope="median")
    rec = spec_for_tests().record()
    assert rec["scale_pool"] == "trial" and len(rec["read_md5"]) == 32
    other = spec_for_tests(read=lambda cov, vols, j1, j0: _test_read(cov, vols, j0, j1))   # same name, other reading
    assert other.record() != rec


def test_grid_c_truth_is_the_module_on_the_scores(rule_c_on):
    """At grid level the C truth is coverage_score_rule.effect on the trial's scores: binarised at the trial's
    thresholds in the discrete form; rung a reads what Q5 says."""
    inp, _ = _synthetic()
    inp.rule_c = gr.calibrate_rule_c(inp, rule_c_on)
    s, k, j1, j0 = inp.trials[1]
    cal = inp.rule_c["trials"][f"{s}|{k}"]
    idx = np.flatnonzero(inp.trial_rows(1))
    d, sa, sb = _test_read(inp.cov[idx], inp.vols, j1, j0)
    D, SA, SB = csr.scaled(d, cal["scale_d"]), csr.scaled(sa, cal["scale_sa"]), csr.scaled(sb, cal["scale_sb"])
    for form, (A, B) in (("graded", (SA, SB)),
                         ("discrete", (csr.binarise(SA, cal["thr_a"]), csr.binarise(SB, cal["thr_b"])))):
        tau, p1, p0, X = gr.trial_truth(inp, 1, rg.CELL_BY_NAME[f"C-{form}-bin"])
        t2, q1, q0 = csr.effect(D, A, B, cal[f"factor_{form}"])
        assert np.array_equal(tau[idx], t2) and np.array_equal(p1[idx], q1) and np.array_equal(p0[idx], q0)
        assert np.array_equal(X[idx], np.column_stack([D, A, B]))
        assert np.isnan(tau[np.setdiff1d(np.arange(inp.n_images), idx)]).all()
    assert set(np.unique(gr.trial_truth(inp, 1, rg.CELL_BY_NAME["C-discrete-bin"])[3][idx][:, 1])) <= {0.0, 1.0}


def _synthetic():
    import test_grid_run as tg
    return tg.synthetic(seed=11), tg


@pytest.fixture()
def rule_c_on(monkeypatch):
    monkeypatch.setattr(rg, "RULE_C", spec_for_tests())
    return rg.RULE_C


def test_calibration_matches_or_caps_per_trial_and_pooled(rule_c_on, monkeypatch):
    inp, _ = _synthetic()
    rec = gr.calibrate_rule_c(inp, rule_c_on)
    assert rec["spec"] == rule_c_on.record() and len(rec["trials"]) == len(inp.trials)
    for i, (s, k, j1, j0) in enumerate(inp.trials):
        cal = rec["trials"][f"{s}|{k}"]
        en = inp.trial_rows(i)
        step = rg.truth(rg.CELL_BY_NAME["H-S0-T5-bin"], inp.cov[en, j1], inp.cov[en, j0], inp.vols[j1], inp.vols[j0])[0]
        for form in rg.C_FORMS:
            assert np.isclose(cal[f"target_rms_{form}"], csr.rms(step))
            if cal[f"capped_{form}"]:
                assert cal[f"factor_{form}"] == csr.headroom_factor() and cal[f"achieved_rms_{form}"] < cal[f"target_rms_{form}"]
            else:
                assert np.isclose(cal[f"achieved_rms_{form}"], cal[f"target_rms_{form}"])
        assert 0 < cal["frac_a"] <= 1 and 0 < cal["frac_b"] <= 1
    pooled = gr.calibrate_rule_c(inp, spec_for_tests(target_scope="pooled", discrete_scale="graded_factor"))
    fs = {c["factor_graded"] for c in pooled["trials"].values()}
    assert len(fs) == 1
    assert all(c["factor_discrete"] == c["factor_graded"] for c in pooled["trials"].values())
    # 'pehe0': one c for the 32 trials, matching the step's M-0 PEHE aggregated as section 5 (unless capped)
    pe = gr.calibrate_rule_c(inp, spec_for_tests(target_scope="pehe0", target_rows="trial_validation"))
    cal = next(iter(pe["trials"].values()))
    assert len({c["factor_graded"] for c in pe["trials"].values()}) == 1
    step_m0 = gr._pooled_over_splits(inp, {i: gr._fold_pehe0(inp, i, gr.trial_truth(inp, i, rg.CELL_BY_NAME[
        "H-S0-T5-bin"])[0]) for i in range(len(inp.trials))})
    assert np.isclose(cal["target_rms_graded"], step_m0)
    assert cal["capped_graded"] or np.isclose(cal["achieved_rms_graded"], step_m0)
    with pytest.raises(ValueError):
        spec_for_tests(target_scope="pehe0")                                     # held-out validation images only
    if rec["summary"]["capped"]:
        with pytest.raises(SystemExit):
            gr.calibrate_rule_c(inp, spec_for_tests(on_cap="stop"))


def test_c_cells_run_in_the_grid_and_share_the_common_random_numbers(rule_c_on):
    """The C cells get the same allocation and the same outcome uniforms as every other cell of a trial: for the
    same (trial, pseudo-fold, replicate) the learners receive the same W, and Y = 1[u_W < P_W] with the uniforms of
    rule_grid.crn_draws, the stream the H, V, P and N cells read."""
    inp, tg = _synthetic()
    inp.rule_c = gr.calibrate_rule_c(inp, rule_c_on)
    cells = rg.cells_from_names(["C-graded-bin", "C-discrete-bin", "C-graded-cont", "H-S2-T5-bin", "N-bin"])
    seen = {}

    def recording(Xtr, W, Y, Xte, outcome):
        seen.setdefault(len(seen), (W.copy(), Y.copy(), outcome))
        return tg.s_learner(Xtr, W, Y, Xte, outcome)

    first_w = {}
    for c in cells:
        est = tg.registry()
        est["s_learner"] = recording
        seen.clear()
        rows = gr.run_cells(inp, [c], est, [0, 1], log=lambda *_: None)
        first_w[c.name] = seen[0][0]
        ests = {r["estimator"] for r in rows}
        if c.structure == "C":
            assert {"M-a", "M-e", "M-eN", "M-b", "M-f1", "M-f1N", "M-T", "M-0"} <= ests and "M-a'" not in ests
            assert ("M-K" in ests) == (c.outcome == "bin")
            assert all(not any(k.startswith("sse_band") for k in r) for r in rows)      # band share: H only
    assert all(np.array_equal(first_w["C-graded-bin"], w) for w in first_w.values())
    # the outcome of a C cell is the rule's P read through the shared uniforms
    s, k, j1, j0 = inp.trials[0]
    tau, p1, p0, X = gr.trial_truth(inp, 0, rg.CELL_BY_NAME["C-graded-bin"])
    assert X.shape[1] == 3
    rest, te = inp.val[0]
    en = inp.trial_rows(0)
    r_en = rest[en[rest]]
    dr = rg.crn_draws(0, 0, s, k, inp.n_images)
    W = rg.allocate(dr, r_en)
    Y = rg.outcomes(dr, r_en, W, p1[r_en], p0[r_en], "bin")
    assert np.array_equal(Y, (np.where(W == 1, dr["u1"][r_en], dr["u0"][r_en]) < np.where(W == 1, p1[r_en], p0[r_en])))
    Yh = rg.outcomes(dr, r_en, W, *[x[r_en] for x in gr.trial_truth(inp, 0, rg.CELL_BY_NAME["H-S2-T5-bin"])[1:3]], "bin")
    assert len(Yh) == len(Y)
    # graded and continuous cells share the outcome-free fits (one truth)
    assert rg.CELL_BY_NAME["C-graded-cont"].truth_key == rg.CELL_BY_NAME["C-graded-bin"].truth_key


def test_c_cells_stop_without_a_calibration_or_with_another_spec(rule_c_on, monkeypatch):
    inp, tg = _synthetic()
    with pytest.raises(SystemExit):
        gr.run_cells(inp, [rg.CELL_BY_NAME["C-graded-bin"]], tg.registry(), [0], log=lambda *_: None)
    inp.rule_c = gr.calibrate_rule_c(inp, rule_c_on)
    monkeypatch.setattr(rg, "RULE_C", spec_for_tests(scale_pool="listing"))
    with pytest.raises(SystemExit):
        gr.run_cells(inp, [rg.CELL_BY_NAME["C-graded-bin"]], tg.registry(), [0], log=lambda *_: None)


def test_rule_c_is_decided_in_draft11_and_closed_when_unset(monkeypatch):
    """Draft 11: RULE_C holds Cesar's answers (test_draft11.py tests each); with RULE_C unset the C cells still stop."""
    assert rg.RULE_C is not None and len(rg.RULE_C_QUESTIONS) == 5 and len(rg.RULE_C_ANSWERS) == 5
    monkeypatch.setattr(rg, "RULE_C", None)
    with pytest.raises(SystemExit):
        gr._rule_c_spec()
    with pytest.raises(ValueError):
        rg.cells_from_names(["C-graded-bin"])


def test_the_rule_is_written_once():
    """Cesar's condition: one module holds the rule. No other code file defines its functions or computes with
    alpha, beta, mu0 or the headroom (read from the code, not the comments); and the module imports no grid code."""
    import ast
    here = os.path.dirname(os.path.abspath(__file__))
    own = {n.name for n in ast.parse(open(os.path.join(here, "coverage_score_rule.py"), encoding="utf-8").read()).body
           if isinstance(n, ast.FunctionDef)}
    assert {"mu0", "mu_arm", "effect", "headroom_factor", "factor_for_rms", "discrete_threshold", "binarise"} <= own
    for f in gr.CODE_FILES:
        if f.endswith(".py") and f != "coverage_score_rule.py":
            tree = ast.parse(open(os.path.join(here, f), encoding="utf-8").read())
            defs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
            assert not defs & own, (f, defs & own)
            names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
            assert not names & {"alpha", "beta", "mu0", "ALPHA", "BETA"}, (f, names & {"alpha", "beta", "mu0"})
    src = open(os.path.join(here, "coverage_score_rule.py"), encoding="utf-8").read()
    assert "import rule_grid" not in src and "import grid_" not in src     # importable without the grid
