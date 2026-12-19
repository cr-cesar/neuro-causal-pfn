"""Tests of rule_grid.py on synthetic arrays only (no image, no patient file). Draft 10: the 49 cells."""
import ast
import os
import subprocess

import numpy as np
import pytest

import rule_grid as rg

REPO = os.environ.get("NCP_REPO", r"C:\Users\glady\OneDrive\Documentos\GitHub\neuro-causal-pfn")


def _label_images_flag(binary, mask, vol, roi_thresh=0.05):
    """The hit line of label_images, giles_replica.py at 69250c3, lines 161-162, verbatim in substance:
    thresh = int(np.round(vol * roi_thresh)); hit = int((binary * mask).sum()) > thresh."""
    thresh = int(np.round(vol * roi_thresh))
    return 1 if int((binary * mask).sum()) > thresh else 0


def _synthetic_maps(n_img=400, n_vox=6000, seed=0):
    """Random binary lesion maps and two random halves; overlaps concentrated around the 5 % cut, with exact ties."""
    rng = np.random.default_rng(seed)
    halves = []
    for v in (1237, 911):
        m = np.zeros(n_vox, dtype=int)
        m[rng.choice(n_vox, v, replace=False)] = 1
        halves.append(m)
    maps = np.zeros((n_img, n_vox), dtype=int)
    for i in range(n_img):
        for m in halves:
            vox = np.flatnonzero(m)
            k = int(np.clip(rng.normal(0.05 * len(vox), 0.02 * len(vox)), 0, len(vox)))
            if i % 7 == 0:                       # exactly on the count: the float32 trap
                k = int(np.round(0.05 * len(vox)))
            maps[i, rng.choice(vox, k, replace=False)] = 1
    return maps, halves


def test_s0_at_5_percent_equals_the_stored_flags():
    maps, halves = _synthetic_maps()
    vols = [int(m.sum()) for m in halves]
    flags = np.array([[_label_images_flag(b, m, v) for m, v in zip(halves, vols)] for b in maps], dtype=bool)
    # the coverage cache stores float32 fractions (two_stage_diagnostic / coverage_diagnostic)
    cov = np.array([[(b * m).sum() / v for m, v in zip(halves, vols)] for b in maps], dtype=np.float32)
    s0 = np.column_stack([rg.half_response(cov[:, j], vols[j], 0.05, "S0") for j in range(2)]).astype(bool)
    assert np.array_equal(s0, flags)
    assert rg.flag_disagreements(cov, vols, flags) == 0
    assert flags.any() and (~flags).any()


def test_flag_disagreement_count_sees_a_change():
    maps, halves = _synthetic_maps(n_img=50)
    vols = [int(m.sum()) for m in halves]
    cov = np.array([[(b * m).sum() / v for m, v in zip(halves, vols)] for b in maps], dtype=np.float32)
    flags = rg.step_hits(cov, np.asarray(vols)[None, :], 0.05)
    flags[3, 1] = ~flags[3, 1]
    assert rg.flag_disagreements(cov, vols, flags) == 1


@pytest.mark.parametrize("t", [0.03, 0.05, 0.08])
def test_s0_is_the_voxel_count_rule_at_every_threshold(t):
    vol = 1000
    counts = np.arange(0, 200)
    cov = (counts / vol).astype(np.float32)
    assert np.array_equal(rg.half_response(cov, vol, t, "S0"), (counts > round(t * vol)).astype(float))


@pytest.mark.parametrize("t", [0.03, 0.05, 0.08])
def test_s4_is_linear(t):
    c = np.linspace(0, 3 * t, 301)
    s = rg.half_response(c, 1000, t, "S4")
    inside = c <= 2 * t
    assert np.allclose(s[inside], c[inside] / (2 * t))
    assert np.allclose(np.diff(s[inside], 2), 0, atol=1e-12)          # second differences vanish
    assert np.all(s[~inside] == 1.0)
    assert np.isclose(rg.half_response(np.array([2 * t]), 1000, t, "S4")[0], 1.0)


@pytest.mark.parametrize("level", ["S1", "S2", "S3"])
@pytest.mark.parametrize("t", [0.03, 0.05, 0.08])
def test_logistic_widths_give_10_and_90_percent(level, t):
    half = rg.WIDTH_PP[level] / 100.0 / 2.0
    lo, mid, hi = rg.half_response(np.array([t - half, t, t + half]), 1000, t, level)
    assert np.isclose(lo, 0.1, atol=1e-12) and np.isclose(hi, 0.9, atol=1e-12) and np.isclose(mid, 0.5)


def test_logistic_scales_are_the_protocol_values():
    # protocol section 2.2: w = 0.1422, 0.5689, 1.1378 pp
    got = [round(rg.logistic_scale(rg.WIDTH_PP[k]), 4) for k in ("S1", "S2", "S3")]
    assert got == [0.1422, 0.5689, 1.1378]


def test_effect_is_the_difference_of_the_halves_and_the_arms_read_their_half():
    rng = np.random.default_rng(1)
    ca, cb = rng.uniform(0, 0.2, 100), rng.uniform(0, 0.2, 100)
    for lvl in rg.SHARPNESS:
        tau, p1, p0 = rg.two_halves(ca, cb, 1500, 800, 0.05, lvl)
        assert np.allclose(tau, p1 - p0)
        assert np.allclose(p1, rg.half_response(ca, 1500, 0.05, lvl))
        assert np.allclose(p0, rg.half_response(cb, 800, 0.05, lvl))
        assert np.all((p1 >= 0) & (p1 <= 1))


def test_sharpness_orders_the_rise():
    """At the cut the steeper rise reaches further: S1 is closer to the step than S3 away from t."""
    c = np.array([0.04, 0.06])
    s1 = rg.half_response(c, 10_000, 0.05, "S1")
    s3 = rg.half_response(c, 10_000, 0.05, "S3")
    assert s1[0] < s3[0] < 0.5 < s3[1] < s1[1]


# ---------------------------------------------------------------- rank rules against feature_rules.py at 0386acf
def _feature_rules_functions():
    try:
        src = subprocess.run(["git", "-C", REPO, "show", "0386acf:src/neurocausalpfn/prior/feature_rules.py"],
                             capture_output=True, text=True, check=True).stdout
    except Exception:
        pytest.skip("the local repository at 0386acf is not available here")
    tree = ast.parse(src)
    wanted = {"average_ranks", "rule_effect", "principal_coordinate"}
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    ns = {"np": np, "RULE_SHAPES": ("threshold", "graded")}
    exec(compile(ast.Module(body=body, type_ignores=[]), "feature_rules@0386acf", "exec"), ns)
    return ns


def test_rank_rules_equal_feature_rules_at_0386acf():
    fr = _feature_rules_functions()
    rng = np.random.default_rng(2)
    for n in (2, 3, 9, 10, 31, 300):
        v = rng.integers(0, max(2, n // 3), n).astype(float)          # many ties
        assert np.array_equal(rg.average_ranks(v), fr["average_ranks"](v))
        assert np.array_equal(rg.rank_rule(v, "S0"), fr["rule_effect"](v, "threshold"))
        assert np.array_equal(rg.rank_rule(v, "S4"), fr["rule_effect"](v, "graded"))
        c = rng.normal(size=(n, 3)) * [3, 1, 0.5]
        assert np.allclose(rg.principal_coordinate(c), fr["principal_coordinate"](c))


def test_rank_logistic_widths_and_limits():
    n = 3000
    v = np.arange(n, dtype=float)
    q = (np.arange(1, n + 1) - 0.5) / n
    for lvl in ("S1", "S2", "S3"):
        tau = rg.rank_rule(v, lvl)
        w = rg.RANK_WIDTH[lvl]
        # s_hi alone near the upper cut: tau + s_lo, s_lo is tiny there for the narrow widths
        s_hi = rg._sigmoid((q - 2 / 3) / rg.logistic_scale(w))
        j_lo, j_hi = np.argmin(np.abs(q - (2 / 3 - w / 2))), np.argmin(np.abs(q - (2 / 3 + w / 2)))
        assert abs(s_hi[j_lo] - 0.1) < 0.01 and abs(s_hi[j_hi] - 0.9) < 0.01
        assert np.all(np.diff(tau) >= -1e-12)                          # monotone in the scalar
        assert np.allclose(tau, -tau[::-1], atol=1e-12)                # antisymmetric about the median
        assert tau.min() >= -1 and tau.max() <= 1


def test_rank_truth_probabilities():
    tau, p1, p0 = rg.rank_truth(np.arange(30.0), "S0")
    assert np.allclose(p1 - p0, tau) and set(np.unique(tau)) == {-1.0, 0.0, 1.0}
    assert np.allclose(p1, 0.5 + tau / 2)


# ---------------------------------------------------------------- cells and the null
def test_the_16_cells_in_the_order_of_section_8():
    names = [c.name for c in rg.CELLS16]
    assert len(names) == 16 == len(set(names))
    assert names[0] == "H-S0-T5-bin"
    assert names[1:5] == ["H-S1-T5-bin", "H-S2-T5-bin", "H-S3-T5-bin", "H-S4-T5-bin"]
    assert names[5] == "N-bin"
    assert names[6:10] == ["H-S0-T3-bin", "H-S4-T3-bin", "H-S0-T8-bin", "H-S4-T8-bin"]
    assert names[10:12] == ["H-S0-T5-cont", "H-S4-T5-cont"]
    assert names[12:] == ["V-S0-bin", "V-S4-bin", "P-S0-bin", "P-S4-bin"]
    assert [c.name for c in rg.CELLS16 if c.in_prior] == ["H-S0-T5-bin", "H-S0-T3-bin", "H-S0-T8-bin"]
    assert rg.CELL_BY_NAME["H-S0-T5-cont"].truth_key == rg.CELL_BY_NAME["H-S0-T5-bin"].truth_key


def test_other_cells_are_refused(monkeypatch):
    """Draft 10: the 49 cells of section 2.3 are accepted (draft 9 refused H-S2-T3-bin); nothing else is, and the C
    cells are refused while rule C is open (draft 11 decides it; unset here to check the refusal)."""
    assert rg.cells_from_names(["H-S2-T3-bin"])[0] == rg.Cell("H", "S2", 0.03, "bin")
    for bad in ("H-S5-T5-bin", "H-S0-T4-bin", "V-S0-cont-x", "P-S1-cont", "N-ord", "C-graded-cont-2", "C-discrete-cont"):
        with pytest.raises(ValueError):
            rg.cells_from_names([bad])
    monkeypatch.setattr(rg, "RULE_C", None)
    for c in ("C-graded-bin", "C-discrete-bin", "C-graded-cont"):
        with pytest.raises(ValueError, match="RULE_C_QUESTIONS|Q1"):
            rg.cells_from_names([c])


# ---------------------------------------------------------------- draft 10: the 49 cells of section 2.3
def test_the_49_cells_are_the_blocks_of_section_2_3():
    names = [c.name for c in rg.CELLS49]
    assert len(names) == 49 == len(set(names))
    by = lambda x: [c for c in rg.CELLS49 if c.structure == x]
    assert len(by("H")) == 30                                         # block 1: S (5) x T (3) x O (2)
    assert {(c.level, c.t, c.outcome) for c in by("H")} == {(lv, t, o) for lv in rg.SHARPNESS
                                                           for t in rg.THRESHOLDS.values() for o in rg.OUTCOMES}
    vp = by("V") + by("P")
    assert len(vp) == 14                                              # block 2: 10 binary + S0, S4 continuous x 2
    assert sorted(c.name for c in vp if c.outcome == "cont") == ["P-S0-cont", "P-S4-cont", "V-S0-cont", "V-S4-cont"]
    assert [c.name for c in by("C")] == ["C-graded-bin", "C-discrete-bin", "C-graded-cont"]   # block 3
    assert [c.name for c in by("N")] == ["N-bin", "N-cont"]           # block 4
    assert all(c.t is None for c in rg.CELLS49 if c.structure != "H")


def test_the_33_cells_are_the_49_minus_the_16():
    c16, c33 = {c.name for c in rg.CELLS16}, [c.name for c in rg.CELLS33]
    assert len(c33) == 33 == len(set(c33))
    assert set(c33) == {c.name for c in rg.CELLS49} - c16 and not set(c33) & c16
    assert c16 <= {c.name for c in rg.CELLS49}
    # within a rule the binary cell runs before the continuous one when both are new
    for c in rg.CELLS33:
        if c.outcome == "cont":
            twin = c.name[:-len("cont")] + "bin"
            if twin in c33:
                assert c33.index(twin) < c33.index(c.name)
    assert c33[-3:] == ["C-graded-bin", "C-graded-cont", "C-discrete-bin"]   # rule C waits at the end


def test_in_prior_is_still_the_three_cells_of_section_4():
    assert [c.name for c in rg.CELLS49 if c.in_prior] == ["H-S0-T3-bin", "H-S0-T5-bin", "H-S0-T8-bin"]
    assert rg.CELL_BY_NAME["C-graded-cont"].truth_key == rg.CELL_BY_NAME["C-graded-bin"].truth_key == "C-graded"
    assert rg.CELL_BY_NAME["N-cont"].truth_key == "N"


def test_null_rule():
    tau, p1, p0 = rg.truth(rg.CELL_BY_NAME["N-bin"], np.zeros(7), np.zeros(7), 10, 10)
    assert np.all(tau == 0) and np.all(p1 == 0.5) and np.all(p0 == 0.5)


# ---------------------------------------------------------------- common random numbers
def test_draws_are_common_reproducible_and_separate_by_trial():
    a = rg.crn_draws(0, 0, "receptor", 3, 500)
    b = rg.crn_draws(0, 0, "receptor", 3, 500)
    c = rg.crn_draws(0, 0, "receptor", 4, 500)
    d = rg.crn_draws(0, 1, "receptor", 3, 500)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["u1"], c["u1"]) and not np.array_equal(a["u1"], d["u1"])
    assert all((a[k] > 0).all() and (a[k] < 1).all() for k in a)


def test_binary_under_the_step_is_noise_free_and_the_cells_share_draws():
    rng = np.random.default_rng(3)
    n = 2000
    ca, cb = rng.uniform(0, 0.12, n), rng.uniform(0, 0.12, n)
    dr = rg.crn_draws(0, 0, "genetics", 1, n)
    idx = np.arange(n)
    W = rg.allocate(dr, idx)
    assert 0.45 < W.mean() < 0.55
    _, p1, p0 = rg.two_halves(ca, cb, 1000, 1000, 0.05, "S0")
    Y = rg.outcomes(dr, idx, W, p1, p0, "bin")
    assert np.array_equal(Y, np.where(W == 1, p1, p0))                # P is 0 or 1: no outcome noise
    # the same uniform decides every level: Y is monotone in P across levels for each patient
    _, q1, q0 = rg.two_halves(ca, cb, 1000, 1000, 0.05, "S4")
    Y4 = rg.outcomes(dr, idx, W, q1, q0, "bin")
    P0, P4 = np.where(W == 1, p1, p0), np.where(W == 1, q1, q0)
    assert np.all(Y4[P4 >= P0] >= Y[P4 >= P0]) and np.all(Y4[P4 <= P0] <= Y[P4 <= P0])


def test_continuous_outcome_has_the_cell_mean_and_sd_025():
    n = 200_000
    dr = rg.crn_draws(5, 0, "receptor", 9, n)
    idx = np.arange(n)
    W = rg.allocate(dr, idx)
    p1, p0 = np.full(n, 0.7), np.full(n, 0.2)
    Y = rg.outcomes(dr, idx, W, p1, p0, "cont")
    for w, p in ((1, 0.7), (0, 0.2)):
        assert abs(Y[W == w].mean() - p) < 0.004 and abs(Y[W == w].std() - 0.25) < 0.004
    Yb = rg.outcomes(dr, idx, W, p1, p0, "bin")
    assert abs(Yb[W == 1].mean() - 0.7) < 0.005


def test_a_draw_belongs_to_the_image_not_the_fold():
    dr = rg.crn_draws(0, 2, "receptor", 5, 100)
    p1, p0 = np.full(100, 0.5), np.full(100, 0.5)
    rest_a, rest_b = np.arange(0, 60), np.arange(40, 100)               # two training sides that overlap
    Ya = rg.outcomes(dr, rest_a, rg.allocate(dr, rest_a), p1[rest_a], p0[rest_a], "bin")
    Yb = rg.outcomes(dr, rest_b, rg.allocate(dr, rest_b), p1[rest_b], p0[rest_b], "bin")
    assert np.array_equal(Ya[40:], Yb[:20])
