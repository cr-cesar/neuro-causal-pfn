"""Paper A's other trial rules and construct options (28 Dec 2026): ``trial_rules`` and the off-by-default options of
``giles_replica.label_images`` and ``evaluate_representation``. Synthetic arrays only; nothing here is real data.

The byte-identity tests load ``giles_replica`` as it was on main before this change (BASE) from git and check that,
with no new option, every output is the same as today's, character for character. They skip if git or that commit
is not available."""
import ast
import os
import subprocess
import sys
import types

import numpy as np
import pandas as pd
import pytest

from neurocausalpfn.prior import giles_replica as gr
from neurocausalpfn.prior import trial_rules as tr

BASE = "78b90a1"                       # main before this change
FEATURE_RULES = "0386acf"              # feature_rules.py, branch jobG-rule-families
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git_show(commit, path):
    try:
        return subprocess.run(["git", "-C", REPO, "show", f"{commit}:{path}"], check=True,
                              capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"git or commit {commit} not available")


def _base_replica():
    src = _git_show(BASE, "src/neurocausalpfn/prior/giles_replica.py")
    mod = types.ModuleType("giles_replica_base")
    mod.__package__ = "neurocausalpfn.prior"
    sys.modules[mod.__name__] = mod                 # dataclasses look their module up
    exec(compile(src, "giles_replica_base.py", "exec"), mod.__dict__)
    return mod


def _pair(shape=(10, 10, 10), split=5):
    a = np.zeros(shape, int); a[:split] = 1
    b = np.zeros(shape, int); b[split:] = 1
    vols = [int(a.sum()), int(b.sum())]
    return gr.RoiPair([a, b], vols, ["1", "0"] if vols[0] >= vols[1] else ["0", "1"],
                      ([2.0, 7.0], [4.5, 4.5], [4.5, 4.5]))


def _labels(n=300, seed=0, coverage=False):
    """A label table for networks 1 and 2 (hearing, language): random hits, volumes, centroids and coverages."""
    rng = np.random.default_rng(seed)
    out = {"filename": [f"img{i:04d}.nii.gz" for i in range(n)], "vol": rng.integers(20, 900, n),
           "centroid_x": rng.uniform(0, 40, n), "centroid_y": rng.uniform(0, 50, n),
           "centroid_z": rng.uniform(0, 40, n)}
    for name in ("hearing", "language"):
        c1, c0 = rng.uniform(0, 0.2, n), rng.uniform(0, 0.2, n)
        out[f"{name}_W1"], out[f"{name}_W0"] = (c1 > 0.05).astype(int), (c0 > 0.05).astype(int)
        if coverage:
            out[f"{name}_cov_W1"], out[f"{name}_cov_W0"] = c1, c0
    return pd.DataFrame(out)


def _Z(labels, seed=1):
    rng = np.random.default_rng(seed)
    n = len(labels)
    y = np.where(labels["hearing_W1"] == 1, 1.0, 0.0) - np.where(labels["hearing_W0"] == 1, 1.0, 0.0)
    return np.column_stack([y + 0.3 * rng.normal(size=n), np.log(labels["vol"]) + 0.1 * rng.normal(size=n),
                            rng.normal(size=n)]).astype(np.float32)


PAIRS = {1: _pair(), 2: _pair()}


def _eval(mod, labels, Z, **kw):
    kw.setdefault("scenario", gr.HEADLINE_SCENARIOS["ideal"])
    return mod.evaluate_representation(Z, labels, PAIRS, kw.pop("scenario"), n_folds=5, deficits=[1, 2],
                                       classifiers=("logistic_regression", "extra_trees"), **kw)


# ---------------------------------------------------------------------------------------------- byte identity
@pytest.mark.parametrize("scenario", ["ideal", "location_bias", "noisy_te050"])
def test_default_scoring_is_byte_identical_to_main(scenario):
    base = _base_replica()
    labels = _labels()
    Z = _Z(labels)
    sims_old, sims_new = [], []
    old = _eval(base, labels, Z, scenario=gr.HEADLINE_SCENARIOS[scenario], collect_sims=sims_old)
    new = _eval(gr, labels, Z, scenario=gr.HEADLINE_SCENARIOS[scenario], collect_sims=sims_new)
    assert old.to_csv(index=False) == new.to_csv(index=False)
    assert pd.DataFrame(sims_old).to_csv(index=False) == pd.DataFrame(sims_new).to_csv(index=False)


def test_redraw_scoring_is_byte_identical_to_main():
    base = _base_replica()
    labels = _labels(seed=3)
    Z = _Z(labels, seed=4)
    old = _eval(base, labels, Z, redraw=2, redraw_subset=0.8)
    new = _eval(gr, labels, Z, redraw=2, redraw_subset=0.8)
    assert old.to_csv(index=False) == new.to_csv(index=False)


def test_score_predictions_is_byte_identical_to_main():
    base = _base_replica()
    rng = np.random.default_rng(5)
    for _ in range(20):
        n = int(rng.integers(5, 60))
        y = rng.choice([0.0, 0.5, 1.0], n)
        p1, p0 = rng.uniform(size=n), rng.uniform(size=n)
        assert repr(base.score_predictions(p1, p0, y)) == repr(gr.score_predictions(p1, p0, y))


def _write_maps(root, n=6, shape=(10, 10, 10), seed=7):
    import nibabel as nib
    rng = np.random.default_rng(seed)
    files = []
    for i in range(n):
        img = np.clip(rng.normal(0.3, 0.3, shape), 0, 1).astype(np.float32)
        img[: int(rng.integers(1, 9))] *= rng.uniform(0.2, 1.5)
        p = os.path.join(root, f"map{i}.nii.gz")
        nib.save(nib.Nifti1Image(np.clip(img, 0, 1), np.eye(4)), p)
        files.append(p)
    return files


def test_label_images_default_is_byte_identical_to_main(tmp_path):
    base = _base_replica()
    files = _write_maps(str(tmp_path))
    for kw in ({}, {"roi_thresh": 0.025}, {"disco_thresh": 0.3}, {"roi_thresh": 0.10, "disco_thresh": 0.7}):
        old = base.label_images(files, PAIRS, progress=False, **kw)
        new = gr.label_images(files, PAIRS, progress=False, **kw)
        assert old.to_csv(index=False) == new.to_csv(index=False)


# ---------------------------------------------------------------------------------------------- label options
def test_label_images_coverage_and_graded_map(tmp_path):
    import nibabel as nib
    files = _write_maps(str(tmp_path))
    plain = gr.label_images(files, PAIRS, progress=False)
    cov = gr.label_images(files, PAIRS, progress=False, coverage=True)
    hits = [c for c in plain.columns if c.endswith(("_W0", "_W1"))]
    assert cov[list(plain.columns)].equals(plain)                    # coverage adds columns only
    graded = gr.label_images(files, PAIRS, progress=False, graded_map=True, coverage=True)
    assert graded[["vol", "centroid_x"]].equals(plain[["vol", "centroid_x"]])   # vol, centroid: binarised map
    for i, f in enumerate(files):
        img = nib.load(f).get_fdata()
        for idx, pair in PAIRS.items():
            name = gr.DEFICIT_NAMES[idx - 1]
            for mask, vol, t in zip(pair.masks, pair.vols, pair.treatments):
                binary = (img > gr.DISCO_THRESH).astype(int)
                assert cov.loc[i, f"{name}_cov_W{t}"] == pytest.approx((binary * mask).sum() / vol)
                mass = float((img * mask).sum())
                assert graded.loc[i, f"{name}_cov_W{t}"] == pytest.approx(mass / vol)
                assert graded.loc[i, f"{name}_W{t}"] == int(mass > int(np.round(vol * gr.ROI_THRESH)))
    assert set(hits) <= set(graded.columns)


# ---------------------------------------------------------------------------------------------- rule functions
def _feature_rules_functions():
    src = _git_show(FEATURE_RULES, "src/neurocausalpfn/prior/feature_rules.py")
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef)
            and n.name in ("average_ranks", "rule_effect", "principal_coordinate")]
    assert len(keep) == 3
    ns = {"np": np, "RULE_SHAPES": ("threshold", "graded")}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "feature_rules_0386acf", "exec"), ns)
    return ns


def test_rank_functions_are_feature_rules_0386acf():
    ns = _feature_rules_functions()
    rng = np.random.default_rng(11)
    for n in (1, 2, 3, 7, 30, 101):
        v = rng.integers(0, 12, n).astype(float)                    # ties on purpose
        assert np.array_equal(ns["average_ranks"](v), tr.average_ranks(v))
        for shape in ("threshold", "graded"):
            assert np.array_equal(ns["rule_effect"](v, shape), tr.rule_effect(v, shape))
        c = rng.normal(size=(n, 3)) * [3.0, 1.0, 0.5]
        assert np.array_equal(ns["principal_coordinate"](c), tr.principal_coordinate(c))


def test_rank_rule_shapes():
    v = np.arange(9, dtype=float)
    assert list(tr.rule_effect(v, "threshold")) == [-1.0] * 3 + [0.0] * 3 + [1.0] * 3
    assert np.allclose(tr.rule_effect(v, "graded"), np.linspace(-1, 1, 9))
    assert np.array_equal(tr.rule_effect(v[::-1], "graded"), -tr.rule_effect(v, "graded"))


def test_rule_truths_on_the_enrolled_lesions():
    labels = _labels(coverage=True)
    m = tr.enrolled_mask(labels, "hearing")
    for rule in ("volume_threshold", "volume_graded"):
        mm, tau, p1, p0 = tr.rule_truth(rule, labels, "hearing")
        assert np.array_equal(mm, m) and len(tau) == m.sum()
        assert np.allclose(p1 - p0, tau) and np.allclose(p1 + p0, 1.0)
        assert np.array_equal(tau, tr.rule_effect(labels.loc[m, "vol"].to_numpy(float), rule.split("_")[1]))
    _, tau, *_ = tr.rule_truth("volume_threshold", labels, "hearing")
    v = labels.loc[m, "vol"].to_numpy(float)
    assert v[tau == 1].min() > v[tau == -1].max()                    # the largest third gets +1
    _, tau_c, *_ = tr.rule_truth("centroid_graded", labels, "hearing")
    coord = tr.principal_coordinate(labels.loc[m, ["centroid_x", "centroid_y", "centroid_z"]].to_numpy(float))
    assert np.array_equal(tau_c, tr.rule_effect(coord, "graded"))
    _, tau0, p10, p00 = tr.rule_truth("null", labels, "hearing")
    assert not tau0.any() and np.all(p10 == 0.5) and np.all(p00 == 0.5)


def test_graded_coverage_rules():
    t = 0.05
    c = np.array([0.0, 0.025, 0.05, 0.075, 0.10, 0.3])
    s4 = tr.half_response(c, t, "coverage_s4")
    assert np.allclose(s4, [0, 0.25, 0.5, 0.75, 1.0, 1.0])
    for rule, width in (("coverage_s1", 0.625), ("coverage_s2", 2.5), ("coverage_s3", 5.0)):
        s = tr.half_response(np.array([t - width / 200, t, t + width / 200]), t, rule)
        assert np.allclose(s, [0.1, 0.5, 0.9])                       # 10-90 % width around the cut
    labels = _labels(coverage=True)
    m, tau, p1, p0 = tr.rule_truth("coverage_s2", labels, "hearing")
    a = tr.half_response(labels.loc[m, "hearing_cov_W1"], t, "coverage_s2")
    b = tr.half_response(labels.loc[m, "hearing_cov_W0"], t, "coverage_s2")
    assert np.allclose(tau, a - b) and np.allclose(p1, a) and np.allclose(p0, b)
    with pytest.raises(ValueError, match="coverage columns"):
        tr.rule_truth("coverage_s2", _labels(coverage=False), "hearing")


# ---------------------------------------------------------------------------------------------- rule trials
def test_rule_trials_keep_the_enrolment_and_carry_the_rule():
    labels = _labels(coverage=True)
    Z = _Z(labels)
    plain = _eval(gr, labels, Z)
    for rule in tr.RULES:
        res = _eval(gr, labels, Z, rule=rule, rule_split="receptor")
        assert (res["rule"] == rule).all()
        assert list(res["n_train"]) == list(plain["n_train"]) and list(res["n_test"]) == list(plain["n_test"])
        assert ("rule_half_cut" in res.columns) == rule.startswith("coverage")
    assert "rule" not in plain.columns


def test_rule_draws_are_common_to_encoders_and_folds():
    labels = _labels()
    s1, s2 = [], []
    _eval(gr, labels, _Z(labels, 1), rule="volume_graded", rule_split="genetics", collect_sims=s1)
    _eval(gr, labels, _Z(labels, 2), rule="volume_graded", rule_split="genetics", collect_sims=s2)
    a, b = pd.DataFrame(s1), pd.DataFrame(s2)
    assert a.to_csv(index=False) == b.to_csv(index=False)            # the same trials for every encoder
    per_image = a.groupby(["filename", "deficit"])[["W", "Y", "y_true"]].nunique()
    assert (per_image == 1).all().all()                              # a draw belongs to the image, not the fold
    s3 = []
    _eval(gr, labels, _Z(labels, 1), rule="volume_graded", rule_split="genetics", redraw=1, collect_sims=s3)
    c = pd.DataFrame(s3)
    assert not np.array_equal(c["W"].to_numpy(), a["W"].to_numpy())  # a redraw is another stream
    assert np.array_equal(c["y_true"].to_numpy(), a["y_true"].to_numpy())
    s4 = []
    _eval(gr, labels, _Z(labels, 1), rule="volume_graded", rule_split="receptor", collect_sims=s4)
    assert not np.array_equal(pd.DataFrame(s4)["W"].to_numpy(), a["W"].to_numpy())


def test_rule_outcomes_follow_the_arm_probabilities():
    labels = _labels(n=4000, seed=9)
    trials = tr.RuleTrials("volume_graded", labels, "receptor")
    tau, p1, p0, draws = trials.network("hearing")
    rows = np.flatnonzero(~np.isnan(tau))
    W, Y = tr.simulate(draws, rows, p1[rows], p0[rows])
    assert abs(W.mean() - 0.5) < 0.03
    for w, p in ((1, p1[rows]), (0, p0[rows])):
        assert abs(Y[W == w].mean() - p[W == w].mean()) < 0.03


def test_rule_truth_reaches_the_scales():
    labels = _labels()
    trials = tr.RuleTrials("volume_threshold", labels, "receptor")
    tau, *_ = trials.network("hearing")
    rows = np.flatnonzero(~np.isnan(tau))
    y_tr, W, Y, y_te = trials.slices("hearing", rows[:50], rows[50:])
    assert set(np.unique(y_te)) <= {0.0, 0.5, 1.0}
    assert np.allclose(2 * y_te - 1, tau[rows[50:]])
    s = gr.score_predictions(np.full(len(y_te), 0.5), np.full(len(y_te), 0.5), y_te)
    assert s["pehe_paper"] == pytest.approx(np.sqrt(np.mean(tau[rows[50:]] ** 2)))   # predicting no effect
    g = tr.RuleTrials("volume_graded", labels, "receptor")
    tg, *_ = g.network("hearing")
    yg = (tg[rows] + 1) / 2
    perfect = gr.score_predictions(yg, 1 - yg, yg)                  # p1 - p0 = tau exactly
    assert perfect["pehe_paper"] == pytest.approx(0.0, abs=1e-12)
    assert perfect["prescriptive_balacc"] == pytest.approx(1.0)


def test_rule_refusals():
    labels = _labels(coverage=False)
    Z = _Z(labels)
    with pytest.raises(ValueError, match="randomised allocation"):
        _eval(gr, labels, Z, rule="volume_graded", scenario=gr.HEADLINE_SCENARIOS["location_bias"])
    with pytest.raises(ValueError, match="TE 1, RE 0"):
        _eval(gr, labels, Z, rule="null", scenario=gr.HEADLINE_SCENARIOS["noisy_te050"])
    with pytest.raises(ValueError, match="unknown trial rule"):
        _eval(gr, labels, Z, rule="volume_sharp")
    with pytest.raises(ValueError, match="coverage columns"):
        _eval(gr, labels, Z, rule="coverage_s4")
