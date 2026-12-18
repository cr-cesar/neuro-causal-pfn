import os
import sys

import numpy as np
from scipy.special import logsumexp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "toy_prior"))
from neurocausalpfn.prior.toy_exact import ToyExactPrior, eval_trials, pehe  # noqa: E402
from score_toy import by_context_tercile, score, summary  # noqa: E402
from train_toy import toy_config  # noqa: E402


def test_batch_has_the_cohort_keys_and_shapes():
    pr = ToyExactPrior(seed=1)
    out = pr.sample_batch(3, n_context=300)
    for k in ("Xc", "Tc", "Yc", "Xq", "Tq", "mu_q", "mu0", "mu1"):
        assert k in out
    assert out["Xc"].shape == (3, 300, 50) and out["Xq"].shape == (3, 64, 50)
    assert out["mu0"].shape == (3, 64) and len(out["processes"]) == 3
    assert set(np.unique(out["Yc"])) <= {0.0, 1.0} and set(np.unique(out["Tc"])) <= {0.0, 1.0}
    assert np.allclose(out["mu_q"], np.where(out["Tq"] == 1, out["mu1"], out["mu0"]))


def test_context_size_in_range_and_reproducible():
    a, b = ToyExactPrior(seed=7), ToyExactPrior(seed=7)
    ns = [a.context_size() for _ in range(200)]
    assert min(ns) >= 256 and max(ns) <= 3000
    assert ns == [b.context_size() for _ in range(200)]
    x, y = ToyExactPrior(seed=3).sample_batch(2), ToyExactPrior(seed=3).sample_batch(2)
    assert np.array_equal(x["Yc"], y["Yc"]) and np.array_equal(x["mu1"], y["mu1"])


def _mc_posterior_mean(pr, Xc, Tc, Yc, Xq, n_draws, rng):
    """Brute force: draw (g, p) from the prior, weight by the likelihood."""
    T, Y = Tc.astype(int), Yc
    lw, m0, m1 = np.empty(n_draws), np.empty((n_draws, len(Xq))), np.empty((n_draws, len(Xq)))
    for i in range(n_draws):
        g = 0 if rng.random() < pr.pi_null else int(rng.integers(1, pr.d + 1))
        p = rng.beta(pr.a, pr.b, size=(2, 2))
        if g == 0:
            p[:, 1] = p[:, 0]
        pi = p[T, pr.cell(Xc, g)]
        lw[i] = np.sum(Y * np.log(pi) + (1 - Y) * np.log1p(-pi))
        sq = pr.cell(Xq, g)
        m0[i], m1[i] = p[0, sq], p[1, sq]
    w = np.exp(lw - logsumexp(lw))
    return w @ m0, w @ m1, 1.0 / np.sum(w ** 2)


def test_exact_posterior_matches_brute_force():
    pr = ToyExactPrior(d=2, seed=0, pi_null=0.3)
    rng = np.random.default_rng(5)
    t = pr.sample_one(12)
    Xq = rng.standard_normal((6, 2))
    e0, e1 = pr.bayes_potential_outcomes(t["Xc"], t["Tc"], t["Yc"], Xq)
    b0, b1, ess = _mc_posterior_mean(pr, t["Xc"], t["Tc"], t["Yc"], Xq, 200_000, rng)
    assert ess > 5_000
    assert np.max(np.abs(e0 - b0)) < 0.01 and np.max(np.abs(e1 - b1)) < 0.01


def test_posterior_concentrates_on_the_true_structure():
    pr = ToyExactPrior(d=10, seed=11)
    for _ in range(5):
        t = pr.sample_one(20_000)
        g, p = t["process"]["g"], t["process"]["p"]
        if g == 0 or abs((p[1, 1] - p[0, 1]) - (p[1, 0] - p[0, 0])) < 0.15:
            continue                                     # structure only identifiable with a gap
        w = pr.posterior(t["Xc"], t["Tc"], t["Yc"])["weights"]
        assert w[g] > 0.99
        assert pehe(pr.bayes_cate(t["Xc"], t["Tc"], t["Yc"], t["Xq"]), t["mu1"] - t["mu0"]) < 0.03


def test_bayes_beats_plug_in_cell_means_on_average():
    pr = ToyExactPrior(d=5, seed=0)
    trials = eval_trials(300, seed=9, d=5, ctx_min=40, ctx_max=200)
    eb, ep = [], []
    for tr in trials:
        tau = tr["mu1"] - tr["mu0"]
        eb.append(np.mean((pr.bayes_cate(tr["Xc"], tr["Tc"], tr["Yc"], tr["Xq"]) - tau) ** 2))
        T, Y = tr["Tc"].astype(int), tr["Yc"]
        plug = np.mean(Y[T == 1]) - np.mean(Y[T == 0])  # constant effect, no subgroup
        ep.append(np.mean((plug - tau) ** 2))
    assert np.mean(eb) < np.mean(ep)


def test_score_rows_and_gap_with_bayes_as_the_network_is_zero():
    pr = ToyExactPrior(d=5)
    trials = eval_trials(20, seed=4, d=5, ctx_min=50, ctx_max=100)

    def est(Xc, Tc, Yc, Xq):
        m0, m1 = pr.bayes_potential_outcomes(Xc, Tc, Yc, Xq)
        return m1, m0
    rows = score(trials, pr, est)
    s = summary(rows)
    assert abs(s["gap_pehe2"][0]) < 1e-12 and s["mse_net_vs_bayes"][0] < 1e-20
    assert all(r["pehe_bayes"] <= r["pehe_zero"] + 0.5 for r in rows)


def test_small_problem_bayes_estimate_beats_no_effect():
    # the positive control has 5 covariates (6 structures); its exact answer is
    # computed by the same code and is far below predicting no effect
    pr = ToyExactPrior(d=5)
    rows = score(eval_trials(60, 2000, d=5), pr)
    assert np.mean([r["pehe_bayes"] ** 2 for r in rows]) < 0.1 * np.mean([r["pehe_zero"] ** 2 for r in rows])


def test_build_prior_hook_and_one_update_on_cpu(tmp_path):
    from neurocausalpfn.train.train_pfn import _build_prior, _context_length, run_pfn

    cfg = toy_config(5, "loguniform", 0, 4, str(tmp_path))
    cfg["device"] = "cpu"
    cfg["pfn"].update(d_model=32, n_layers=1, n_heads=2, context_min=32, context_max=64, n_query=8, batch_size=2)
    prior, d_x, flag = _build_prior(cfg)
    assert isinstance(prior, ToyExactPrior) and d_x == 5 and flag
    assert all(32 <= _context_length(cfg, it) <= 64 for it in range(50))
    held, _, _ = _build_prior(cfg, seed_offset=10_000)
    assert not np.array_equal(prior.sample_batch(1, 40)["Xc"], held.sample_batch(1, 40)["Xc"])
    cfg["save_at"] = [2]
    model, history = run_pfn(cfg)
    assert len(history) == 4 and np.isfinite(history[-1]["loss"])
    assert os.path.exists(tmp_path / "pfn.pt") and os.path.exists(tmp_path / "pfn_it2.pt")


def test_recipe_is_the_final_models():
    p = toy_config(50, "context", 0, 250000, "x")
    assert p["amp"] is False and p["prior"] == {"kind": "toy_exact", "d": 50, "augment": False}
    q = p["pfn"]
    assert (q["arch"], q["d_model"], q["n_layers"], q["n_bins"], q["batch_size"]) == ("linear", 256, 6, 256, 4)
    assert (q["context_min"], q["context_max"], q["n_query"], q["lr"]) == (256, 3000, 64, 2e-4)
    assert q["both_arms"] and q["cate_weight"] == 0.5 and (q["head_lo"], q["head_hi"]) == (-0.05, 1.05)


def test_summary_by_context_tercile_and_share_recovered():
    pr = ToyExactPrior()
    trials = eval_trials(30, 2000)
    rows = score(trials, pr, est=lambda Xc, Tc, Yc, Xq: (np.zeros(len(Xq)), np.zeros(len(Xq))))
    s = summary(rows)
    assert abs(s["share_recovered"]) < 1e-9            # predicting no effect recovers nothing
    t = by_context_tercile(rows)
    assert set(t) == {"short", "middle", "long"} and t["short"]["n_max"] <= t["long"]["n_min"]
