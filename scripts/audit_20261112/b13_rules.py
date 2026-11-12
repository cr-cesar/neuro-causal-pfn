"""Brief 13, C3 (analysis 2): a second rule family on the same lesions and validation pseudo-folds.

Effects set by lesion volume and by the centroid's coordinate on the first principal axis of the cohort's
centroids, each as
  - threshold: top third +1, bottom third -1, middle 0 (cohort tertiles);
  - graded: linear in the cohort rank, from -1 to +1;
plus a null rule (effect 0 for everybody). Cut points and ranks use every image of the listing (no outcome).
Expected outcome under A is 0.5 + tau / 2 and under B 0.5 - tau / 2; allocation is randomised (P(A) = 0.5);
outcomes are Bernoulli draws. A replicate r is a random subset of the listing of the median size of the 32
benchmark trials (enrolled images per split and network); pseudo-fold k scores it with training side
rest_k & subset and test side te_k & subset (extras_folds, clean context, as the scorer). Subsets, allocations and
the uniform draws behind the outcomes depend on (r, k) only, so the five rules share them (common random numbers).
Replicates of one rule measure sampling noise only; they are not 32 mechanisms.

Rungs: 'oracle_a' (the rule's quantity as the single feature, TabPFN regressor fitted to the true effect),
'oracle_e' (the 50 latents, same learner), and on outcomes with the latents (rung f): 'lr_et' (logistic
regression and extra trees, one- and two-model), 'tabpfn' (S and T), 'causalpfn', 'dr', 'pfn:<checkpoint>'.
The predictor of no effect is computed for every replicate. PEHE against tau on the test side; each row also
carries the mean and SD of the estimated effect over the test side.
Output: one CSV per estimator, rows per (rule, replicate, pseudo-fold, estimator); aggregates only.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

RULES = ("volume_threshold", "volume_graded", "centroid_threshold", "centroid_graded", "null")


def rule_quantities(vol, centroids):
    """The two quantities: lesion volume, and the coordinate on the first principal axis of the centroids."""
    c = np.asarray(centroids, float); c = c - c.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    return {"volume": np.asarray(vol, float), "centroid": c @ vt[0]}


def rule_effect(rule, q):
    """tau per image for a rule, from the cohort-level quantities ``q``."""
    if rule == "null":
        return np.zeros(len(q["volume"]))
    name, kind = rule.split("_")
    x = q[name]
    rank = np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)
    if kind == "graded":
        return 2.0 * rank / (len(x) - 1) - 1.0
    lo, hi = np.quantile(x, [1 / 3, 2 / 3])
    return np.where(x > hi, 1.0, np.where(x <= lo, -1.0, 0.0))


def draws(r, k, n):
    """Allocation (1 = A, P = 0.5) and the uniforms behind the outcomes of replicate r, pseudo-fold k: shared by
    every rule (common random numbers)."""
    rng = np.random.default_rng([13, r, k])
    return (rng.random(n) < 0.5).astype(int), rng.random(n)


def outcomes(tau, W, u):
    """Y ~ Bernoulli(0.5 + tau/2) under A and Bernoulli(0.5 - tau/2) under B, from the shared uniforms."""
    return (u < np.where(W == 1, 0.5 + tau / 2, 0.5 - tau / 2)).astype(int)


def spread(t):
    """Mean and SD over the test side of the estimated effect (for the null rule: does an estimator report one)."""
    t = np.asarray(t, float)
    return {"tau_hat_mean": float(t.mean()), "tau_hat_sd": float(t.std(ddof=1)) if len(t) > 1 else 0.0}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rep", required=True, help="E13a fold*.npz folder")
    ap.add_argument("--labels", required=True, nargs=2, metavar=("RECEPTOR_CSV", "GENETICS_CSV"),
                    help="the scorer's cached labels of the listing (vol, centroids, enrolment)")
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--estimator", required=True)
    ap.add_argument("--replicates", type=int, default=32)
    ap.add_argument("--rules", nargs="+", default=list(RULES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args(argv)

    import pandas as pd
    from sklearn.preprocessing import StandardScaler

    from ncpfold.folds import load_groups
    from ncpfold.score import extras_folds, extras_mask, make_pfn_estimator
    from neurocausalpfn.prior import giles_replica as gr

    files = sorted(glob.glob(os.path.join(glob.escape(a.images_dir), "*.nii*")))
    names = [os.path.basename(f) for f in files]
    groups = load_groups(a.groups)
    labs = [pd.read_csv(p) for p in a.labels]
    for lab in labs:
        if [os.path.basename(str(f)) for f in lab["filename"]] != names:
            sys.exit("a labels file does not follow the image listing")
    q = rule_quantities(labs[0]["vol"], labs[0][["centroid_x", "centroid_y", "centroid_z"]])
    sizes = [int(((lab[f"{n}_W1"] == 1) | (lab[f"{n}_W0"] == 1)).sum()) for lab in labs for n in gr.DEFICIT_NAMES]
    size = int(np.median(sizes))
    taus = {r: rule_effect(r, q) for r in a.rules}

    stored = []
    for path in sorted(glob.glob(os.path.join(glob.escape(a.rep), "fold*.npz"))):
        with np.load(path, allow_pickle=False) as z:
            stored.append((int(z["fold"]), z["tr_idx"].copy(), z["te_idx"].copy(), z["Ztr"].copy()))
    stored.sort(key=lambda f: f[0])
    val = extras_folds([(tr, te) for _, tr, te, _ in stored], extras_mask(names, groups), names, groups,
                       context="clean")

    est, kind = a.estimator, a.estimator.split(":")[0]
    if kind in ("lr_et", "tabpfn"):
        if kind == "tabpfn":
            from neurocausalpfn.pfn.panel import register_panel
            register_panel(["tabpfn"], warm_up=False)
        cls = ["logistic_regression", "extra_trees"] if kind == "lr_et" else ["tabpfn"]
        fns = {f"{c}|{l}": (lambda X, W, Y, Xq, c=c, l=l:
                             (gr._fit_predict_one_model if l == "one" else gr._fit_predict_two_model)(X, W, Y, Xq, c))
               for c in cls for l in ("one", "two")}
    elif kind == "causalpfn":
        from neurocausalpfn.pfn.estimator import CausalPFNEstimator
        fns = {"causalpfn|in_context": CausalPFNEstimator()}
    elif kind == "dr":
        from neurocausalpfn.prior.dr_learner import make_tabpfn_dr
        fns = {"dr|in_context": make_tabpfn_dr(propensity=0.5)}
    elif kind == "pfn":
        fns = {"pfn|in_context": make_pfn_estimator(est.split(":", 1)[1])}
    elif kind in ("oracle_a", "oracle_e"):
        from tabpfn import TabPFNRegressor
        fns = None
        make = lambda: TabPFNRegressor(device="auto", n_estimators="auto", ignore_pretraining_limits=True, random_state=0)
    else:
        sys.exit(f"unknown estimator {est}")
    print(f"rules {a.rules}; replicates {a.replicates} of {size} images (median of {len(sizes)} benchmark trials); "
          f"estimator {est}", flush=True)

    rows, t0 = [], time.time()
    for r in range(a.replicates):
        subset = np.zeros(len(names), bool)
        subset[np.random.default_rng([13, r]).choice(len(names), size, replace=False)] = True
        for k, (rest, te_k) in enumerate(val):
            _, tr_k, _, Ztr_k = stored[k]
            pos = {int(i): p for p, i in enumerate(tr_k)}
            itr, ite = rest[subset[rest]], te_k[subset[te_k]]
            if len(itr) < gr.MIN_N or not len(ite):
                continue
            Xtr, Xte = Ztr_k[[pos[int(i)] for i in itr]], Ztr_k[[pos[int(i)] for i in ite]]
            Wd, u = draws(r, k, len(itr))
            for rule in a.rules:
                tau_tr, tau_te = taus[rule][itr], taus[rule][ite]
                Y = outcomes(tau_tr, Wd, u)
                base = {"rule": rule, "replicate": r, "pseudo_fold": k, "n_train": len(itr), "n_test": len(ite),
                        "pehe_no_effect": float(np.sqrt(np.mean(tau_te ** 2)))}
                if fns is None:
                    if kind == "oracle_a":
                        name = rule.split("_")[0] if rule != "null" else "volume"
                        Ftr, Fte = q[name][itr, None], q[name][ite, None]
                    else:
                        Ftr, Fte = Xtr, Xte
                    sc = StandardScaler().fit(Ftr)
                    if np.all(tau_tr == tau_tr[0]):
                        t = np.full(len(ite), tau_tr[0])
                    else:
                        t = make().fit(sc.transform(Ftr), tau_tr).predict(sc.transform(Fte))
                    rows.append({**base, "estimator": kind, "pehe": float(np.sqrt(np.mean((t - tau_te) ** 2))), **spread(t)})
                    continue
                for nm, fn in fns.items():
                    p1, p0 = fn(Xtr, Wd, Y, Xte)
                    t = np.asarray(p1, float).ravel() - np.asarray(p0, float).ravel()
                    rows.append({**base, "estimator": nm, "pehe": float(np.sqrt(np.mean((t - tau_te) ** 2))), **spread(t)})
        print(f"  replicate {r + 1}/{a.replicates} done ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(a.out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, f"rules_{a.tag}.csv"), index=False)
    print(df.groupby(["rule", "estimator"]).pehe.mean().unstack().round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
