"""Toy-prior scoring (job J's scorer, with the controls of 18 Dec 2026).

For each of N fixed evaluation trials (seed 2000, never a training seed):
- PEHE of the exact Bayes estimate (the floor on this prior);
- PEHE of an estimator and its squared distance to the Bayes estimate;
- PEHE of "no effect" (CATE 0) for scale.
Estimators (--estimator):
- pfn        the network of --ckpt, through pfn.estimator.PFNEstimator;
- tabpfn_s   TabPFN as an S-learner (one model, the arm as a column);
- tabpfn_t   TabPFN as a T-learner (one model per arm);
- none       only the Bayes and no-effect rows (a CPU check).
Rows: trial, n, g, pehe_bayes, pehe_zero, pehe_net, mse_net_vs_bayes.
Summary: mean PEHE and PEHE^2 of each, the gap mean(PEHE^2_net) -
mean(PEHE^2_bayes) with a t interval over trials, the mean squared distance
to the Bayes estimate (equal to the gap in expectation), the share of the
recoverable squared error that is recovered, and the same by tercile of the
context size. No patient data: the trials are simulated.

  python scripts/toy_prior/score_toy.py --d 50 --estimator pfn --ckpt OUT/pfn.pt --out rows.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from neurocausalpfn.prior.toy_exact import ToyExactPrior, eval_trials, pehe  # noqa: E402


def t975(df: int) -> float:
    from scipy.stats import t
    return float(t.ppf(0.975, df))


def mean_ci(x):
    x = np.asarray(x, float)
    m = float(x.mean())
    h = t975(len(x) - 1) * float(x.std(ddof=1)) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
    return m, m - h, m + h


class TabPFNLearner:
    """TabPFN as an S- or a T-learner on one trial; returns (p1, p0)."""

    def __init__(self, kind: str, device: str = "cuda", n_estimators: int = 8, seed: int = 0):
        from tabpfn import TabPFNClassifier
        import tabpfn

        self.kind, self.info = kind, {"tabpfn": tabpfn.__version__, "n_estimators": n_estimators, "device": device}
        self.make = lambda: TabPFNClassifier(device=device, n_estimators=n_estimators, random_state=seed,
                                             ignore_pretraining_limits=True)

    def _p1(self, X, y, Xq):
        if len(np.unique(y)) < 2:                     # one class only: the model cannot be fitted
            return np.full(len(Xq), float(y[0]))
        m = self.make().fit(X, y.astype(int))
        return m.predict_proba(Xq)[:, list(m.classes_).index(1)]

    def __call__(self, Xc, Tc, Yc, Xq):
        Xc, Xq = np.asarray(Xc, np.float32), np.asarray(Xq, np.float32)
        Tc, Yc = np.asarray(Tc), np.asarray(Yc)
        if self.kind == "s":
            Z = np.column_stack([Xc, Tc.astype(np.float32)])
            if len(np.unique(Yc)) < 2:
                p = np.full(len(Xq), float(Yc[0])); return p, p
            m = self.make().fit(Z, Yc.astype(int))
            k = list(m.classes_).index(1)
            one, zero = np.ones((len(Xq), 1), np.float32), np.zeros((len(Xq), 1), np.float32)
            return m.predict_proba(np.column_stack([Xq, one]))[:, k], m.predict_proba(np.column_stack([Xq, zero]))[:, k]
        return self._p1(Xc[Tc == 1], Yc[Tc == 1], Xq), self._p1(Xc[Tc == 0], Yc[Tc == 0], Xq)


def score(trials, prior: ToyExactPrior, est=None):
    rows = []
    for tr in trials:
        tau = tr["mu1"] - tr["mu0"]
        tb = prior.bayes_cate(tr["Xc"], tr["Tc"], tr["Yc"], tr["Xq"])
        r = dict(trial=tr["trial"], n=len(tr["Yc"]), g=tr["process"]["g"],
                 pehe_bayes=pehe(tb, tau), pehe_zero=pehe(0 * tau, tau))
        if est is not None:
            p1, p0 = est(tr["Xc"], tr["Tc"], tr["Yc"], tr["Xq"])
            tn = np.asarray(p1, float) - np.asarray(p0, float)
            r.update(pehe_net=pehe(tn, tau), mse_net_vs_bayes=float(np.mean((tn - tb) ** 2)))
        rows.append(r)
    return rows


def summary(rows):
    s = {"n_trials": len(rows)}
    for k in ("pehe_bayes", "pehe_zero", "pehe_net"):
        if k in rows[0]:
            s[f"mean_{k}2"] = mean_ci([r[k] ** 2 for r in rows])
            s[f"mean_{k}"] = mean_ci([r[k] for r in rows])
    if "pehe_net" in rows[0]:
        s["gap_pehe2"] = mean_ci([r["pehe_net"] ** 2 - r["pehe_bayes"] ** 2 for r in rows])
        s["mse_net_vs_bayes"] = mean_ci([r["mse_net_vs_bayes"] for r in rows])
        rec = s["mean_pehe_zero2"][0] - s["mean_pehe_bayes2"][0]
        s["share_recovered"] = 1.0 - s["gap_pehe2"][0] / rec if rec > 0 else float("nan")
    return s


def by_context_tercile(rows):
    n = np.array([r["n"] for r in rows])
    cuts = np.quantile(n, [1 / 3, 2 / 3])
    out = {}
    for name, m in (("short", n <= cuts[0]), ("middle", (n > cuts[0]) & (n <= cuts[1])), ("long", n > cuts[1])):
        sub = [r for r, keep in zip(rows, m) if keep]
        out[name] = dict(summary(sub), n_min=int(n[m].min()), n_max=int(n[m].max()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-trials", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2000)
    ap.add_argument("--d", type=int, default=50)
    ap.add_argument("--estimator", default="none", choices=["none", "pfn", "tabpfn_s", "tabpfn_t"])
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    prior = ToyExactPrior(d=a.d)
    est, info = None, {"estimator": a.estimator, "d": a.d, "seed": a.seed, "ckpt": a.ckpt}
    if a.estimator == "pfn":
        from neurocausalpfn.pfn.estimator import PFNEstimator
        est = PFNEstimator(a.ckpt, device=a.device, standardize=False, context_cap=0)
    elif a.estimator.startswith("tabpfn"):
        est = TabPFNLearner(a.estimator[-1], device=a.device)
        info.update(est.info)
    t0 = time.time()
    rows = score(eval_trials(a.n_trials, a.seed, d=a.d), prior, est)
    info["seconds"] = round(time.time() - t0, 1)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    s = dict(summary(rows), by_context_tercile=by_context_tercile(rows), run=info)
    json.dump(s, open(os.path.splitext(a.out)[0] + "_summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in s.items() if k != "by_context_tercile"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
