"""Request of 13 Nov (Cesar), item 3.3-3.4: rung d of analysis 1 with Brainnetome-246, beside rungs c and e.

Same trials, folds, metric (pehe_paper), learners and paired test as a1_tables.py (16 deficits on the mean of the
splits, t df 15). Well below rung e: closes at least half of the span e - a, and the paired 95 % interval of
x - e lies wholly below -0.02. Reading (fixed): applied to TabPFN-3.5 as S-learner on the 246 coverages, fitted to
outcomes. No CausalPFN row: it takes at most 99 features. Aggregates only.
    a1d_bn_tables.py OUTDIR
"""
import glob, os, sys
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.expanduser("~/ncp_b13/src"))
from neurocausalpfn.prior.giles_replica import DEFICIT_NAMES

OUT = sys.argv[1]
B = os.path.expanduser("~/p2_bcb/brief13")
PANEL = {"LR_T": "logistic_regression|two", "ET_T": "extra_trees|two", "TabPFN_S": "tabpfn|one",
         "TabPFN_T": "tabpfn|two", "DR": "dr|in_context"}


def results(label):
    out = []
    for f in sorted(glob.glob(os.path.join(B, "val", label, "*", "replica", "**", "replica_results.csv"), recursive=True)):
        d = pd.read_csv(f); d["split"] = f.split(os.sep)[len(os.path.join(B, "val", label).split(os.sep))]
        d["est"] = d.classifier + "|" + d.learner; out.append(d)
    return pd.concat(out)


def oracle(tag):
    o = pd.read_csv(os.path.join(B, "a1", "oracle", f"oracle_cells_{tag}.csv"), dtype={"n": str}); o = o[o.n == "all"]
    o["deficit"] = [DEFICIT_NAMES[k - 1] for k in o.network]
    return o.groupby(["split", "deficit"]).pehe.mean()


def paired(x, ref):
    d = (x - ref).dropna(); n = len(d); se = d.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(0.975, n - 1)
    return d.mean(), d.mean() - t * se, d.mean() + t * se, 2 * stats.t.sf(abs(d.mean() / se), n - 1), n


series = {("d (Brainnetome-246)", "true effect", "TabPFN_reg"): oracle("d_bn246_reg")}
p = results("a1_d_bn246_panel")
for nm, e in PANEL.items():
    if (p.est == e).any():
        series[("d (Brainnetome-246)", "outcomes", nm)] = p[p.est == e].groupby(["split", "deficit"]).pehe_paper.mean()
e_ref = oracle("e_latents_reg").unstack(0).mean(1); a_ref = oracle("a_cov2_reg").unstack(0).mean(1)
span = float(e_ref.mean() - a_ref.mean())
rows, long = [], []
lad = pd.read_csv(os.path.join(B, "a1", "out", "a1_ladder.csv"))
for (rung, target, est), s in series.items():
    m = s.unstack(0); mm = m.mean(1); diff, lo, hi, pv, n = paired(mm, e_ref); closes = (e_ref.mean() - mm.mean()) / span
    rows.append(dict(rung=rung, target=target, estimator=est, trials=int(s.notna().sum()), pehe_receptor=m["receptor"].mean(),
                     pehe_genetics=m["genetics"].mean(), pehe_mean=mm.mean(), diff_vs_e=diff, ci_lo=lo, ci_hi=hi, p=pv,
                     n_pairs=n, share_of_span_closed=closes, well_below_e=bool(closes >= 0.5 and hi < -0.02), seeds="0"))
    for (sp, de), v in s.items():
        long.append(dict(rung=rung, target=target, estimator=est, split=sp, deficit=de, pehe=v))
t = pd.DataFrame(rows)
ref = lad[lad.rung.isin(["c", "d", "e"])].assign(rung=lambda x: x.rung.map({"c": "c (80 atoms)", "d": "d (10 vascular)", "e": "e (latents)"}))
both = pd.concat([ref, t], ignore_index=True)
os.makedirs(OUT, exist_ok=True)
t.to_csv(os.path.join(OUT, "a1d_bn246.csv"), index=False)
both.to_csv(os.path.join(OUT, "a1d_bn246_beside_c_e.csv"), index=False)
pd.DataFrame(long).to_csv(os.path.join(OUT, "a1d_bn246_per_trial.csv"), index=False)
pd.set_option("display.width", 220)
print(both[["rung", "target", "estimator", "trials", "pehe_receptor", "pehe_genetics", "pehe_mean", "diff_vs_e", "ci_lo", "ci_hi",
            "share_of_span_closed", "well_below_e"]].round(4).to_string(index=False))
r = t[(t.target == "outcomes") & (t.estimator == "TabPFN_S")].iloc[0]
print(f"span e - a {span:.4f}. READING: TabPFN-S on 246 coverages (outcomes) {r.pehe_mean:.4f} vs e {e_ref.mean():.4f}; "
      f"closes {r.share_of_span_closed:.2f}; diff {r.diff_vs_e:+.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] -> "
      + ("well below: regional features help even when the atlas does not define the effect" if r.well_below_e
         else "not well below: the gain of rung c came from using the atlas that defines the effect"))
