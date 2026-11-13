"""Brief 13 analysis 2 (second rule family): tables and the reading fixed in advance. Aggregates only.

Input: the per-estimator CSVs of b13_rules.py (rows per rule, replicate, pseudo-fold, estimator).
A replicate's value is the mean over its 10 pseudo-folds (and over the 3 seeds of the final model). Per rule:
mean over the 32 replicates and its SE (SD / sqrt 32). Replicates of one rule measure sampling noise only; they
are not 32 mechanisms. Paired differences over the 32 replicates (common random numbers), t with 31 df.
Nearly vanishes (fixed in advance): for that rule, rung e minus rung a is at most 0.04, and at most one fifth of
the same span for the coverage rule in analysis 1 (0.2316, a1_ladder.csv).
Reading: if the span e - a nearly vanishes, the gap belongs to the benchmark's rule; otherwise the encoder limits
in general.
Null rule: per row, does the test-side mean of tau_hat differ from 0 by more than 2 SE (SE = tau_hat_sd /
sqrt(n_test))? Share of rows per estimator, and the RMS of tau_hat (sqrt(mean^2 + SD^2)), averaged over rows.
Usage: a2_tables.py INDIR OUTDIR
"""
import glob, os, sys
import numpy as np, pandas as pd
from scipy import stats

IN, OUT = sys.argv[1:3]
A1_SPAN = 0.2316
NAMES = {"oracle_a": "rung a (true quantity, TabPFN reg)", "oracle_e": "rung e (latents, TabPFN reg)",
         "logistic_regression|two": "LR-T", "logistic_regression|one": "LR-S", "extra_trees|two": "ET-T",
         "extra_trees|one": "ET-S", "tabpfn|one": "TabPFN-S", "tabpfn|two": "TabPFN-T",
         "causalpfn|in_context": "CausalPFN", "dr|in_context": "DR", "pfn|in_context": "final (3 seeds)"}

d = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]).assign(tag=os.path.basename(f)[6:-4]) for f in sorted(glob.glob(os.path.join(IN, "rules_*.csv")))])
d["name"] = d.estimator.map(NAMES)
fold = d.groupby(["name", "tag", "rule", "replicate"]).pehe.mean()                    # mean over pseudo-folds
rep = fold.groupby(["name", "rule", "replicate"]).mean().unstack("name")              # final: mean over 3 seeds
z = d[d.tag == "oracle_a"].groupby(["rule", "replicate"]).pehe_no_effect.mean()
rep["no effect"] = z
seeds = d[d.name == "final (3 seeds)"].groupby(["tag", "rule", "replicate"]).pehe.mean()


def paired(x, y):
    v = (x - y).dropna(); n = len(v); se = v.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(0.975, n - 1)
    p = 2 * stats.t.sf(abs(v.mean() / se), n - 1) if se > 0 else np.nan
    return v.mean(), v.mean() - t * se, v.mean() + t * se, p, n


rows = []
for rule in rep.index.get_level_values(0).unique():
    r = rep.loc[rule]
    for est in r.columns:
        x = r[est].dropna()
        row = dict(rule=rule, estimator=est, replicates=len(x), pehe_mean=x.mean(), se=x.std(ddof=1) / np.sqrt(len(x)),
                   seeds="0,1,2" if est.startswith("final") else ("-" if est == "no effect" else "0"))
        if est != NAMES["oracle_e"]:
            m, lo, hi, p, n = paired(r[est], r[NAMES["oracle_e"]]); row.update(diff_vs_e=m, ci_lo=lo, ci_hi=hi, p=p)
        rows.append(row)
t = pd.DataFrame(rows)
span = []
for rule in rep.index.get_level_values(0).unique():
    if rule == "null":
        continue
    r = rep.loc[rule]
    m, lo, hi, p, n = paired(r[NAMES["oracle_e"]], r[NAMES["oracle_a"]])
    span.append(dict(rule=rule, rung_a=r[NAMES["oracle_a"]].mean(), rung_e=r[NAMES["oracle_e"]].mean(), span_e_minus_a=m,
                     ci_lo=lo, ci_hi=hi, p=p, replicates=n, share_of_a1_span=m / A1_SPAN,
                     nearly_vanishes=bool(m <= 0.04 and m <= A1_SPAN / 5)))
span = pd.DataFrame(span)

nul = d[d.rule == "null"].copy()
nul["se"] = nul.tau_hat_sd / np.sqrt(nul.n_test)
nul["reports_effect"] = (nul.tau_hat_mean.abs() > 2 * nul.se)
nul["rms"] = np.sqrt(nul.tau_hat_mean ** 2 + nul.tau_hat_sd ** 2)
nt = nul[~nul.name.str.startswith("rung")].groupby("name").agg(rows=("pehe", "size"), share_reports_effect=("reports_effect", "mean"),
                                                                 rms_tau_hat=("rms", "mean"), mean_tau_hat=("tau_hat_mean", "mean"))

os.makedirs(OUT, exist_ok=True)
t.to_csv(os.path.join(OUT, "a2_rules.csv"), index=False)
span.to_csv(os.path.join(OUT, "a2_span.csv"), index=False)
nt.to_csv(os.path.join(OUT, "a2_null_rule.csv"))
long = rep.stack().rename("pehe").reset_index().rename(columns={"name": "estimator"})
for (tag, rule, r_), v in seeds.items():
    long.loc[len(long)] = dict(rule=rule, replicate=r_, estimator=f"final seed {tag[-1]}", pehe=v)
long.to_csv(os.path.join(OUT, "a2_per_replicate.csv"), index=False)

pd.set_option("display.width", 220)
print(t.pivot(index="estimator", columns="rule", values="pehe_mean").round(4).to_string())
print(t.pivot(index="estimator", columns="rule", values="se").round(4).to_string())
print(span.round(4).to_string(index=False))
print(nt.round(4).to_string())
n_v = int(span.nearly_vanishes.sum())
print(f"READING: the span e - a nearly vanishes for {n_v} of {len(span)} rules: "
      + ", ".join(f"{r.rule} {r.span_e_minus_a:+.4f}" for r in span.itertuples()))
