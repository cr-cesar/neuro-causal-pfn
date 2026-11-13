"""Brief 13 analysis 4 (system against system): tables and the reading fixed in advance. Aggregates only.

Input: the per-(split, deficit, pseudo-fold) rows of b13_system.py (sys_<cell>_<split>.csv), one cell per scenario.
A trial is one (split, deficit): mean over the 10 pseudo-folds. Paired tests over the 16 deficits on the mean of
the splits (t, df 15); Holm over the 2 cells.
Leads: lowest mean PEHE in the cell, system - best candidate <= -0.02, Holm p < 0.05.
Reading fixed in advance: if the system does not lead, the doubly robust risk stays as a score only.
Also: Kendall tau between the DR risk and the true PEHE of the 5 candidates, per context, then the mean per trial
and over trials; the share of contexts in which the system picks the best candidate in hindsight.
Usage: a4_tables.py SYSDIR OUTDIR
"""
import glob, os, sys
import numpy as np, pandas as pd
from scipy import stats

SYS, OUT = sys.argv[1:3]
CANDS = ["final", "tabpfn_S", "tabpfn_T", "causalpfn", "dr"]
d = pd.concat([pd.read_csv(f).assign(cell=os.path.basename(f)[4:].rsplit("_", 1)[0])
               for f in sorted(glob.glob(os.path.join(SYS, "sys_*.csv")))])
d["kendall"] = [stats.kendalltau([r[f"risk_{c}"] for c in CANDS], [r[f"pehe_{c}"] for c in CANDS])[0]
                for _, r in d.iterrows()]
d["picked_best"] = d.pehe_system <= d.pehe_best_in_hindsight + 1e-12


def paired(a, b):
    v = (a - b).dropna(); n = len(v); se = v.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(0.975, n - 1)
    p = 2 * stats.t.sf(abs(v.mean() / se), n - 1) if se > 0 else np.nan
    return v.mean(), v.mean() - t * se, v.mean() + t * se, p, n


cols = ["system"] + CANDS + ["best_in_hindsight", "no_effect"]
rows, long = [], []
for cell, g in d.groupby("cell"):
    tr = g.groupby(["split", "deficit"])[[f"pehe_{c}" for c in cols]].mean()
    tr.columns = cols
    mos = tr.groupby("deficit").mean()
    best = min(CANDS, key=lambda c: mos[c].mean())
    for c in cols:
        r = dict(cell=cell, estimator=c, trials=int(tr[c].notna().sum()), pehe_receptor=tr[c].xs("receptor").mean(),
                 pehe_genetics=tr[c].xs("genetics").mean(), pehe_mean=mos[c].mean(),
                 seeds="0,1,2 (predictions averaged)" if c == "final" else "0")
        if c != "system":
            m, lo, hi, p, n = paired(mos["system"], mos[c])
            r.update(diff_system_minus=m, ci_lo=lo, ci_hi=hi, p=p)
        rows.append(r)
        for (sp, de), v in tr[c].items():
            long.append(dict(cell=cell, estimator=c, split=sp, deficit=de, pehe=v))
    m, lo, hi, p, n = paired(mos["system"], mos[best])
    rows.append(dict(cell=cell, estimator="system_vs_best_candidate", reference=best, diff_system_minus=m, ci_lo=lo,
                     ci_hi=hi, p=p, trials=n, system_lowest=bool(all(mos["system"].mean() < mos[c].mean() for c in CANDS))))
t = pd.DataFrame(rows)
cmp = t[t.estimator == "system_vs_best_candidate"].copy()
pv = cmp.p.to_numpy(); o = np.argsort(pv); m_ = len(pv)
adj = np.minimum(1, np.maximum.accumulate((m_ - np.arange(m_)) * pv[o]))
cmp["p_holm"] = np.nan; cmp.loc[cmp.index[o], "p_holm"] = adj
cmp["leads"] = cmp.system_lowest & (cmp.diff_system_minus <= -0.02) & (cmp.p_holm < 0.05)
t.loc[cmp.index, ["p_holm", "leads"]] = cmp[["p_holm", "leads"]]

sel = d.groupby("cell").agg(contexts=("chosen", "size"), picked_best_share=("picked_best", "mean"),
                            kendall_mean_over_contexts=("kendall", "mean"))
kt = d.groupby(["cell", "split", "deficit"]).kendall.mean().groupby("cell").agg(["mean", "std", "count"])
sel["kendall_mean_over_trials"] = kt["mean"]; sel["kendall_sd_over_trials"] = kt["std"]; sel["trials"] = kt["count"]
choice = d.groupby("cell").chosen.value_counts().unstack(fill_value=0)

os.makedirs(OUT, exist_ok=True)
t.to_csv(os.path.join(OUT, "a4_system.csv"), index=False)
pd.DataFrame(long).to_csv(os.path.join(OUT, "a4_per_trial.csv"), index=False)
sel.join(choice).to_csv(os.path.join(OUT, "a4_selection.csv"))
d.groupby(["cell", "split", "deficit"]).kendall.mean().rename("kendall_mean").reset_index().to_csv(
    os.path.join(OUT, "a4_kendall_per_trial.csv"), index=False)

pd.set_option("display.width", 220)
print(t.drop(columns=["system_lowest"], errors="ignore").round(4).to_string(index=False))
print(sel.join(choice).round(3).to_string())
n_lead = int(cmp.leads.sum())
print(f"READING: the system leads in {n_lead} of {len(cmp)} cells -> "
      + ("the DR risk can select" if n_lead else "the doubly robust risk stays as a score only"))
