"""Brief 13 analysis 5 (EXPLORATORY): the wide-prior checkpoints on the 20 weak-data cells of analysis 3.

Registered request: siena_request_analysis5_wide_prior.md (sha256 95dfec05...); decision note a5_decision_note.md
(commit 1a25a18), fixed before any score was opened. Exploratory: no number enters the tables of analyses 1-4.
Comparators are the stored rows of analysis 3 (final model 3 seeds, TabPFN-3.5 S and T, CausalPFN, no effect), not
rescored; the script checks that every comparison is paired on the same trials and draws.
Metric pehe_implied; a trial (split, deficit) is the mean over the 10 pseudo-folds, the 5 draws and the 3 seeds.
Paired tests over the 16 deficits on the mean of the splits (t, df 15); Holm over the 20 cells.
- leads: lowest mean PEHE among the variant, TabPFN-S, TabPFN-T, CausalPFN; variant - best rival <= -0.02; Holm p < 0.05
- worse than no effect: PEHE above the zero predictor's, paired 95 % interval excluding zero
- better / worse than the final model: variant - final <= -0.02 / >= +0.02, Holm p < 0.05 over the 20 cells
- MDD80: smallest difference detectable with 80 % power at alpha 0.05, two-sided, before correction
Predicted effect: per fold row, mean and SD of tau_hat over the query patients, exact from the stored group means
(n_pos, n_zero, n_neg, tau_hat_*) and mse_within; averaged over rows.
    a5_tables.py VALDIR OUTDIR VARIANT [VARIANT ...]     (e.g. F3, or F3 F4 F7 F8)
"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats

VAL, OUT, VARIANTS = sys.argv[1], sys.argv[2], sys.argv[3:]
SUB = "replica/E13a/E13a/seed0/disconnectome-extrasclean/replica_results.csv"
CELLS = {"ideal": (1.0, 0.0), "noisy_te075": (0.75, 0.25), "noisy_te050": (0.5, 0.5), "noisy_te025": (0.25, 0.75)}
CAPS = ["032", "064", "128", "256", "512"]; DRAWS = range(5)
INSIDE = {(c, k) for c in ("ideal", "noisy_te075", "noisy_te050") for k in (256, 512)}
SPEC = {"final": [(f"a3_{{c}}_cap{{cap}}_d{{d}}_final1M_s{s}", "pfn|in_context") for s in range(3)],
        "tabpfn_S": [("a3_{c}_cap{cap}_d{d}_tabpfn", "tabpfn|one")], "tabpfn_T": [("a3_{c}_cap{cap}_d{d}_tabpfn", "tabpfn|two")],
        "causalpfn": [("a3_{c}_cap{cap}_d{d}_causalpfn", "causalpfn|in_context")]}
for v in VARIANTS:
    SPEC[v] = [(f"a5_{{c}}_cap{{cap}}_d{{d}}_{v}_s{s}", "pfn|in_context") for s in range(3)]


def load(label):
    out = []
    for split in ("receptor", "genetics"):
        f = os.path.join(VAL, label, split, SUB)
        if not os.path.exists(f):
            return None
        d = pd.read_csv(f); d["split"] = split; d["est"] = d.classifier + "|" + d.learner
        out.append(d)
    return pd.concat(out)


def spread(x):
    """Per fold row: mean and SD of tau_hat over the query patients, from the group means and mse_within."""
    n = x.n_pos + x.n_zero + x.n_neg
    s = sum(x[f"n_{g}"] * x[f"tau_hat_{g}"].fillna(0) for g in ("pos", "zero", "neg"))
    m = s / n
    between = sum(x[f"n_{g}"] * (x[f"tau_hat_{g}"].fillna(0) - m) ** 2 for g in ("pos", "zero", "neg")) / n
    return m, np.sqrt(x.mse_within + between)


def paired(a, b):
    d = (a - b).dropna(); n = len(d); se = d.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(0.975, n - 1)
    p = 2 * stats.t.sf(abs(d.mean() / se), n - 1) if se > 0 else np.nan
    return d.mean(), d.mean() - t * se, d.mean() + t * se, p, (t + stats.t.ppf(0.80, n - 1)) * se, n


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m)
    adj[o] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o])); return adj


rows, long, spreads, missing, keys_ok = [], [], [], [], True
for cell, (te, re) in CELLS.items():
    for cap in CAPS:
        per, zero, seedv, keys = {}, None, {}, {}
        for name, specs in SPEC.items():
            vals = []
            for si, (pat, est) in enumerate(specs):
                sv = []
                for dr in DRAWS:
                    d = load(pat.format(c=cell, cap=cap, d=dr))
                    if d is None:
                        missing.append(pat.format(c=cell, cap=cap, d=dr)); continue
                    x = d[d.est == est]
                    keys.setdefault(dr, {})[name] = set(zip(x.split, x.deficit, x.fold, x.n_test))
                    sv.append(x.groupby(["split", "deficit"]).pehe_implied.mean())
                    if name in ("final",) + tuple(VARIANTS):
                        m, s = spread(x)
                        spreads.append(dict(cell=cell, context=int(cap), model=name, seed=si, draw=dr,
                                            tau_hat_mean=float(m.mean()), tau_hat_sd=float(s.mean())))
                    if zero is None:
                        z = np.sqrt((x.n_pos + x.n_neg) / x.n_test) * te * (1 - re)
                        zero = x.assign(z=z).groupby(["split", "deficit"]).z.mean()
                if sv:
                    v = pd.concat(sv, axis=1).mean(axis=1); vals.append(v)
                    if name in VARIANTS:
                        seedv[(name, si)] = v
            if vals:
                per[name] = pd.concat(vals, axis=1).mean(axis=1)
        for dr, kk in keys.items():                       # paired on the same trials, folds and test sides
            ref = kk.get("final")
            keys_ok &= all(v == ref for v in kk.values())
        per["no_effect"] = zero
        mos = {k: v.groupby("deficit").mean() for k, v in per.items()}
        for k, v in per.items():
            for (sp, de), x in v.items():
                long.append(dict(cell=cell, context=int(cap), model=k, seed="mean", split=sp, deficit=de, pehe=x))
        for (k, si), v in seedv.items():
            for (sp, de), x in v.items():
                long.append(dict(cell=cell, context=int(cap), model=k, seed=si, split=sp, deficit=de, pehe=x))
        for var in VARIANTS:
            if var not in mos:
                continue
            rivals = ["tabpfn_S", "tabpfn_T", "causalpfn"]
            best = min(rivals, key=lambda k: mos[k].mean())
            r = dict(cell=cell, efficacy=te, context=int(cap), inside_six=(cell, int(cap)) in INSIDE, model=var,
                     trials=int(per[var].notna().sum()), draws=5, seeds=3,
                     pehe_receptor=per[var].xs("receptor").mean(), pehe_genetics=per[var].xs("genetics").mean(),
                     pehe_mean=mos[var].mean(), best_rival=best, best_rival_pehe=mos[best].mean(),
                     final_pehe=mos["final"].mean(), no_effect_pehe=mos["no_effect"].mean(),
                     lowest=bool(all(mos[var].mean() < mos[k].mean() for k in rivals)))
            for ref, tag in ((best, "rival"), ("final", "final"), ("no_effect", "zero")):
                m, lo, hi, p, mdd, n = paired(mos[var], mos[ref])
                r.update({f"diff_{tag}": m, f"ci_lo_{tag}": lo, f"ci_hi_{tag}": hi, f"p_{tag}": p, f"mdd80_{tag}": mdd})
            rows.append(r)
t = pd.DataFrame(rows)
for var in VARIANTS:
    s = t.model == var
    t.loc[s, "p_holm_rival"] = holm(t.loc[s, "p_rival"]); t.loc[s, "p_holm_final"] = holm(t.loc[s, "p_final"])
t["leads"] = t.lowest & (t.diff_rival <= -0.02) & (t.p_holm_rival < 0.05)
t["worse_than_no_effect"] = (t.diff_zero > 0) & (t.ci_lo_zero > 0)
t["better_than_final"] = (t.diff_final <= -0.02) & (t.p_holm_final < 0.05)
t["worse_than_final"] = (t.diff_final >= 0.02) & (t.p_holm_final < 0.05)
sp = pd.DataFrame(spreads).groupby(["cell", "context", "model"])[["tau_hat_mean", "tau_hat_sd"]].mean().reset_index()

os.makedirs(OUT, exist_ok=True)
t.to_csv(os.path.join(OUT, "a5_wide_prior_exploratory.csv"), index=False)
pd.DataFrame(long).to_csv(os.path.join(OUT, "a5_per_trial_exploratory.csv"), index=False)
sp.to_csv(os.path.join(OUT, "a5_predicted_effect_exploratory.csv"), index=False)
print(f"missing labels: {len(set(missing))}; comparisons paired on identical trials, folds and test sides: {keys_ok}")
pd.set_option("display.width", 250)
cols = ["cell", "context", "model", "pehe_mean", "best_rival", "best_rival_pehe", "diff_rival", "p_holm_rival", "mdd80_rival",
        "final_pehe", "diff_final", "ci_lo_final", "ci_hi_final", "p_holm_final", "no_effect_pehe", "diff_zero", "ci_lo_zero",
        "leads", "worse_than_no_effect", "better_than_final", "worse_than_final"]
print(t[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print(sp.pivot_table(index=["cell", "context"], columns="model", values=["tau_hat_mean", "tau_hat_sd"], sort=False).round(3).to_string())
for var in VARIANTS:
    v = t[t.model == var]; ins = v[v.inside_six]
    print(f"\n{var} (EXPLORATORY): worse than no effect in {int(ins.worse_than_no_effect.sum())} of the six inside cells "
          f"({int(v.worse_than_no_effect.sum())} of 20); leads in {int(v.leads.sum())} of 20 "
          f"({int(ins.leads.sum())} inside); better than final in {int(v.better_than_final.sum())} of 20; "
          f"worse than final in {int(v.worse_than_final.sum())} of 20; ideal 256/512 worse than final: "
          f"{v[(v.cell == 'ideal') & v.context.isin([256, 512])].worse_than_final.tolist()}")
if len(VARIANTS) > 1:
    sg = t[t.inside_six].pivot_table(index=["cell", "context"], columns="model", values="diff_final")
    print("sign of variant - final in the six inside cells:\n", np.sign(sg).to_string())
