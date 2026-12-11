"""The paired comparison used for every head-to-head on the virtual trial.

Two configurations scored on the same folds and test sets are compared trial
by trial (a trial is one network on one split; its PEHE is the mean over the
folds): the paired difference A - B, its mean, the 95 % t confidence interval
of that mean, the paired t-test p and the Wilcoxon signed-rank p, with n = the
trials where both are finite. This is the summary of
``scripts/paired_deficit_test.py`` (F31), moved here unchanged so that package
code can use it; the script re-exports it.

``split_mean`` gives the other form used for the headline (29 Oct): average
each network over the receptor and genetics splits first, then pair the 16
averages.
"""
import math
from typing import Dict

import numpy as np
import pandas as pd


def paired_summary(a: pd.Series, b: pd.Series, label_a: str = "A", label_b: str = "B") -> Dict[str, float]:
    from scipy import stats

    common = a.index.intersection(b.index)
    a, b = a.loc[common].astype(float), b.loc[common].astype(float)
    # a metric can be undefined for a deficit (balanced accuracy needs both
    # classes among the decidable patients): pair only the finite deficits and
    # report how many were left out, instead of letting one nan void the test
    finite = np.isfinite(a.to_numpy()) & np.isfinite(b.to_numpy())
    n_excluded = int((~finite).sum())
    a, b = a[finite], b[finite]
    d = (a - b).to_numpy()
    n = len(d)
    if n < 2:
        raise ValueError(f"need at least 2 common deficits, got {n}")
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, n - 1))
    t_stat, t_p = stats.ttest_rel(a.to_numpy(), b.to_numpy())
    try:
        w_stat, w_p = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    except ValueError:            # all differences zero
        w_stat, w_p = float("nan"), 1.0
    return {"label_a": label_a, "label_b": label_b, "n_deficits": int(n), "n_excluded_nan": n_excluded,
            "mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "diff_mean": mean, "diff_ci_low": mean - tcrit * se, "diff_ci_high": mean + tcrit * se,
            "diff_sd": sd, "n_a_lower": int((d < 0).sum()), "n_b_lower": int((d > 0).sum()),
            "paired_t": float(t_stat), "paired_t_p": float(t_p),
            "wilcoxon_w": float(w_stat), "wilcoxon_p": float(w_p)}


def split_mean(per_trial: pd.DataFrame, column: str) -> pd.Series:
    """``column`` averaged over the splits of each deficit (``per_trial`` has
    columns split, deficit, column). A deficit missing or undefined in either
    split is nan, so ``paired_summary`` leaves it out and counts it."""
    wide = per_trial.pivot_table(index="deficit", columns="split", values=column, aggfunc="mean")
    return wide.mean(axis=1, skipna=False)
