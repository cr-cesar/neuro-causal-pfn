"""Scenario grid, Brief 19 task 5: the performance measures (protocol section 5; section 9, needs 5 and 6). DRAFT 2,
auditor, 24 Nov 2026 (draft 1 with the second check's points). Not run on real data.

Unit of computation: one (cell, estimator, trial, pseudo-fold, replicate, seed) "cell row", holding the PEHE of the
enrolled held-out images and the sums from which the other measures are built. No row names a patient; rows are
aggregates over a pseudo-fold's enrolled held-out images (median 32, R from the C0 run).

Aggregation of PEHE as b13_oracle.py (3dac4f6) aggregates run 1 (as quoted in draft3/plugin_reading.py lines 15-19):
  a cell is kept if the training side enrols at least 15 and the held-out side at least one;
  a trial's PEHE is the mean over its kept pseudo-folds; a split's the mean over its 16 trials; pooled the mean of
  the two splits. A trial with fewer than 5 enrolled held-out images in its kept cells is blanked.
Replicates and seeds are averaged inside the trial, after the pseudo-folds.

Measures (numbering of section 5):
 1 PEHE                      RMSE of tau_hat against tau
 2 L, normalised loss        (PEHE_e - PEHE_a) / PEHE_0, per trial; per deficit the mean of the two splits' ratios
 3 outcome cost              (PEHE_f - PEHE_e) / PEHE_0 and (PEHE_b - PEHE_a) / PEHE_0
 4 bound                     sqrt(max(0, PEHE_f^2 - PEHE_e^2)) per trial
 5 band share                share of squared error from patient-trials whose nearer half has |c - t_h| / t_h in a
                             band; bands of coverage_diagnostic.py (69250c3) BINS; the first is t +- t/4
 7 invented effect           mean |tau_hat| where tau = 0; under the null rule the RMS of tau_hat (= PEHE)
 8 policy regret             E[|tau| 1{wrong side}] + 1/2 E[|tau| 1{|tau_hat| < 1e-6}], and over E|tau|
 9 calibration               slope of tau on tau_hat over a trial's held-out sides (the ten pseudo-folds pooled);
                             mean tau - mean tau_hat
Regret, calibration, band share, invented effect and the plain wrong-side share are pooled over a trial's ten
held-out sides (sums), while PEHE is the mean of the pseudo-fold values, as run 1.
Measures 6 (statistic C of the scoring pass, overall and in the band) and 10 exist on the scoring-pass branch on
siena; they are reported without a reading and are not rebuilt here. The column ``wrong_side_all`` (sign of tau_hat
against the sign of tau where tau is not 0, ties excluded) is a plain share, not statistic C.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, Optional

import numpy as np

SPLITS = ("receptor", "genetics")
MEASURES = ["pehe", "pehe0", "regret", "regret_rel", "calib_slope", "calib_offset", "invented", "wrong_side_all"]
BINS = [(0.0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, np.inf)]   # |c - t| / t, coverage_diagnostic.py
TIE = 1e-6
MIN_TRAIN_ENROLLED = 15
MIN_TEST_TRIAL = 5
MC_TARGET = 0.0015                                     # section 2.4: target Monte Carlo SE of a cell's mean PEHE
N_TRIALS = 32


def small(n):
    """Counts under 5 are written '<5' in every table that leaves the scorer."""
    return "<5" if 0 < n < 5 else int(n)


def band_index(rel_dist) -> np.ndarray:
    """Index into BINS of each patient-trial's relative distance to the cut (nan -> -1)."""
    d = np.asarray(rel_dist, dtype=np.float64)
    out = np.full(d.shape, -1, dtype=np.int64)
    for b, (lo, hi) in enumerate(BINS):
        out[(d >= lo) & (d < hi)] = b
    return out


def rel_distance(cov_a, cov_b, cut_a, cut_b) -> np.ndarray:
    """min over the two halves of |c_h - t_h| / t_h, t_h the half's exact cut round(t v) / v."""
    return np.minimum(np.abs(np.asarray(cov_a, float) - cut_a) / cut_a, np.abs(np.asarray(cov_b, float) - cut_b) / cut_b)


def cell_row(tau, tau_hat, band=None) -> Dict[str, float]:
    """Sums over one cell's enrolled held-out images. ``band``: BINS index per image (or None)."""
    tau = np.asarray(tau, dtype=np.float64)
    th = np.asarray(tau_hat, dtype=np.float64)
    if tau.shape != th.shape:
        raise ValueError("tau and tau_hat differ in shape")
    if not np.isfinite(th).all():
        raise ValueError("tau_hat holds a value that is not finite")
    e2 = (th - tau) ** 2
    a = np.abs(tau)
    tie = np.abs(th) < TIE
    wrong = (tau * th < 0) & ~tie
    zero = tau == 0
    row = dict(n=int(len(tau)), pehe=float(np.sqrt(e2.mean())), pehe0=float(np.sqrt((tau ** 2).mean())),
               sse=float(e2.sum()), s_tau=float(tau.sum()), s_th=float(th.sum()), s_tt=float((tau * th).sum()),
               s_th2=float((th ** 2).sum()), s_tau2=float((tau ** 2).sum()), s_abs=float(a.sum()),
               regret_wrong=float((a * wrong).sum()), regret_tie=float((a * tie).sum()),
               n_wrong=int((wrong & ~zero).sum()), n_nonzero=int((~zero).sum()),
               n_zero=int(zero.sum()), s_invented=float(np.abs(th[zero]).sum()))
    if band is not None:
        band = np.asarray(band)
        for b in range(len(BINS)):
            m = band == b
            row[f"sse_band{b}"] = float(e2[m].sum())
            row[f"n_band{b}"] = int(m.sum())
    return row


# --------------------------------------------------------------------------- trial level
def trial_table(rows):
    """Cell rows -> one row per (cell, estimator, split, network): PEHE as b13_oracle (mean over kept pseudo-folds,
    then over replicates and seeds), and the summed measures over the trial's held-out sides. ``rows``: dicts with
    cell, estimator, split, network, pseudo_fold, replicate, seed, n_train_enrolled and the keys of cell_row."""
    import pandas as pd

    d = pd.DataFrame(list(rows))
    if d.empty:
        return d
    d = d[(d.n_train_enrolled >= MIN_TRAIN_ENROLLED) & (d.n >= 1)].copy()
    keys = ["cell", "estimator", "split", "network"]
    # per (trial, replicate, seed): mean of the pseudo-fold PEHEs (b13_oracle), sums for the rest
    rk = keys + ["replicate", "seed"]
    sums = [c for c in d.columns if c.startswith(("s_", "sse", "n_", "regret_")) or c == "n"]
    sums = [c for c in sums if c != "n_train_enrolled"]
    g = d.groupby(rk)
    # min_count=1: a cell without band columns (V, P, N) gives a missing band share, not a false 0
    rep = g.agg(pehe=("pehe", "mean"), pehe0=("pehe0", "mean"), folds=("pehe", "size")).join(g[sums].sum(min_count=1))
    rep = rep.reset_index()
    rep["regret"] = (rep.regret_wrong + 0.5 * rep.regret_tie) / rep.n
    rep["regret_rel"] = (rep.regret_wrong + 0.5 * rep.regret_tie) / rep.s_abs.where(rep.s_abs > 0)
    mt, mh = rep.s_tau / rep.n, rep.s_th / rep.n
    var_h = rep.s_th2 / rep.n - mh ** 2
    rep["calib_slope"] = ((rep.s_tt / rep.n - mt * mh) / var_h.where(var_h > 1e-12))
    rep["calib_offset"] = mt - mh
    rep["invented"] = rep.s_invented / rep.n_zero.where(rep.n_zero > 0)
    rep["wrong_side_all"] = rep.n_wrong / rep.n_nonzero.where(rep.n_nonzero > 0)
    bands = [c for c in rep.columns if c.startswith("sse_band")]
    for c in bands:
        rep["share_" + c[4:]] = rep[c] / rep.sse.where(rep.sse > 0)
    measures = MEASURES + ["share_" + c[4:] for c in bands]
    gt = rep.groupby(keys)
    out = gt[measures].mean()
    out["replicates"] = gt.replicate.nunique()
    out["seeds"] = gt.seed.nunique()
    out["folds"] = gt.folds.max()
    out["n_test_enrolled"] = gt.n.max()               # held-out enrolled of the kept cells (same in every replicate)
    # Monte Carlo SE alone: SD over replicates (of the seed mean) / sqrt(R)
    by_r = rep.groupby(keys + ["replicate"]).pehe.mean().reset_index()
    sd = by_r.groupby(keys).pehe.std(ddof=1)
    out["mc_se"] = sd / np.sqrt(out["replicates"])
    out["mc_sd"] = sd
    out = out.reset_index()
    out.loc[out.n_test_enrolled < MIN_TEST_TRIAL, measures] = np.nan
    return out


def pooled(trials, measure="pehe"):
    """Split means over trials, pooled = mean of the two splits (b13_oracle)."""
    rows = []
    for (cell, est), g in trials.groupby(["cell", "estimator"]):
        by_split = g.groupby("split")[measure].mean()
        rows.append(dict(cell=cell, estimator=est, measure=measure,
                         receptor=float(by_split.get("receptor", np.nan)),
                         genetics=float(by_split.get("genetics", np.nan)),
                         pooled=float(by_split.reindex(list(SPLITS)).mean()),
                         trials=int(g[measure].notna().sum()), blanked=int(g[measure].isna().sum())))
    import pandas as pd
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- ladder measures, per trial
def ladder_table(trials, a="M-a", e="M-e", f="M-f1", b="M-b", zero="M-0", e_alt=None, f_alt=None):
    """Per (cell, split, network): L, the two outcome costs and the bound (measures 2, 3, 4), from the trial PEHEs.
    The ratios are per trial; per deficit they are averaged over the two splits (deficit_table)."""
    import pandas as pd

    p = trials.pivot_table(index=["cell", "split", "network"], columns="estimator", values="pehe")
    out = pd.DataFrame(index=p.index)

    def col(k):
        return p[k] if k in p.columns else pd.Series(np.nan, index=p.index)

    p0 = col(zero).where(col(zero) > 0)
    out["L"] = (col(e) - col(a)) / p0
    out["cost_f_minus_e"] = (col(f) - col(e)) / p0
    out["cost_b_minus_a"] = (col(b) - col(a)) / p0
    out["bound"] = np.sqrt(np.maximum(0.0, col(f) ** 2 - col(e) ** 2))
    out["raw_loss"] = col(e) - col(a)
    if e_alt is not None:
        out["L_alt"] = (col(e_alt) - col(a)) / p0
        out["raw_loss_alt"] = col(e_alt) - col(a)
    if f_alt is not None:
        out["bound_alt"] = np.sqrt(np.maximum(0.0, col(f_alt) ** 2 - col(e_alt if e_alt else e) ** 2))
    for extra in ("M-f2", "M-T"):                       # the other estimators fitted to outcomes on E1-bin
        if extra in p.columns:
            out["bound_" + extra] = np.sqrt(np.maximum(0.0, col(extra) ** 2 - col(e) ** 2))
            out["cost_f_minus_e_" + extra] = (col(extra) - col(e)) / p0
    return out.reset_index()


def deficit_values(table, value, by=("cell",), extra_index=()):
    """Per deficit (network), the mean of the two splits of ``value``; a deficit missing a split is nan. Ratios
    (L, the costs) are per trial, so this is the mean of the two splits' ratios."""
    idx = list(by) + list(extra_index) + ["network"]
    w = table.pivot_table(index=idx, columns="split", values=value, aggfunc="mean", dropna=False)
    w = w.reindex(columns=list(SPLITS))
    return w.mean(axis=1, skipna=False).rename(value).reset_index()


def deficit_vector(dv, networks, **select):
    """One value per deficit as a Series indexed by the deficit names given (missing -> nan), so that two vectors
    are paired by deficit, never by position. ``dv``: a frame from deficit_values (column ``value`` or the measure
    name last); ``select``: column = value, e.g. cell="H-S0-T5-bin", measure="L"."""
    m = np.ones(len(dv), dtype=bool)
    for k, v in select.items():
        m &= (dv[k] == v).to_numpy()
    sub_ = dv[m].set_index("network")
    s = sub_["value"] if "value" in sub_.columns else sub_.iloc[:, -1]
    if s.index.duplicated().any():
        raise ValueError(f"more than one value per deficit for {select}")
    return s.reindex(list(networks)).astype(float)


def paired_t(x, y=None, level=0.95) -> Dict[str, float]:
    """Mean and t interval over the deficits of x (or of x - y). Two Series are aligned on their index (the deficit
    names) and must hold the same deficits; arrays are paired by position. 15 degrees of freedom for 16 deficits."""
    from scipy import stats
    import pandas as pd

    if y is not None and isinstance(x, pd.Series) and isinstance(y, pd.Series):
        if set(x.index) != set(y.index):
            raise ValueError("the two vectors hold different deficits")
        y = y.reindex(x.index)
    x = np.asarray(x, dtype=np.float64)
    d = x if y is None else x - np.asarray(y, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 2:
        return dict(mean=float(d.mean()) if n else np.nan, lo=np.nan, hi=np.nan, n=n)
    m, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(n))
    q = float(stats.t.ppf(0.5 + level / 2, n - 1))
    return dict(mean=m, lo=m - q * se, hi=m + q * se, n=n, se=se)


def mc_summary(trials):
    """Per (cell, estimator): the Monte Carlo SE alone (mean over trials of SD over replicates / sqrt R) next to the
    whole SE (SD over deficits / 4, built by the reader from deficit_values)."""
    import pandas as pd
    g = trials.groupby(["cell", "estimator"])
    return pd.DataFrame({"mc_se_mean_over_trials": g.mc_se.mean(), "replicates": g.replicates.max()}).reset_index()


# --------------------------------------------------------------------------- replicate rule (section 2.4)
def sigma_hat(trials, cell="H-S0-T5-bin", estimator="M-f1") -> float:
    """SD of one replicate's PEHE for TabPFN-3.5 S-learner in the anchor cell: the within-trial SD over replicates,
    pooled over trials (root mean of the variances), so that the Monte Carlo SE of the cell's mean PEHE over 32
    trials and R replicates is sigma / sqrt(32 R), as section 2.4 computes it."""
    g = trials[(trials.cell == cell) & (trials.estimator == estimator)]
    v = g.mc_sd.dropna() ** 2
    if v.empty:
        raise ValueError("sigma_hat needs at least two replicates in the anchor cell")
    return float(np.sqrt(v.mean()))


def reset_replicates(sigma: float, target: float = MC_TARGET, n_trials: int = N_TRIALS, lo=3, hi=10) -> int:
    """R = ceil((sigma / (target sqrt(32)))^2), between 3 and 10 (section 2.4)."""
    r = math.ceil((sigma / (target * math.sqrt(n_trials))) ** 2 - 1e-12)
    return int(min(hi, max(lo, r)))


# --------------------------------------------------------------------------- anchor gate (section 6)
ANCHOR_EXPECTED = {"M-a": 0.0096, "M-e": 0.2413, "M-f1": 0.2693, "M-f2": 0.2788}   # run 1, a1_ladder.csv


# Draft 9 (2 Dec 2026): Cesar, board rev 299: "Grid anchor: met for the mechanism. Write M-a's gap
# (0.009544 against 0.009646) beside it ... step 0's outputs stand." Rev 311 measured M-a's spread across
# device and dtype at 0.0001 to 0.0003 pooled. So M-a alone passes within 0.0003 of run 1's unrounded
# 0.009646; M-e, M-f1 and M-f2 still must equal run 1 to four decimals. The record names the decision.
ANCHOR_ACCEPTED = {"M-a": dict(run1=0.009646, tol=0.0003, by="Cesar, board rev 299; spread rev 311")}


def anchor_gate(pooled_pehe: Dict[str, float], expected=ANCHOR_EXPECTED, decimals=4, accepted=ANCHOR_ACCEPTED):
    """(passed, rows): each pooled PEHE of the anchor cell rounded to four decimals must equal run 1's,
    except an estimator in ``accepted``, which must lie within its tolerance of run 1's unrounded value."""
    rows, ok = [], True
    for k, v in expected.items():
        got = pooled_pehe.get(k, np.nan)
        fin = bool(np.isfinite(got))
        same = fin and round(float(got), decimals) == round(v, decimals)
        row = dict(estimator=k, expected=v, got=round(float(got), 6) if fin else None, equal=bool(same))
        if k in accepted and fin and not same:
            a = accepted[k]
            within = abs(float(got) - a["run1"]) <= a["tol"] + 1e-12
            row.update(accepted_within=a["tol"], run1_unrounded=a["run1"], gap=round(float(got) - a["run1"], 6),
                       accepted_by=a["by"], passed_by_decision=bool(within))
            same = within
        ok &= bool(same)
        rows.append(row)
    return ok, rows
