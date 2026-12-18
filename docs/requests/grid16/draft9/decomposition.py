"""Paper B's error decomposition over the scenario grid's cells. DRAFT 11, 18 Dec 2026, written for Cesar's decision
of 18 Dec 2026, 20:17 London (board): additions 1 to 3 and the reporting rule of his decision 3. CPU only: it reads
cell files (grid_run.py, stage cells), fits nothing and writes aggregates only.

Addition 1 and 2, the representation term. Rung e (M-e: the 50 latent variables of E1-bin -> the true effect, fitted
and scored out of fold on the pseudo-folds, without outcomes) is fitted in every cell that has an effect, beside the
truth-fed fit (M-a), the learners from outcomes and the final model: grid_run.run_cells plans it for every structure
but the null. So nothing is refitted here; check_rung_e() reports a cell where it is missing, and the step stops.

Per cell (rule) and trial (split, network), the mean squared effect error (MSE) over the trial's enrolled held-out
validation images, pseudo-folds pooled (sum of squared errors over the number of images, in the cells b13_oracle
keeps: training side enrols >= 15, held-out side >= 1), replicates and seeds averaged; a trial with fewer than 5
enrolled held-out images is blanked (grid_measures.trial_table's rules):

  no_effect           MSE of M-0, the error of predicting no effect = the spread of the true effects (mean tau^2)
  truth_fed           MSE of M-a (the true quantities -> tau)
  representation      MSE of M-e. It estimates the expected effect given the latents, E[tau | Z], with its own fitting
                      error, so it is an UPPER BOUND on what the representation loses: E[(tau - E[tau|Z])^2] <= MSE(M-e).
  estimation_<X>      MSE(X) - MSE(M-e), for every estimator X fitted on the latents (M-f1, M-T, M-K, M-f1N on NMF-50
                      is listed apart) and the final model (M-f2, the mean over its seeds of their errors; M-f2-ens, the
                      error of their mean effect). By construction MSE(X) = representation + estimation_<X> exactly; the
                      estimation term then holds M-e's fitting error with the opposite sign (a lower bound on it).
  outcomes            MSE(M-f1) - MSE(M-e): learning from one outcome per patient instead of the true effect
  estimator_swap      MSE(M-f2) - MSE(M-f1): the final model in place of TabPFN-3.5 as S-learner
  so that, for the final model, MSE(M-f2) = representation + outcomes + estimator_swap (Paper B's stacked bar).

Pooled as protocol section 5: the mean over the trials of each split, then the mean of the two splits. Shares (Cesar,
decision 3): each pooled term over the pooled no_effect of the same rule; absolute values beside them.

Addition 3, intervals: a paired bootstrap over the 32 trials. Each draw resamples, with replacement, the 16 networks
of each split (stratified, so a pooled mean keeps one half per split), and the same draw serves every cell,
estimator and term, so differences and shares are paired. Percentile intervals, 95 %, B = 10,000, seed 20261218.

Predictions 8 and 10, graded as registered (protocol section 6): PEHE as section 5 (grid_measures.trial_table), one
value per deficit = the mean of its two splits, paired t intervals at 95 % over the 16 deficits
(grid_measures.paired_t); supported, refuted or undecided as the protocol's table says.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess
import warnings
from typing import Dict, List, Sequence

import numpy as np

import grid_measures as gm
import rule_grid as rg

B_DEFAULT = 10_000
SEED_DEFAULT = 20261218
LEVEL = 0.95
FREE = ("M-0", "M-a", "M-a'", "M-e", "M-eN")
LATENT_LEARNERS = ("M-f1", "M-T", "M-K", "M-f2", "M-f2-ens")      # fitted on E1-bin's 50 latents
OTHER = ("M-b", "M-f1N")                                           # on the true quantities; on NMF-50
REFERENCE = "H-S0-T5-bin"
P8_OUTSIDE = ("H-S1-T5-bin", "H-S2-T5-bin", "H-S3-T5-bin", "H-S4-T5-bin")
P10_CELLS = ("C-graded-bin", "C-discrete-bin")
KEYS = ["cell", "estimator", "split", "network"]


# =========================================================================== reading
def cell_files(dirs: Sequence[str]) -> List[str]:
    """The result files of stage cells under each folder's cells/ (the anchor gate's files excluded)."""
    out = []
    for d in dirs:
        fs = sorted(glob.glob(os.path.join(d, "cells", "*_r*-*.csv.gz")))
        if not fs:
            raise SystemExit(f"{d}: no cell files under cells/")
        out += fs
    return out


def read_rows(files: Sequence[str]):
    """All cell rows of the files; a cell may come from one file only, and only the 49 cells of section 2.3."""
    import pandas as pd

    frames, seen = [], {}
    for f in files:
        d = pd.read_csv(f)
        for c in d.cell.unique():
            if c not in rg.CELL_BY_NAME:
                raise SystemExit(f"{f}: {c!r} is not one of the grid's 49 cells")
            if c in seen:
                raise SystemExit(f"cell {c} is in two files: {seen[c]} and {f}")
            seen[c] = f
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    key = KEYS + ["pseudo_fold", "replicate", "seed"]
    if d.duplicated(key).any():
        raise SystemExit(f"{int(d.duplicated(key).sum())} cell rows appear twice")
    return d


def check_rung_e(d) -> Dict[str, List[str]]:
    """Additions 1 and 2: rung e beside the truth-fed fit in every cell with an effect. Returns, per cell, the
    outcome-free fits it holds; stops if a cell with an effect lacks M-a or M-e."""
    have = d.groupby("cell").estimator.apply(lambda s: sorted(set(s))).to_dict()
    missing = [c for c, ests in have.items() if rg.CELL_BY_NAME[c].structure != "N"
               and not {"M-0", "M-a", "M-e"} <= set(ests)]
    if missing:
        raise SystemExit(f"rung e or the truth-fed fit is missing in {missing}: refit before decomposing")
    return have


# =========================================================================== per trial
def trial_mse(d):
    """(cell, estimator, split, network) -> MSE, with the kept-cell and blanking rules of grid_measures.trial_table."""
    d = d[(d.n_train_enrolled >= gm.MIN_TRAIN_ENROLLED) & (d.n >= 1)]
    g = d.groupby(KEYS + ["replicate", "seed"])[["sse", "n"]].sum().reset_index()
    g["mse"] = g.sse / g.n
    t = g.groupby(KEYS).agg(mse=("mse", "mean"), n=("n", "max")).reset_index()
    t.loc[t.n < gm.MIN_TEST_TRIAL, "mse"] = np.nan
    return t


def trial_terms(t):
    """Per (cell, split, network), the terms of the module docstring (absolute, in squared effect error)."""
    import pandas as pd

    w = t.pivot_table(index=["cell", "split", "network"], columns="estimator", values="mse", aggfunc="first")
    col = lambda k: w[k] if k in w.columns else pd.Series(np.nan, index=w.index)
    out = pd.DataFrame(index=w.index)
    out["no_effect"] = col("M-0")
    out["truth_fed"] = col("M-a")
    out["truth_fed_noisy"] = col("M-a'")
    out["representation"] = col("M-e")
    out["representation_nmf"] = col("M-eN")
    for x in LATENT_LEARNERS + OTHER:
        out[f"mse_{x}"] = col(x)
    for x in LATENT_LEARNERS:
        out[f"estimation_{x}"] = col(x) - col("M-e")
    out["estimation_M-f1N"] = col("M-f1N") - col("M-eN")
    out["estimation_M-b"] = col("M-b") - col("M-a")
    out["outcomes"] = col("M-f1") - col("M-e")
    out["estimator_swap"] = col("M-f2") - col("M-f1")
    return out.reset_index()


# =========================================================================== pooling and the bootstrap
def _split_matrix(terms, cells, cols):
    """Per split: the networks (sorted) and V [n_networks, n_cells * n_cols] of the per-trial terms."""
    mats = {}
    for s in rg.SPLITS:
        sub = terms[terms.split == s]
        nets = sorted(sub.network.unique())
        V = np.full((len(nets), len(cells) * len(cols)), np.nan)
        pos = {n: i for i, n in enumerate(nets)}
        for j, c in enumerate(cells):
            x = sub[sub.cell == c]
            for _, r in x.iterrows():
                V[pos[r.network], j * len(cols):(j + 1) * len(cols)] = r[cols].to_numpy(dtype=np.float64)
        mats[s] = (nets, V)
    return mats


def _pooled_from_counts(counts: Dict[str, np.ndarray], mats) -> np.ndarray:
    """Pooled means for each row of counts (draws x networks per split): weighted nan-mean per split, mean of the
    two splits. counts all ones = the pooled mean of the data."""
    per = []
    for s in rg.SPLITS:
        _, V = mats[s]
        ok = np.isfinite(V)
        num = counts[s] @ np.where(ok, V, 0.0)
        den = counts[s] @ ok.astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            per.append(np.where(den > 0, num / den, np.nan))
    return 0.5 * (per[0] + per[1])


def decompose(terms, n_boot: int = B_DEFAULT, seed: int = SEED_DEFAULT, level: float = LEVEL):
    """Pooled absolute terms and shares of no_effect per cell, each with a paired bootstrap interval over the 32
    trials. Returns (absolute, shares) frames: cell, term, value, lo, hi, receptor, genetics, trials."""
    import pandas as pd

    cells = sorted(terms.cell.unique(), key=lambda c: [x.name for x in rg.CELLS49].index(c))
    cols = [c for c in terms.columns if c not in ("cell", "split", "network")]
    mats = _split_matrix(terms, cells, cols)
    ones = {s: np.ones((1, len(mats[s][0]))) for s in rg.SPLITS}
    point = _pooled_from_counts(ones, mats)[0]
    rng = np.random.default_rng(seed)
    counts = {s: rng.multinomial(len(mats[s][0]), np.full(len(mats[s][0]), 1.0 / len(mats[s][0])), size=n_boot)
              .astype(np.float64) for s in rg.SPLITS}
    boot = _pooled_from_counts(counts, mats)                              # [n_boot, n_cells * n_cols]
    a = (1.0 - level) / 2.0
    k0 = cols.index("no_effect")
    rows_abs, rows_sh = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                        # a term missing in a cell: nan
        by_split = {s: np.nanmean(mats[s][1], axis=0) for s in rg.SPLITS}
    n_ok = sum(np.isfinite(mats[s][1]).sum(axis=0) for s in rg.SPLITS)
    for j, c in enumerate(cells):
        z = j * len(cols) + k0
        for k, name in enumerate(cols):
            i = j * len(cols) + k
            if not np.isfinite(point[i]):
                continue
            lo, hi = (np.nanquantile(boot[:, i], [a, 1 - a]) if np.isfinite(boot[:, i]).any() else (np.nan, np.nan))
            rows_abs.append(dict(cell=c, term=name, value=point[i], lo=lo, hi=hi,
                                 receptor=by_split["receptor"][i], genetics=by_split["genetics"][i],
                                 trials=int(n_ok[i])))
            if name != "no_effect" and point[z] > 0:
                with np.errstate(invalid="ignore", divide="ignore"):
                    sh = boot[:, i] / np.where(boot[:, z] > 0, boot[:, z], np.nan)
                slo, shi = np.nanquantile(sh, [a, 1 - a]) if np.isfinite(sh).any() else (np.nan, np.nan)
                rows_sh.append(dict(cell=c, term=name, share=point[i] / point[z], lo=slo, hi=shi))
    return pd.DataFrame(rows_abs), pd.DataFrame(rows_sh)


# =========================================================================== predictions 8 and 10, as registered
def _verdict(sup: bool, ref: bool) -> str:
    return "supported" if sup and not ref else ("refuted" if ref else "undecided")


def predictions(rows) -> List[Dict]:
    """P8 and P10 of protocol section 6, read as registered: PEHE per trial as section 5, per deficit the mean of
    the two splits, paired t at 95 % over the 16 deficits."""
    tr = gm.trial_table(rows.to_dict("records"))
    cells = set(tr.cell)
    nets = sorted(tr.network.unique())
    out = []
    need8 = (REFERENCE,) + P8_OUTSIDE
    if set(need8) <= cells:
        dv = gm.deficit_values(tr, "pehe", by=("cell", "estimator"))
        gap = lambda c: (gm.deficit_vector(dv, nets, cell=c, estimator="M-f2")
                         - gm.deficit_vector(dv, nets, cell=c, estimator="M-f1"))
        g_in = gap(REFERENCE)
        g_out = sum(gap(c) for c in P8_OUTSIDE) / len(P8_OUTSIDE)
        a_ = gm.paired_t(g_in)
        b_ = gm.paired_t(g_out, g_in)
        a_sup, a_ref = a_["hi"] < 0.02, a_["lo"] > 0.02
        b_sup, b_ref = b_["lo"] > 0, b_["hi"] < 0
        out.append(dict(prediction="P8a", quantity="PEHE M-f2 - M-f1 inside the prior (H-S0-T5, binary)",
                        **{k: a_[k] for k in ("mean", "lo", "hi", "n")}, boundary=0.02,
                        verdict=_verdict(a_sup, a_ref)))
        out.append(dict(prediction="P8b", quantity="gap outside (H-S1..S4-T5, binary, mean of the four) minus inside",
                        **{k: b_[k] for k in ("mean", "lo", "hi", "n")}, boundary=0.0,
                        verdict=_verdict(b_sup, b_ref)))
        out.append(dict(prediction="P8", quantity="(a) and (b)", mean=np.nan, lo=np.nan, hi=np.nan, n=a_["n"],
                        boundary=np.nan, verdict=_verdict(a_sup and b_sup, a_ref or b_ref)))
    else:
        out.append(dict(prediction="P8", verdict="not graded: cells missing " + " ".join(sorted(set(need8) - cells))))
    if set(P10_CELLS) <= cells:
        lad = gm.ladder_table(tr)
        dv = gm.deficit_values(lad, "L")
        x = gm.deficit_vector(dv, nets, cell=P10_CELLS[0]) - gm.deficit_vector(dv, nets, cell=P10_CELLS[1])
        r = gm.paired_t(x)
        out.append(dict(prediction="P10", quantity="L graded - L discrete (rule C, binary)",
                        **{k: r[k] for k in ("mean", "lo", "hi", "n")}, boundary=0.0,
                        verdict=_verdict(r["hi"] < 0, r["lo"] > 0)))
    else:
        out.append(dict(prediction="P10", verdict="not graded: cells missing "
                        + " ".join(sorted(set(P10_CELLS) - cells))))
    return out


# =========================================================================== main
def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cells-dir", nargs="+", required=True, help="folders whose cells/ hold the cell files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=B_DEFAULT)
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    a = ap.parse_args(argv)
    here = os.path.dirname(os.path.abspath(__file__))
    files = cell_files(a.cells_dir)
    rows = read_rows(files)
    have = check_rung_e(rows)
    terms = trial_terms(trial_mse(rows))
    absolute, shares = decompose(terms, a.boot, a.seed)
    preds = predictions(rows)
    os.makedirs(a.out, exist_ok=True)
    terms.to_csv(os.path.join(a.out, "decomposition_by_trial.csv"), index=False)
    absolute.to_csv(os.path.join(a.out, "decomposition_absolute.csv"), index=False)
    shares.to_csv(os.path.join(a.out, "decomposition_shares.csv"), index=False)
    pd.DataFrame(preds).to_csv(os.path.join(a.out, "predictions_8_10.csv"), index=False)
    commit = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    prov = dict(stage="decomposition", commit=commit, code_md5={f: _md5(os.path.join(here, f))
                for f in ("decomposition.py", "grid_measures.py", "rule_grid.py")},
                inputs={f"{os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(f))))}/cells/{os.path.basename(f)}": _md5(f) for f in files},
                cells=sorted(have), cells_missing=sorted(set(rg.CELL_BY_NAME) - set(have)), boot=a.boot,
                seed=a.seed, level=LEVEL, numpy=np.__version__, pandas=pd.__version__,
                note="the representation term is an upper bound (rung e carries its own fitting error)")
    json.dump(prov, open(os.path.join(a.out, "provenance_decomposition.json"), "w"), indent=1)
    print(json.dumps({"cells": len(have), "missing": len(prov["cells_missing"]),
                      "predictions": {p["prediction"]: p["verdict"] for p in preds}}))


if __name__ == "__main__":
    main()
