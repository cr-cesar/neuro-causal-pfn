"""Scenario grid of Brief 19 task 5: the runner for the cells of the grid (needs 3, 4, 5, 6, 8). DRAFT 1,
auditor, 24 Nov 2026 (DRAFT 8, 30 Nov: trial rows are run 1's again, every enrolled listing row; see Inputs.trial_rows);
DRAFT 2 the same day, with the points of the second check (see ../AUDIT.md); DRAFT 3 records
the scikit-learn, tabpfn and torch versions in every provenance (step0/AUDIT_binding.md section 5). Not run on
real data; locally tested on synthetic arrays only.

DRAFT 10 (9 Dec 2026, job G1, the 33 cells not yet run): any of the 49 cells of protocol section 2.3 (rule_grid.CELLS49)
can be named; nothing changes for the 16 already run (stage same16 checks it on siena's own inputs against the code of
commit 6391c6c). Structure C reads coverage_score_rule.py through rule_grid; its per-trial calibration is stage rule_c
(CPU), which refuses to run while rule_grid.RULE_C is None (the open questions). Stage tables can join the 16 cells'
files of their own commit (--cells16-dir, --cells16-commit) into tables49/.

DRAFT 11 (18 Dec 2026): rule C is decided (rule_grid.RULE_C, Cesar 18 Dec 20:17), so stage rule_c and the three C
cells run. calibrate_rule_c also records, per trial, the share of the pool each discrete threshold makes susceptible,
and in its summary, per form, the target, the root mean square reached and the shortfall the headroom cap leaves. A
half that no validation image covers above 5 % (susceptible fraction 0) makes no image susceptible to its arm. The
error decomposition of Paper B (terms, shares, the paired bootstrap over the 32 trials, predictions 8 and 10) is
decomposition.py, a CPU step over the cell files; it fits nothing.

Settings (protocol sections 2 and 4): validation pseudo-folds only (extras_folds, clean context; 1,291 held-out
images in 10 pseudo-folds, refused otherwise); 32 trials (16 networks x 2 splits); enrolment fixed at 5 % by voxel
count; allocation 1:1 at random by common random numbers; R replicates of allocation and outcome; E1-bin (code id
E13a) seed 0 latents as run 1 (rows of the stored fold's training side, Ztr); NMF-50 refitted on the same stored
fold's training side and read the same way, so the two encoders have seen the same images without labels.

Fits per (trial, pseudo-fold), cells kept as b13_oracle (training side enrols >= 15, held-out side >= 1):
  without outcomes, once per truth (shared by the binary and continuous cells of one rule):
    M-a    true quantities -> tau                      M-a'  true quantities + the latents' residual noise -> tau (H)
    M-e    E1-bin latents -> tau                       M-eN  NMF-50 -> tau
    M-0    zero
  with outcomes, per replicate:
    M-b    S-learner on the true quantities            M-f1  S-learner on E1-bin       M-f1N  S-learner on NMF-50
    M-T    T-learner on E1-bin                         M-f2  the final model, three seeds; M-f2-ens their mean effect
    M-K    the scoring pass's constant-effect logistic model (binary cells)
  The null cell has no true quantities and no effect to fit: only the outcome estimators run there.

Stages (grid16_launch.sh runs them in this order):
  labels        step 0 point 2: flags against the step; volume and centroid (S5) -> lesion_scalars.npz
  residual_sd   step 0 point 4: the latents' residual SD per half (CPU)        -> residual_sd.csv
  shares        step 0 point 3: share of enrolled patient-trials near each cut  -> band_shares.csv
  nmf           need 8: NMF-50 on each stored fold's training side (CPU, reads the images) -> nmf_val/fold{k}.npz
  anchor_gate   cell H-S0-T5-bin with run 1's draws, R = 1: must give run 1's four numbers or the grid stops
  cells         the cells named, replicates [rep_start, rep_start + R)          -> cells/<cell>_r<a>-<b>.csv.gz
  reset_r       section 2.4: sigma_hat from the anchor cell's five replicates and the new R -> R.json
  tables        trial, pooled and per-deficit tables from every cells file      -> tables/*.csv
  same16        draft 10: the 16 cells' truths and draws equal draft 9's on these inputs (CPU) -> same16.json
  rule_c        draft 10: rule C's scales, thresholds and scale c per trial (CPU) -> rule_c.json
Each file under cells/ and free/ has a .json beside it with the commit, the code md5 and the settings it was
made with; a rerun skips a file only if they match, and stops otherwise. Files under cells/ hold one row per
(trial, pseudo-fold): sums over its enrolled held-out images, with counts that
can be under 5. They stay on siena. Only the files under tables/ (counts under 5 written "<5") leave it.

SIENA-ONLY INTERFACES. Each is used in one place and named there:
  S1  run 1's learners and draws (bind_siena.py)
  S2  ncpfold.score._nmf_perfold(files)(tr, te) -> (Ztr, Zte), as oracle_nmf_floor.py (69250c3) lines 149-153 calls it;
      called with the stored fold's training side and the pseudo-fold's held-out images (validation images, inside
      that training side), never with a stored test-fold index
  S3  ncpfold.score.extras_folds / extras_mask, ncpfold.folds.load_groups, as draft3/plugin_reading.py called them
      (reported by the siena agent as run 1's own call, 19 Nov)
  S4  the coverage cache (key "cov", 64 columns, listing rows) and b13_features.npz ("keys", "cov", "names_md5"),
      as draft3/plugin_reading.py read them; the column order is checked by key and value
  S5  the label_images tables of the two splits (hit flags, volume, centroid per image): step 0 point 2 counts the
      flags against the 5 % step from the coverage, and V and P read volume and centroid from them
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import coverage_score_rule as csr
import grid_measures as gm
import rule_grid as rg
import bind_siena  # draft 6: module level; draft 5's import inside main() made the name local there

N_VAL = 1291
N_PSEUDO = 10
OUTCOME_FREE = ("M-a", "M-a'", "M-e", "M-eN")
HERE = os.path.dirname(os.path.abspath(__file__))
CODE_FILES = ("rule_grid.py", "grid_measures.py", "grid_run.py", "bind_siena.py", "grid16_launch.sh",
              "coverage_score_rule.py", "grid33_launch.sh",                        # draft 10: these two added
              "decomposition.py")                                                  # draft 11
DRAFT9_COMMIT = "6391c6c"          # siena's commit of draft 9, where the 16 cells ran (R from that run's R.json)
# Draft 11: the same commit after the message rewrite of 18 Dec 2026 (attribution lines removed before publishing;
# identical tree, ../commit_map_rewrite_18dec.txt). Files of siena's run record DRAFT9_COMMIT; git show reads this.
DRAFT9_TREE_COMMIT = "5301bfe"
# the test files travel with the code and are committed beside it; test outputs are not kept in this folder


# =========================================================================== inputs held in memory
class Inputs:
    """Everything the cells read, as arrays. ``cov`` [n_images, n_halves] true coverage (listing rows); ``vols``
    [n_halves]; ``trials`` [(split, network, j1, j0)] with j1 the half of treatment "1"; ``val`` [(rest, te)] listing
    indices of each pseudo-fold; ``e1(k, rest, te)`` and ``nmf(k, rest, te)`` -> (Xrest, Xte) or None; ``vol`` and
    ``centroid`` per listed image (nan outside the validation set); ``noise_sd`` [n_halves] for M-a'."""

    def __init__(self, cov, vols, trials, val, e1, nmf=None, vol=None, centroid=None, noise_sd=None, noise_seed=0,
                 stored_tr=None, rule_c=None):
        self.cov = np.asarray(cov, dtype=np.float64)
        self.vols = np.asarray(vols, dtype=np.int64)
        self.trials = list(trials)
        self.val = [(np.asarray(r), np.asarray(t)) for r, t in val]
        self.e1, self.nmf = e1, nmf
        self.vol = None if vol is None else np.asarray(vol, dtype=np.float64)
        self.centroid = None if centroid is None else np.asarray(centroid, dtype=np.float64)
        self.noise_sd = None if noise_sd is None else np.asarray(noise_sd, dtype=np.float64)
        self.noise_seed = int(noise_seed)
        self.stored_tr = stored_tr
        self.rule_c = rule_c            # draft 10: {"spec": {...}, "trials": {"split|network": calibration}} or None
        self.n_images = self.cov.shape[0]
        self.val_idx = np.concatenate([t for _, t in self.val])
        self._enrol = {}

    def enrolled(self, i) -> np.ndarray:
        """Boolean over the listing: trial i enrols the image (5 % step on either half)."""
        if i not in self._enrol:
            _, _, j1, j0 = self.trials[i]
            self._enrol[i] = rg.enrolled(self.cov[:, j1], self.cov[:, j0], self.vols[j1], self.vols[j0])
        return self._enrol[i]

    def trial_rows(self, i) -> np.ndarray:
        """Draft 8: trial i's rows for every estimator, every cell and residual_sd = every enrolled listing row, as
        run 1 (_run1_draws gets every enrolled row of the pseudo-fold's training side, other folds' test images
        included, as context). The truth exists there: the coverage cache and the label tables cover the listing.
        Queries stay the pseudo-folds' held-out validation images. (Draft 7 kept validation rows only and missed
        run 1's anchor numbers, siena 30 Nov 14:19.)"""
        return self.enrolled(i)

    def noisy_cov(self) -> np.ndarray:
        """c + N(0, sd_h) per image and half, drawn once (seeded) and shared by every cell (M-a')."""
        rng = np.random.default_rng(np.random.SeedSequence([self.noise_seed, 1919]))
        return self.cov + rng.standard_normal(self.cov.shape) * self.noise_sd[None, :]


def check_cov_order(cov, half_keys, rule_keys, rule_cov):
    """S4, as draft3/plugin_reading.py: stop unless column j of the coverage cache equals the column of
    b13_features keyed half:<split>:<network>:<treatment>, in the order (split, network 1..16, treatment 1 then 0)."""
    col = {k: i for i, k in enumerate(rule_keys)}
    if cov.shape[1] != len(half_keys):
        sys.exit(f"the coverage cache has {cov.shape[1]} columns, expected {len(half_keys)}")
    for j, (s, k, t) in enumerate(half_keys):
        key = f"half:{s}:{k}:{t}"
        if key not in col:
            sys.exit(f"{key} is not in the rule features")
        if not np.array_equal(cov[:, j], rule_cov[:, col[key]]):
            sys.exit(f"coverage cache column {j} differs from {key}: column order or values differ")


def check_validation_only(val, n_val=N_VAL, n_folds=N_PSEUDO, stored=None):
    """Standing rule: the validation pseudo-folds, nothing else. Stops unless there are ten pseudo-folds whose
    held-out sides are disjoint, hold n_val images together and never meet their own training side; with
    ``stored`` [(tr_idx, te_idx)] of the benchmark folds, also unless every validation image lies on every stored
    fold's training side and on no stored test side (no test-fold image is ever a query), and every training row of
    pseudo-fold k lies on stored fold k's training side (so never on stored fold k's own test side). As in run 1
    (extras_folds(context="clean"), ncpfold/score.py at 8c2203a), a pseudo-fold's training side is stored fold k's
    training side minus the queried patients' images; in ten-fold cross-validation that side holds the other folds'
    test images, as context only, never as queries (draft 5, 30 Nov: draft 4 wrongly refused them)."""
    if len(val) != n_folds:
        sys.exit(f"{len(val)} pseudo-folds; the grid runs on the {n_folds} validation pseudo-folds only")
    te_all = np.concatenate([np.asarray(t) for _, t in val])
    if len(te_all) != n_val or len(np.unique(te_all)) != n_val:
        sys.exit(f"{len(te_all)} held-out rows ({len(np.unique(te_all))} distinct); expected the {n_val} validation images")
    for k, (r, t) in enumerate(val):
        if np.intersect1d(r, t).size:
            sys.exit(f"pseudo-fold {k}: held-out images on the training side")
    if stored is not None:
        te_stored = np.unique(np.concatenate([np.asarray(t) for _, t in stored]))
        if np.intersect1d(te_all, te_stored).size:
            sys.exit("a validation image lies on a stored test side: the grid never touches the test folds")
        for k, (tr, _) in enumerate(stored):
            if not np.isin(te_all, tr).all():
                sys.exit(f"stored fold {k}: a validation image is not on its training side")
        for k, (r, _) in enumerate(val):
            if not np.isin(r, stored[k][0]).all():
                sys.exit(f"pseudo-fold {k}: a training row is not on stored fold {k}'s training side (it may be on fold {k}'s test side)")


# =========================================================================== truths per trial
def trial_truth(inp: Inputs, i: int, cell: rg.Cell, rgmod=rg):
    """tau, p1, p0 and the true quantities over the listing (nan outside the trial's enrolled images; draft 8: every
    enrolled listing row, as run 1). V and P: ranks and principal axis among the trial's enrolled images, all
    pseudo-folds together, so that a lesion's effect does not depend on the pseudo-fold. ``rgmod`` (draft 10): the
    rule module; stage same16 passes draft 9's to compare. C: the scores under the trial's calibration (stage rule_c)."""
    s, k, j1, j0 = inp.trials[i]
    idx = np.flatnonzero(inp.trial_rows(i))
    if cell.structure == "C":
        return _rule_c_truth(inp, i, cell, idx)
    m = rgmod
    scalar = None
    if cell.structure in ("V", "P"):
        if inp.vol is None or not (np.isfinite(inp.vol[idx]).all() and np.isfinite(inp.centroid[idx]).all()):
            raise SystemExit(f"{cell.name}: volume or centroid missing on an enrolled image of {s} {k}; "
                             "rerun stage labels on draft 8 (it reads every listed image)")
    if cell.structure == "V":
        scalar = inp.vol[idx]
    elif cell.structure == "P":
        scalar = m.principal_coordinate(inp.centroid[idx])
    tau, p1, p0 = m.truth(cell, inp.cov[idx, j1], inp.cov[idx, j0], inp.vols[j1], inp.vols[j0], scalar)
    full = lambda v: _scatter(inp.n_images, idx, v)
    xq = m.true_quantities(cell, inp.cov[idx, j1], inp.cov[idx, j0], scalar)
    X = None if xq is None else _scatter(inp.n_images, idx, xq)
    return full(tau), full(p1), full(p0), X


def _rule_c_spec() -> rg.RuleCSpec:
    if rg.RULE_C is None:
        raise SystemExit("rule C is open: the registration does not answer rule_grid.RULE_C_QUESTIONS:\n  "
                         + "\n  ".join(rg.RULE_C_QUESTIONS))
    return rg.RULE_C


def _rule_c_truth(inp: Inputs, i: int, cell: rg.Cell, idx):
    """Draft 10: structure C on trial i's rows, under the calibration of stage rule_c made with this spec."""
    spec = _rule_c_spec()
    s, k, j1, j0 = inp.trials[i]
    if inp.rule_c is None:
        raise SystemExit(f"{cell.name} needs --rule-c (stage rule_c)")
    if inp.rule_c["spec"] != spec.record():
        raise SystemExit(f"{cell.name}: rule_c.json was made with another reading of rule C: rerun stage rule_c")
    calib = inp.rule_c["trials"][f"{s}|{k}"]
    raw = spec.read(inp.cov[idx], inp.vols, j1, j0)
    sc = rg.rule_c_scores(cell, *raw, calib, spec)
    tau, p1, p0 = rg.truth(cell, None, None, None, None, rule_c=sc)
    full = lambda v: _scatter(inp.n_images, idx, v)
    return full(tau), full(p1), full(p0), _scatter(inp.n_images, idx, rg.true_quantities(cell, None, None, rule_c=sc))


def _fold_pehe0(inp: Inputs, i: int, tau_full) -> float:
    """The trial's M-0 PEHE as section 5 aggregates it (b13_oracle): root mean square of tau over each kept
    pseudo-fold's enrolled held-out validation images, mean over the kept pseudo-folds; nan if the trial is blanked."""
    en = inp.trial_rows(i)
    vals, n_te = [], 0
    for rest, te in inp.val:
        r_en, t_en = rest[en[rest]], te[en[te]]
        if len(r_en) < gm.MIN_TRAIN_ENROLLED or len(t_en) == 0:
            continue
        vals.append(csr.rms(tau_full[t_en]))
        n_te += len(t_en)
    return float(np.mean(vals)) if vals and n_te >= gm.MIN_TEST_TRIAL else float("nan")


def _pooled_over_splits(inp: Inputs, per_trial: Dict[int, float]) -> float:
    """Mean over the trials of a split, then mean of the two splits (gm.pooled)."""
    by = [np.nanmean([v for i, v in per_trial.items() if inp.trials[i][0] == sp]) for sp in rg.SPLITS]
    return float(np.mean(by))


def calibrate_rule_c(inp: Inputs, spec: rg.RuleCSpec) -> Dict:
    """Draft 10, stage rule_c (CPU, no fit): per trial, the 95th-percentile scales of D, S_A and S_B over the pool,
    the discrete thresholds, and the scale c of each form that matches the root mean square of tau to that of
    H-S0-T5 (coverage_score_rule.factor_for_rms), with the headroom cap. The pools and scopes are the spec's
    (rule_grid.RULE_C_QUESTIONS). Returns {"spec": spec.record(), "trials": {"split|network": {...}}, "summary"}."""
    step = rg.CELL_BY_NAME["H-S0-T5-bin"]
    out, parts = {}, []
    is_val = np.zeros(inp.n_images, dtype=bool)
    is_val[inp.val_idx] = True
    for i, (s, k, j1, j0) in enumerate(inp.trials):
        en = inp.trial_rows(i)
        pool = {"trial": en, "trial_validation": en & is_val, "listing": np.ones(inp.n_images, dtype=bool)}
        pool = np.flatnonzero(pool[spec.scale_pool])
        rows = np.flatnonzero(en)
        tgt = np.flatnonzero(en if spec.target_rows == "trial" else en & is_val)
        read = lambda r: spec.read(inp.cov[r], inp.vols, j1, j0)
        d_p, sa_p, sb_p = read(pool)
        cal = {"scale_d": csr.pool_scale(d_p), "scale_sa": csr.pool_scale(sa_p), "scale_sb": csr.pool_scale(sb_p)}
        fa, fb = spec.disc_frac(dict(cov=inp.cov, vols=inp.vols, trials=inp.trials, i=i, rows=inp.trial_rows,
                                     is_val=is_val))
        sa_ps, sb_ps = csr.scaled(sa_p, cal["scale_sa"]), csr.scaled(sb_p, cal["scale_sb"])
        # draft 11: a fraction 0 (no pool image susceptible) cuts above every score; the class never draws 0
        thr = lambda S, f: float("inf") if float(f) == 0.0 else csr.discrete_threshold(S, f)
        cal.update(frac_a=float(fa), frac_b=float(fb), thr_a=thr(sa_ps, fa), thr_b=thr(sb_ps, fb))
        cal.update(susceptible_a=float(csr.binarise(sa_ps, cal["thr_a"]).mean()),
                   susceptible_b=float(csr.binarise(sb_ps, cal["thr_b"]).mean()), pool_n=int(len(pool)))
        # every enrolled row, scored as the truth will be; the step's tau on the same rows
        d_r, sa_r, sb_r = read(rows)
        D = csr.scaled(d_r, cal["scale_d"])
        SA, SB = csr.scaled(sa_r, cal["scale_sa"]), csr.scaled(sb_r, cal["scale_sb"])
        forms = {"graded": (SA, SB), "discrete": (csr.binarise(SA, cal["thr_a"]), csr.binarise(SB, cal["thr_b"]))}
        tau_step = rg.truth(step, inp.cov[rows, j1], inp.cov[rows, j0], inp.vols[j1], inp.vols[j0])[0]
        sel = np.isin(rows, tgt)
        parts.append(dict(key=f"{s}|{k}", i=i, cal=cal, rows=rows, sel=sel, step=tau_step, D=D, forms=forms))
        out[f"{s}|{k}"] = cal

    def put(cal, form, f):
        cal.update({f"factor_{form}": f["factor"], f"capped_{form}": f["capped"],
                    f"target_rms_{form}": f["target_rms"], f"achieved_rms_{form}": f["achieved_rms"]})

    for form in rg.C_FORMS:
        if form == "discrete" and spec.discrete_scale == "graded_factor":
            for p in parts:
                p["cal"].update(factor_discrete=p["cal"]["factor_graded"], capped_discrete=p["cal"]["capped_graded"],
                                target_rms_discrete=p["cal"]["target_rms_graded"])
            continue
        if spec.target_scope == "trial":
            for p in parts:
                sl = p["sel"]
                put(p["cal"], form, csr.factor_for_rms(p["D"][sl], p["forms"][form][0][sl], p["forms"][form][1][sl],
                                                     csr.rms(p["step"][sl])))
        elif spec.target_scope == "pooled":
            cat = lambda key: np.concatenate([(p[key] if key != "SA" and key != "SB" else
                                               p["forms"][form][0 if key == "SA" else 1])[p["sel"]] for p in parts])
            f = csr.factor_for_rms(cat("D"), cat("SA"), cat("SB"), csr.rms(cat("step")))
            for p in parts:
                put(p["cal"], form, f)
        else:                                                 # "pehe0": section 5's aggregation of M-0's PEHE
            full = lambda p, v: _scatter(inp.n_images, p["rows"], v)
            target = _pooled_over_splits(inp, {p["i"]: _fold_pehe0(inp, p["i"], full(p, p["step"])) for p in parts})
            base = _pooled_over_splits(inp, {p["i"]: _fold_pehe0(inp, p["i"], full(
                p, csr.BETA * p["D"] * (p["forms"][form][0] - p["forms"][form][1]))) for p in parts})
            c = target / base
            capped = bool(c > csr.headroom_factor())
            c = min(c, csr.headroom_factor())
            achieved = _pooled_over_splits(inp, {p["i"]: _fold_pehe0(inp, p["i"], full(
                p, csr.effect(p["D"], *p["forms"][form], c)[0])) for p in parts})
            for p in parts:
                put(p["cal"], form, dict(factor=c, capped=capped, target_rms=target, achieved_rms=achieved))
    if spec.discrete_scale == "graded_factor":
        for p in parts:
            sl = p["sel"]
            p["cal"]["achieved_rms_discrete"] = csr.rms(csr.effect(p["D"][sl], p["forms"]["discrete"][0][sl],
                                                                   p["forms"]["discrete"][1][sl],
                                                                   p["cal"]["factor_discrete"])[0])
    capped = sorted({f"{p['key']}:{form}" for p in parts for form in rg.C_FORMS if p["cal"][f"capped_{form}"]})
    if capped and spec.on_cap == "stop":
        raise SystemExit(f"rule C: the headroom cap stops the match in {len(capped)} trial-forms (spec on_cap=stop)")
    match = {}
    for form in rg.C_FORMS:                                   # draft 11: the shortfall the cap leaves, per form
        t = [p["cal"].get(f"target_rms_{form}") for p in parts]
        a_ = [p["cal"].get(f"achieved_rms_{form}") for p in parts]
        f_ = [p["cal"].get(f"factor_{form}") for p in parts]
        one = lambda v: v[0] if len({round(float(x), 15) for x in v if x is not None}) == 1 else None
        match[form] = dict(factor=one(f_), target_rms=one(t), achieved_rms=one(a_),
                           shortfall=(None if one(t) is None or one(a_) is None else float(one(t) - one(a_))),
                           trials_capped=sum(bool(p["cal"][f"capped_{form}"]) for p in parts))
    summary = {"trials": len(out), "capped": capped, "cap": csr.headroom_factor(), "alpha": csr.ALPHA,
               "beta": csr.BETA, "match": match,
               "frac_a_range": [min(p["cal"]["frac_a"] for p in parts), max(p["cal"]["frac_a"] for p in parts)],
               "frac_b_range": [min(p["cal"]["frac_b"] for p in parts), max(p["cal"]["frac_b"] for p in parts)],
               "susceptible_gap_max": max(max(abs(p["cal"]["susceptible_a"] - p["cal"]["frac_a"]),
                                              abs(p["cal"]["susceptible_b"] - p["cal"]["frac_b"])) for p in parts)}
    return {"spec": spec.record(), "trials": out, "summary": summary}


def same16(inp: Inputs, rg9, replicates: Sequence[int], seed: int = 0) -> Dict:
    """Draft 10, stage same16 (CPU): for each of the 16 cells already run and each trial, the truth (tau, p1, p0,
    the true quantities) from draft 9's rule module ``rg9`` equals draft 10's bit for bit, and so do the common random
    numbers of every replicate. Returns counts; any difference makes main() stop."""
    out = {"cells": 0, "trials": len(inp.trials), "arrays": 0, "differing": [], "draw_arrays": 0,
           "draws_differing": [], "cells16_names_equal": [c.name for c in rg9.CELLS16] == [c.name for c in rg.CELLS16]}
    for c9 in rg9.CELLS16:
        c10 = rg.CELL_BY_NAME[c9.name]
        out["cells"] += 1
        for i in range(len(inp.trials)):
            a, b = trial_truth(inp, i, c9, rgmod=rg9), trial_truth(inp, i, c10)
            for name, x, y in zip(("tau", "p1", "p0", "X"), a, b):
                out["arrays"] += 1
                if (x is None) != (y is None) or (x is not None and not np.array_equal(x, y, equal_nan=True)):
                    out["differing"].append(f"{c9.name}:{inp.trials[i][0]}|{inp.trials[i][1]}:{name}")
    for (s, k, _, _) in inp.trials:
        for r in replicates:
            d9, d10 = rg9.crn_draws(seed, r, s, k, inp.n_images), rg.crn_draws(seed, r, s, k, inp.n_images)
            for key in d10:
                out["draw_arrays"] += 1
                if key not in d9 or not np.array_equal(d9[key], d10[key]):
                    out["draws_differing"].append(f"{s}|{k}:r{r}:{key}")
    out["passed"] = bool(out["cells16_names_equal"] and not out["differing"] and not out["draws_differing"]
                         and out["cells"] == 16)
    return out


def load_rule_grid_at(commit: str = DRAFT9_TREE_COMMIT, path: Optional[str] = None):
    """Draft 9's rule module as a separate module object: from ``path`` if given, else ``git show <commit>:./rule_grid.py``
    in this tree. Its import of nothing but numpy, hashlib and dataclasses is unchanged at 6391c6c."""
    import importlib.util
    import tempfile
    if path is None:
        src = subprocess.run(["git", "-C", HERE, "show", f"{commit}:./rule_grid.py"], capture_output=True, text=True)
        if src.returncode != 0:
            raise SystemExit(f"rule_grid.py at {commit} is not in this tree: {src.stderr.strip()}")
        tmp = tempfile.NamedTemporaryFile("w", suffix="_rule_grid_d9.py", delete=False, encoding="utf-8", newline="")
        tmp.write(src.stdout)
        tmp.close()
        path = tmp.name
    spec = importlib.util.spec_from_file_location("rule_grid_draft9", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod            # dataclasses look their module up while the class is built
    spec.loader.exec_module(mod)
    return mod


def _scatter(n, idx, v):
    v = np.asarray(v, dtype=np.float64)
    out = np.full((n,) + v.shape[1:], np.nan)
    out[idx] = v
    return out


# =========================================================================== the cells
def _row(cell, est, s, k, f, r, seed, n_tr, tau, th, band):
    return dict(cell=cell, estimator=est, split=s, network=k, pseudo_fold=f, replicate=r, seed=seed,
                n_train_enrolled=int(n_tr), **gm.cell_row(tau, th, band))


def run_cells(inp: Inputs, cells: Sequence[rg.Cell], est: Dict, replicates: Sequence[int], seed: int = 0,
              anchor_gate: bool = False, log: Callable = print, fit_counter: Optional[Dict] = None,
              skip_free: Sequence[str] = ()) -> List[Dict]:
    """The cell rows of ``cells``. ``est``: the registry of bind_siena.estimators (or a test stub). With
    ``anchor_gate`` the allocation and outcomes are run 1's (est["run1_draws"]) and only M-a, M-e, M-f1, M-f2 run.
    ``skip_free``: truth keys whose outcome-free rows (M-0, M-a, M-a', M-e, M-eN) already exist (a binary cell of
    the same rule ran before): they are not refitted, and the caller copies them (main, free/ files)."""
    rows: List[Dict] = []
    fits = fit_counter if fit_counter is not None else {}

    def count(name):
        fits[name] = fits.get(name, 0) + 1

    noisy = inp.noisy_cov() if inp.noise_sd is not None else None
    by_truth: Dict[str, List[rg.Cell]] = {}
    for c in cells:
        by_truth.setdefault(c.truth_key, []).append(c)
    finals = list(est.get("final_model") or [])
    for i, (s, k, j1, j0) in enumerate(inp.trials):
        en = inp.trial_rows(i)
        truths = {key: trial_truth(inp, i, cs[0]) for key, cs in by_truth.items()}
        for key, (tau, _, _, _) in truths.items():
            if not np.isfinite(tau[en]).all():
                raise SystemExit(f"{key}: the truth is missing on {int((~np.isfinite(tau[en])).sum())} trial rows of "
                                 f"{s} {k}; nothing is fitted")
        for f, (rest, te) in enumerate(inp.val):
            r_en, t_en = rest[en[rest]], te[en[te]]
            if len(r_en) < gm.MIN_TRAIN_ENROLLED or len(t_en) == 0:
                continue
            Xe = inp.e1(f, rest, te)
            Xe_r, Xe_t = Xe[0][en[rest]], Xe[1][en[te]]
            Xn = inp.nmf(f, rest, te) if inp.nmf is not None else None
            Xn_r, Xn_t = (Xn[0][en[rest]], Xn[1][en[te]]) if Xn is not None else (None, None)
            for key, cs in by_truth.items():
                tau, p1, p0, Xq = truths[key]
                c0 = cs[0]
                tau_r, tau_t = tau[r_en], tau[t_en]
                band = None
                if c0.structure == "H":
                    cut = lambda j: np.round(inp.vols[j] * c0.t) / inp.vols[j]
                    band = gm.band_index(gm.rel_distance(inp.cov[t_en, j1], inp.cov[t_en, j0], cut(j1), cut(j0)))
                # ---- without outcomes: once per truth, rows copied to each cell of that truth
                free = [] if key in skip_free else [("M-0", np.zeros(len(t_en)))]
                if c0.structure != "N" and key not in skip_free:
                    plan = [("M-a", "regressor_a", Xq[r_en], Xq[t_en]), ("M-e", "regressor_e", Xe_r, Xe_t)]
                    if not anchor_gate:
                        if c0.structure == "H" and noisy is not None:
                            Xa2 = np.column_stack([noisy[:, j1], noisy[:, j0]])
                            plan.append(("M-a'", "regressor_a", Xa2[r_en], Xa2[t_en]))
                        if Xn_r is not None:
                            plan.append(("M-eN", "regressor_e", Xn_r, Xn_t))
                    for name, kind, A, B in plan:
                        count(name)
                        free.append((name, np.asarray(est[kind](A, tau_r, B), dtype=np.float64)))
                for c in cs:
                    for name, th in free:
                        rows.append(_row(c.name, name, s, k, f, -1, -1, len(r_en), tau_t, th, band))
                # ---- with outcomes, per cell and replicate
                for c in cs:
                    for r in (replicates if not anchor_gate else (0,)):
                        if anchor_gate:
                            W, Y = est["run1_draws"](s, k, f, r_en)
                            W, Y = np.asarray(W), np.asarray(Y, dtype=np.float64)
                            if not np.array_equal(Y, np.where(W == 1, p1[r_en], p0[r_en])):
                                raise SystemExit(f"anchor gate: run 1's outcomes differ from the rule's on {s} {k}, "
                                                 f"pseudo-fold {f}; the rule module is not run 1's mechanism")
                        else:
                            dr = rg.crn_draws(seed, r, s, k, inp.n_images)
                            W = rg.allocate(dr, r_en)
                            Y = rg.outcomes(dr, r_en, W, p1[r_en], p0[r_en], c.outcome)
                        plan = [("M-f1", "s_learner", Xe_r, Xe_t)]
                        if not anchor_gate:
                            if Xq is not None:
                                plan.append(("M-b", "s_learner", Xq[r_en], Xq[t_en]))
                            if Xn_r is not None:
                                plan.append(("M-f1N", "s_learner", Xn_r, Xn_t))
                            plan.append(("M-T", "t_learner", Xe_r, Xe_t))
                        for name, kind, A, B in plan:
                            count(name)
                            q1, q0 = est[kind](A, W, Y, B, c.outcome)
                            th = np.asarray(q1, dtype=np.float64) - np.asarray(q0, dtype=np.float64)
                            rows.append(_row(c.name, name, s, k, f, r, -1, len(r_en), tau_t, th, band))
                        if not anchor_gate and c.outcome == "bin":
                            count("M-K")
                            q1, q0 = est["risk_model"](Xe_r, W, Y, Xe_t)
                            rows.append(_row(c.name, "M-K", s, k, f, r, -1, len(r_en), tau_t,
                                             np.asarray(q1, float) - np.asarray(q0, float), band))
                        if finals and (c.outcome == "bin" or est.get("final_model_continuous")):
                            effs = []
                            for sd, m in enumerate(finals):
                                count("M-f2")
                                q1, q0 = m(Xe_r, W.astype(np.float64), Y, Xe_t)
                                th = np.asarray(q1, dtype=np.float64) - np.asarray(q0, dtype=np.float64)
                                effs.append(th)
                                rows.append(_row(c.name, "M-f2", s, k, f, r, sd, len(r_en), tau_t, th, band))
                            if not anchor_gate:
                                rows.append(_row(c.name, "M-f2-ens", s, k, f, r, -1, len(r_en), tau_t,
                                                 np.mean(effs, axis=0), band))
        log(f"  trial {i + 1}/{len(inp.trials)} ({s} {k}) done")
    return rows


# =========================================================================== step 0 aggregates
def residual_sd(inp: Inputs, learner: str = "gbm", n_splits: int = 5, threads: int = 2):
    """Step 0, point 4: per half, the residual SD of its coverage predicted from the E1-bin latents, cross-fitted
    (5 folds) on the trial's rows (inp.trial_rows: every enrolled listing row, draft 8) of each pseudo-fold's training side; the root mean square over the ten
    pseudo-folds. Learner: HistGradientBoostingRegressor(max_iter=200, random_state=0) after StandardScaler (the
    better probe of check C0), or Ridge(alpha=1). Returns rows (split, network, half, sd, rows_mean)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    out = []
    with threadpool_limits(limits=threads):
        for i, (s, k, j1, j0) in enumerate(inp.trials):
            en = inp.trial_rows(i)
            for j, h in ((j1, "A"), (j0, "B")):
                ms, ns = [], []
                for f, (rest, te) in enumerate(inp.val):
                    r_en = rest[en[rest]]
                    if len(r_en) < gm.MIN_TRAIN_ENROLLED:
                        continue
                    X = inp.e1(f, rest, te)[0][en[rest]]
                    y = inp.cov[r_en, j]
                    pred = np.zeros(len(y))
                    for a, b in KFold(n_splits, shuffle=True, random_state=0).split(X):
                        m = make_pipeline(StandardScaler(), HistGradientBoostingRegressor(max_iter=200, random_state=0)
                                          if learner == "gbm" else Ridge(alpha=1.0))
                        pred[b] = m.fit(X[a], y[a]).predict(X[b])
                    ms.append(float(np.mean((y - pred) ** 2))); ns.append(len(y))
                out.append(dict(split=s, network=k, half=h, column=int(j), learner=learner,
                                sd=float(np.sqrt(np.mean(ms))) if ms else np.nan,
                                folds=len(ms), rows_mean=float(np.mean(ns)) if ns else np.nan))
    return out


def band_shares(inp: Inputs, thresholds=(0.03, 0.05, 0.08)):
    """Step 0, point 3: per t and split, the share of enrolled validation patient-trials with a half within
    t +- t/4 and t +- t/2 (relative to the half's exact cut). Counts are summed over the 16 trials of a split."""
    out = []
    for t in thresholds:
        for s in rg.SPLITS:
            n = n4 = n2 = 0
            for i, (ss, k, j1, j0) in enumerate(inp.trials):
                if ss != s:
                    continue
                idx = inp.val_idx[inp.enrolled(i)[inp.val_idx]]
                cut = lambda j: np.round(inp.vols[j] * t) / inp.vols[j]
                d = gm.rel_distance(inp.cov[idx, j1], inp.cov[idx, j0], cut(j1), cut(j0))
                n += len(d); n4 += int((d < 0.25).sum()); n2 += int((d < 0.5).sum())
            out.append(dict(t=t, split=s, patient_trials=n, share_quarter=n4 / n if n else np.nan,
                            share_half=n2 / n if n else np.nan))
    return out


# =========================================================================== tables
def tables(rows):
    """Trial, pooled, ladder and per-deficit tables. Counts under 5 are written '<5'."""
    import pandas as pd

    d = pd.DataFrame(list(rows))
    key = ["cell", "estimator", "split", "network", "pseudo_fold", "replicate", "seed"]
    if d.duplicated(key).any():
        raise SystemExit(f"{int(d.duplicated(key).sum())} cell rows appear twice (overlapping replicate blocks?)")
    tr = gm.trial_table(rows)
    tr["in_prior"] = tr.cell.map(lambda n: rg.CELL_BY_NAME[n].in_prior)
    measures = gm.MEASURES + [c for c in tr.columns if c.startswith("share_band")]
    pooled = pd.concat([gm.pooled(tr, m) for m in measures if m in tr.columns], ignore_index=True)
    lad = gm.ladder_table(tr, e_alt="M-eN", f_alt="M-f1N")
    defs = []
    for v in [c for c in lad.columns if c not in ("cell", "split", "network")]:
        if v in lad.columns:
            defs.append(gm.deficit_values(lad, v).rename(columns={v: "value"}).assign(measure=v, estimator="ladder"))
    for m in measures:
        d = gm.deficit_values(tr, m, by=("cell", "estimator"))
        defs.append(d.rename(columns={m: "value"}).assign(measure=m))
    deficit = pd.concat(defs, ignore_index=True)
    tr_out = tr.copy()
    tr_out["n_test_enrolled"] = tr_out["n_test_enrolled"].map(gm.small)
    return {"trials": tr_out, "pooled": pooled, "ladder_by_trial": lad, "deficit": deficit,
            "mc": gm.mc_summary(tr)}


def read_cell_files(out, prov, keep=None, tag=""):
    """Rows and commits of out/cells/*.csv.gz, the anchor gate's file excepted (it used run 1's draws: not a grid
    cell). ``keep``: cell names to read (draft 10, the 16 cells' folder). Each file's md5 goes into the provenance."""
    import pandas as pd
    rows, commits = [], set()
    for p in sorted(glob.glob(os.path.join(out, "cells", "*.csv.gz"))):
        if p.endswith("_gate.csv.gz"):
            continue
        d = pd.read_csv(p)
        if keep is not None:
            d = d[d.cell.isin(keep)]
            if d.empty:
                continue
        commits.add(json.load(open(p[:-len(".csv.gz")] + ".json"))["commit"])
        rows += d.to_dict("records")
        prov.setdefault("inputs", {})[tag + os.path.basename(p)] = md5(p)
    return rows, commits


# =========================================================================== provenance and the clean tree
def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_state(path) -> Dict:
    """Commit and cleanliness of the tree holding ``path`` (tracked files only, as the launchers of runs 1 to 4)."""
    run = lambda *a: subprocess.run(["git", "-C", path, *a], capture_output=True, text=True)
    head = run("rev-parse", "HEAD")
    st = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": head.stdout.strip() if head.returncode == 0 else None,
            "clean": head.returncode == 0 and st.returncode == 0 and st.stdout == ""}


def require_clean(path):
    g = git_state(path)
    if not g["commit"]:
        sys.exit(f"{path} is not inside a git tree: the grid records the commit it ran")
    if not g["clean"]:
        sys.exit(f"{path} has local changes: commit them first; the grid runs only on a clean tree")
    for f in CODE_FILES:
        p = os.path.join(HERE, f)
        tracked = subprocess.run(["git", "-C", HERE, "ls-files", "--error-unmatch", f], capture_output=True)
        if os.path.exists(p) and tracked.returncode != 0:
            sys.exit(f"{f} is not committed")
    return g


def package_versions(names=("scikit-learn", "tabpfn", "torch")) -> Dict[str, str]:
    """Installed versions, read from package metadata without importing the packages (draft 3: the NMF-50 refit
    and the residual SD depend on scikit-learn; the learners on tabpfn and torch)."""
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for n in names:
        try:
            out[n] = version(n)
        except PackageNotFoundError:
            out[n] = "not installed"
    if out.get("tabpfn", "not installed") != "not installed":
        # the model version and cache folder tabpfn resolves (from TABPFN_* variables or a .env file, if any)
        try:
            from tabpfn.settings import settings
            out["tabpfn_model_version"] = str(getattr(settings.tabpfn.model_version, "value",
                                                      settings.tabpfn.model_version))
            out["tabpfn_model_cache_dir"] = str(settings.tabpfn.model_cache_dir)
        except Exception as e:                                   # recorded, never fatal
            out["tabpfn_model_version"] = f"unread ({type(e).__name__})"
    return out


def provenance(extra=None) -> Dict:
    g = git_state(HERE)
    p = {"commit": g["commit"], "clean": g["clean"], "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "code_md5": {f: md5(os.path.join(HERE, f)) for f in CODE_FILES if os.path.exists(os.path.join(HERE, f))},
         "numpy": np.__version__, **package_versions()}
    p.update(extra or {})
    return p


# =========================================================================== loading on siena (S3, S4, S5)
def load_inputs(a, prov) -> Tuple[Inputs, List[str]]:
    from ncpfold.folds import load_groups                       # S3
    from ncpfold.score import extras_folds, extras_mask         # S3
    from neurocausalpfn.prior import giles_replica as gr

    files = sorted(glob.glob(os.path.join(glob.escape(a.images_dir), "*.nii*")))
    names = [os.path.basename(f) for f in files]
    lmd5 = hashlib.md5("\n".join(names).encode()).hexdigest()
    prov.update(listing_md5=lmd5, n_images=len(names))
    inputs = prov.setdefault("inputs", {})

    folds = []
    for p in sorted(glob.glob(os.path.join(glob.escape(a.l0_folds), "fold*.npz"))):
        with np.load(p, allow_pickle=False) as z:
            if "files" in z.files and [os.path.basename(str(f)) for f in z["files"]] != names:
                sys.exit(f"{os.path.basename(p)}: the stored listing differs from the image folder")
            folds.append((int(z["fold"]) if "fold" in z.files else len(folds), z["tr_idx"].copy(),
                          z["te_idx"].copy(), z["Ztr"].copy()))
        inputs[f"E1/{os.path.basename(p)}"] = md5(p)
    if len(folds) != 10:
        sys.exit(f"E1-bin: expected 10 folds, found {len(folds)}")
    folds.sort(key=lambda f: f[0])
    groups = load_groups(a.groups)
    val = extras_folds([(tr, te) for _, tr, te, _ in folds], extras_mask(names, groups), names, groups, context="clean")
    val = [(np.asarray(r), np.asarray(t)) for r, t in val]
    check_validation_only(val, stored=[(tr, te) for _, tr, te, _ in folds])
    e1 = fold_rows("E1-bin", [(tr, Z) for _, tr, _, Z in folds])

    with np.load(a.cov_cache) as z:                             # S4
        cov_raw = z["cov"].copy()
    cov = cov_raw.astype(np.float64)
    inputs["cov_cache"] = md5(a.cov_cache)
    with np.load(a.rule_npz) as z:
        if str(z["names_md5"]) != lmd5:
            sys.exit("b13_features.npz: its listing md5 differs from the image folder's")
        rule_keys, rule_cov = [str(k) for k in z["keys"]], z["cov"]
    inputs["rule_npz"] = md5(a.rule_npz)
    if cov.shape[0] != len(names):
        sys.exit(f"coverage cache has {cov.shape[0]} rows, the listing {len(names)}")
    vols, half_keys = [], []
    for s in rg.SPLITS:
        pairs = gr.load_atlas_pairs(a.atlas_dir, s)
        for k in range(1, 17):
            by_t = {t: int(v) for v, t in zip(pairs[k].vols, pairs[k].treatments)}
            for t in ("1", "0"):
                vols.append(by_t[t]); half_keys.append((s, k, t))
    check_cov_order(cov_raw, half_keys, rule_keys, rule_cov)
    trials = [(s, gr.DEFICIT_NAMES[k - 1], 2 * (16 * i + k - 1), 2 * (16 * i + k - 1) + 1)
              for i, s in enumerate(rg.SPLITS) for k in range(1, 17)]

    vol = centroid = None
    if a.lesion_scalars:                                         # S5: per listed image (draft 8), as label_images
        with np.load(a.lesion_scalars) as z:
            if str(z["names_md5"]) != lmd5:
                sys.exit("lesion scalars: listing md5 differs")
            vol, centroid = z["vol"].astype(np.float64), z["centroid"].astype(np.float64)
        if not (np.isfinite(vol).all() and np.isfinite(centroid).all()):
            sys.exit("lesion scalars are missing on some listed images (written before draft 8): rerun stage labels")
        inputs["lesion_scalars"] = md5(a.lesion_scalars)

    nmf = None
    if a.nmf_val:
        nf = []
        for k in range(N_PSEUDO):
            p = os.path.join(a.nmf_val, f"fold{k}.npz")
            with np.load(p) as z:
                if not np.array_equal(z["tr_idx"], folds[k][1]):
                    sys.exit(f"NMF-50 fold {k}: fitted on other rows than stored fold {k}'s training side")
                nf.append((z["tr_idx"].copy(), z["Ztr"].copy()))
            inputs[f"NMF/{os.path.basename(p)}"] = md5(p)
        nmf = fold_rows("NMF-50", nf)

    noise_sd = None
    if a.residual_sd:
        import pandas as pd
        d = pd.read_csv(a.residual_sd).sort_values("column")
        if list(d.column) != list(range(len(vols))):
            sys.exit("residual_sd.csv does not hold one SD per half")
        noise_sd = d.sd.to_numpy()
        if not np.isfinite(noise_sd).all() or (noise_sd < 0).any():
            sys.exit("residual_sd.csv holds a missing or negative SD")
        inputs["residual_sd"] = md5(a.residual_sd)
    rule_c = None
    if getattr(a, "rule_c", None):                              # draft 10: stage rule_c's record
        rule_c = json.load(open(a.rule_c))
        if rule_c.get("listing_md5") != lmd5:
            sys.exit("rule_c.json: made on another listing")
        if rule_c.get("commit") != prov.get("commit"):
            sys.exit(f"rule_c.json was made at commit {rule_c.get('commit')}, this tree is {prov.get('commit')}")
        inputs["rule_c"] = md5(a.rule_c)
    return Inputs(cov, vols, trials, val, e1, nmf, vol, centroid, noise_sd, a.seed,
                  stored_tr=[tr for _, tr, _, _ in folds], rule_c=rule_c), files


def fold_rows(name, stored):
    """Features of pseudo-fold k: rows of stored fold k's training-side matrix (``stored`` [(tr_idx, Z)]), for the
    pseudo-fold's training rows and its held-out rows, as run 1 read the E1-bin latents."""
    def get(k, rest, te):
        tr, Z = stored[k]
        pos = {int(i): p for p, i in enumerate(tr)}
        if not all(int(i) in pos for i in np.concatenate([rest, te])):
            sys.exit(f"{name} fold {k}: a validation image is not on the stored training side")
        return Z[[pos[int(i)] for i in rest]], Z[[pos[int(i)] for i in te]]
    return get


def labels_check(labels: Dict[str, "pd.DataFrame"], names, cov, vols, trials, val_idx):
    """Step 0, point 2 and S5. ``labels``: per split, the table label_images (giles_replica.py at 69250c3, lines
    132-158) wrote for that split's atlas: filename, vol, centroid_x/y/z and the hit flags {deficit}_W1, {deficit}_W0.
    Draft 8: every listed image is read (run 1 read them all; trial rows are every enrolled listing row). Returns
    the count of image x halves whose 5 % step from the coverage differs from the stored flags, on the validation
    images (disagree_val, must be 0) and on all listed images (disagree_all: nonzero means run 1 enrolled other rows
    than the rule, and anchor_gate would stop), and the volume and centroid per listed image (the same in both
    tables, checked)."""
    out = {"disagree_val": 0, "disagree_all": 0, "n_val": int(len(val_idx)), "n_listed": int(len(names))}
    scal = []
    is_val = np.zeros(len(names), dtype=bool)
    is_val[np.asarray(val_idx)] = True
    for s in rg.SPLITS:
        d = labels[s].set_index("filename").reindex(list(names))
        cols = ["vol", "centroid_x", "centroid_y", "centroid_z"] + \
               [f"{net}_W{t}" for ss, net, _, _ in trials if ss == s for t in (1, 0)]
        if d[cols].isna().any(axis=None):
            sys.exit(f"labels {s}: the table does not hold every listed image")
        for (ss, net, j1, j0) in trials:
            if ss != s:
                continue
            flags = d[[f"{net}_W1", f"{net}_W0"]].to_numpy().astype(bool)
            hit = np.column_stack([rg.step_hits(cov[:, j], vols[j], rg.ENROL_T) for j in (j1, j0)])
            diff = hit != flags
            out["disagree_val"] += int(diff[is_val].sum())
            out["disagree_all"] += int(diff.sum())
        scal.append((d["vol"].to_numpy(float), d[["centroid_x", "centroid_y", "centroid_z"]].to_numpy(float)))
    out["scalars_equal_across_splits"] = bool(np.array_equal(scal[0][0], scal[1][0]) and
                                              np.allclose(scal[0][1], scal[1][1]))
    return out, scal[0][0].copy(), scal[0][1].copy()


def nmf_fit(files, stored_tr, val, out_dir):
    """Need 8 (S2): NMF-50 fitted on stored fold k's training side, as oracle_nmf_floor.py fits it and as E1-bin's
    encoder was trained; its training-side matrix Ztr is kept and read like E1-bin's. The second argument is the
    pseudo-fold's held-out images, which lie inside that training side: no stored test-fold index is passed."""
    from ncpfold.score import _nmf_perfold                      # S2
    refit = _nmf_perfold(files)
    os.makedirs(out_dir, exist_ok=True)
    for k, (tr, (_, te)) in enumerate(zip(stored_tr, val)):
        if not np.isin(te, tr).all():
            sys.exit(f"stored fold {k}: a validation image is not on its training side")
        Ztr, _ = refit(tr, te)
        if Ztr.shape[0] != len(tr):
            sys.exit(f"NMF-50 fold {k}: {Ztr.shape[0]} rows for {len(tr)} training images")
        np.savez(os.path.join(out_dir, f"fold{k}.npz"), tr_idx=tr, Ztr=Ztr)
        print(f"  NMF-50 fold {k + 1}/{len(stored_tr)} fitted", flush=True)


# =========================================================================== cell files and resume
def _settings_ok(path, settings):
    """A file made earlier is reused only if its .json records the same commit, code and settings."""
    j = path[:-len(".csv.gz")] + ".json"
    if not os.path.exists(j):
        sys.exit(f"{path} has no settings record: remove it or restore its .json")
    if json.load(open(j)) != settings:
        sys.exit(f"{path} was made with other code or settings than this run: stop (remove it to recompute)")


def _write(path, rows, settings):
    import pandas as pd
    with gzip.open(path + ".part", "wt") as fh:
        pd.DataFrame(rows).to_csv(fh, index=False)
    json.dump(settings, open(path[:-len(".csv.gz")] + ".json", "w"), indent=1, sort_keys=True)
    os.replace(path + ".part", path)


FREE_SAME = ("seed", "final_continuous", "inputs", "unverified_bindings", "truth", "gate")


def _free_from(free_from, commit, truth, fset):
    """Draft 10: the outcome-free rows of ``truth`` written by the 16 cells' run (folder ``free_from``, commit
    ``commit``), when this folder has none: protocol 2.2, rungs a and e are computed once per rule and shared by the
    two outcome types. Used only if that file's record has the same seed, inputs (md5 of every input file), final-model
    setting and bindings as this run; otherwise stop. Returns (path, record) or None when the 16 had no such rule."""
    if not free_from:
        return None
    path = os.path.join(free_from, "free", f"{truth}_grid.csv.gz")
    if not os.path.exists(path):
        return None
    rec = json.load(open(path[:-len(".csv.gz")] + ".json"))
    if not commit or not str(rec.get("commit", "")).startswith(commit):
        sys.exit(f"{path} was made at commit {rec.get('commit')}, not at {commit}")
    diff = [k for k in FREE_SAME if rec.get(k) != fset.get(k)]
    if diff:
        sys.exit(f"{path}: {diff} differ from this run; rungs a and e cannot be shared: stop and report")
    return path, rec


def run_cell_files(inp, cells, est, reps, seed, out, gate, settings, fits=None, log=print, free_from=None,
                   free_from_commit=None):
    """Run each cell and write cells/<cell>_<block>.csv.gz. Outcome-free rows are written once per truth, at its
    first replicate block (free/<truth>_<grid|gate>.csv.gz), and copied into each cell of that truth. A file that
    exists is reused only if its settings match. Returns the seconds spent per cell. Draft 10: ``free_from`` (the 16
    cells' folder) and ``free_from_commit``: a rule whose binary cell ran there takes its outcome-free rows from there
    (_free_from), with the file's md5 in the cell's settings."""
    import pandas as pd
    for sub_ in ("cells", "free"):
        os.makedirs(os.path.join(out, sub_), exist_ok=True)
    timing = {}
    for c in cells:
        t0 = time.time()
        block = "gate" if gate else f"r{reps[0]}-{reps[-1]}"
        cset = dict(settings, cell=c.name, replicates=list(reps), gate=bool(gate))
        fset = dict(settings, truth=c.truth_key, gate=bool(gate))
        path = os.path.join(out, "cells", f"{c.name}_{block}.csv.gz")
        free_path = os.path.join(out, "free", f"{c.truth_key}_{'gate' if gate else 'grid'}.csv.gz")
        have_free = os.path.exists(free_path)
        first_block = gate or reps[0] == 0
        src16 = None if (have_free or gate or not first_block) else _free_from(free_from, free_from_commit,
                                                                               c.truth_key, fset)
        if src16 is not None:
            cset["free_from"] = {"file": os.path.basename(src16[0]), "md5": md5(src16[0]), "commit": src16[1]["commit"]}
        if os.path.exists(path):
            _settings_ok(path, cset)
            log(f"{c.name}: {os.path.basename(path)} exists with the same settings, skipped")
            continue
        if have_free:
            _settings_ok(free_path, fset)
        if src16 is not None:
            have_free, free_path = True, src16[0]
        rows = run_cells(inp, [c], est, reps, seed, anchor_gate=gate, fit_counter=fits, log=log,
                         skip_free=(c.truth_key,) if (have_free or not first_block) else ())
        if first_block:
            if have_free:
                rows += pd.read_csv(free_path).assign(cell=c.name).to_dict("records")
            else:
                _write(free_path, [r for r in rows if r["estimator"] in ("M-0",) + OUTCOME_FREE], fset)
        _write(path, rows, cset)
        timing[c.name] = round(time.time() - t0, 1)
        log(f"{c.name}: {len(rows)} cell rows in {time.time() - t0:.0f} s")
    return timing


# =========================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", required=True,
                    choices=["labels", "residual_sd", "shares", "nmf", "anchor_gate", "cells", "reset_r", "tables",
                             "same16", "rule_c"])
    ap.add_argument("--cells", nargs="*", default=[], help="names among the 49 of protocol section 2.3")
    ap.add_argument("--replicates", type=int, default=5)
    ap.add_argument("--rep-start", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--l0-folds", help="E1-bin (code id E13a) seed 0 fold*.npz folder")
    ap.add_argument("--images-dir"); ap.add_argument("--atlas-dir"); ap.add_argument("--groups")
    ap.add_argument("--cov-cache"); ap.add_argument("--rule-npz")
    ap.add_argument("--lesion-scalars"); ap.add_argument("--nmf-val"); ap.add_argument("--residual-sd")
    ap.add_argument("--labels", nargs=2, metavar=("RECEPTOR_CSV", "GENETICS_CSV"),
                    help="S5: the label_images tables of the two splits (stage labels)")
    ap.add_argument("--final-ckpt", nargs="*", default=[], help="three checkpoints, seeds 0, 1, 2")
    ap.add_argument("--final-continuous", choices=["yes", "no"], default="no",
                    help="step 0 point 5: does the final model accept real-valued context outcomes")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rule-c", help="draft 10: rule_c.json of stage rule_c (C cells)")
    ap.add_argument("--cells16-dir", help="draft 10, stage tables: the output folder of the 16 cells (draft 9)")
    ap.add_argument("--cells16-commit", help="draft 10, stage tables: that folder's commit (6391c6c)")
    ap.add_argument("--free-from", help="draft 10, stage cells: the 16 cells' folder, whose rungs a and e are shared")
    ap.add_argument("--free-from-commit", default=DRAFT9_COMMIT, help="its commit")
    ap.add_argument("--join", nargs=2, action="append", default=[], metavar=("DIR", "COMMIT"),
                    help="draft 10, stage tables: another folder of cells and its commit (e.g. the C cells')")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    g = require_clean(HERE)
    os.makedirs(a.out, exist_ok=True)
    prov = provenance({"stage": a.stage, "seed": a.seed, "argv": sys.argv[1:]})
    tag = a.stage

    if a.stage == "tables":
        rows, commits = read_cell_files(a.out, prov)
        if len(commits) != 1:
            sys.exit(f"the cell files come from {len(commits)} commits: {sorted(commits)}")
        sub = "tables"
        joins = ([(a.cells16_dir, a.cells16_commit, {c.name for c in rg.CELLS16})] if a.cells16_dir else []) +                 [(d, c, {x.name for x in rg.CELLS49}) for d, c in a.join]
        if joins:                                   # draft 10: the 49 cells, from folders of named commits
            prov["commits"] = {"cells33": sorted(commits)[0]}
            seen = {r["cell"] for r in rows}
            for n_, (d, cm, keep) in enumerate(joins):
                if not cm or len(cm) < 7:
                    sys.exit(f"{d}: the folder's commit is needed (at least 7 characters)")
                more, cs = read_cell_files(d, prov, keep=keep, tag=f"join{n_}/")
                if len(cs) != 1 or not next(iter(cs)).startswith(cm):
                    sys.exit(f"the files of {d} come from {sorted(cs)}, not from {cm}")
                if seen & {r["cell"] for r in more}:
                    sys.exit(f"a cell appears in two folders ({sorted(seen & {r['cell'] for r in more})})")
                seen |= {r["cell"] for r in more}
                rows += more
                prov["commits"]["cells16" if n_ == 0 and a.cells16_dir else f"join{n_}"] = sorted(cs)[0]
            sub = "tables49"
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
        for name, df in tables(rows).items():
            df.to_csv(os.path.join(a.out, sub, f"{name}.csv"), index=False)
        json.dump(prov, open(os.path.join(a.out, sub, "provenance_tables.json"), "w"), indent=1)
        return

    if a.stage == "reset_r":
        import pandas as pd
        p = os.path.join(a.out, "cells", f"{rg.ANCHOR.name}_r0-4.csv.gz")
        tr = gm.trial_table(pd.read_csv(p).to_dict("records"))
        sig = gm.sigma_hat(tr)
        R = gm.reset_replicates(sig)
        prov.update(sigma_hat=sig, R=R, inputs={os.path.basename(p): md5(p)})
        json.dump(prov, open(os.path.join(a.out, "R.json"), "w"), indent=1)
        print(f"sigma_hat {sig:.5f} -> R = {R}")
        return

    inp, files = load_inputs(a, prov)
    if a.stage == "same16":
        res = same16(inp, load_rule_grid_at(DRAFT9_TREE_COMMIT), replicates=range(a.rep_start, a.rep_start + a.replicates),
                     seed=a.seed)
        prov["same16"] = dict(res, differing=res["differing"][:50], draws_differing=res["draws_differing"][:50],
                              old_commit=DRAFT9_COMMIT, old_tree_commit=DRAFT9_TREE_COMMIT)
        json.dump(prov, open(os.path.join(a.out, "same16.json"), "w"), indent=1)
        print(json.dumps({k: v for k, v in res.items() if not isinstance(v, list)}))
        if not res["passed"]:
            sys.exit("same16: the 16 cells differ from draft 9's on these inputs: stop and report")
        return
    if a.stage == "rule_c":
        spec = _rule_c_spec()                                   # exits while the questions are open
        rec = calibrate_rule_c(inp, spec)
        rec.update(listing_md5=prov["listing_md5"], commit=prov["commit"])
        json.dump(rec, open(os.path.join(a.out, "rule_c.json"), "w"), indent=1)
        prov["rule_c_summary"] = rec["summary"]
        print(json.dumps(rec["summary"]))
    elif a.stage == "residual_sd":
        import pandas as pd
        pd.DataFrame(residual_sd(inp, threads=a.threads)).to_csv(os.path.join(a.out, "residual_sd.csv"), index=False)
    elif a.stage == "shares":
        import pandas as pd
        pd.DataFrame(band_shares(inp)).to_csv(os.path.join(a.out, "band_shares.csv"), index=False)
    elif a.stage == "labels":
        import pandas as pd
        names = [os.path.basename(f) for f in files]
        for s, p in zip(rg.SPLITS, a.labels):
            # the tables run 1 read (step 0 answers, point 6): the same pins as the binding's run1_draws
            bind_siena.md5_pin(p, bind_siena._LABELS_MD5[s])
            prov.setdefault("inputs", {})[f"labels_{s}"] = md5(p)
        labels = {s: pd.read_csv(p) for s, p in zip(rg.SPLITS, a.labels)}
        res, vol, cen = labels_check(labels, names, inp.cov, inp.vols, inp.trials, inp.val_idx)
        np.savez(os.path.join(a.out, "lesion_scalars.npz"), vol=vol, centroid=cen, names_md5=prov["listing_md5"])
        prov["labels_check"] = res
        print(json.dumps(res))
    elif a.stage == "nmf":
        nmf_fit(files, inp.stored_tr, inp.val, os.path.join(a.out, "nmf_val"))
    else:
        import pandas as pd
        cells = rg.cells_from_names(a.cells or [c.name for c in rg.CELLS16])
        if a.stage == "anchor_gate":
            cells = (rg.ANCHOR,)
        need = {c.structure for c in cells}
        if ("V" in need or "P" in need) and inp.vol is None:
            sys.exit("cells V and P need --lesion-scalars")
        if any(c.structure == "H" for c in cells) and a.stage == "cells" and inp.noise_sd is None:
            sys.exit("cells H need --residual-sd for M-a' (step 0 point 4)")
        if any(c.structure == "C" for c in cells) and inp.rule_c is None:
            sys.exit("cells C need --rule-c (stage rule_c)")
        if len(a.final_ckpt) != 3:
            sys.exit("three final-model checkpoints (seeds 0, 1, 2) are needed")
        if a.stage == "cells" and inp.nmf is None:
            sys.exit("the cells need --nmf-val (M-eN, M-f1N; need 8)")
        for p in a.final_ckpt:
            prov.setdefault("inputs", {})[f"final/{os.path.basename(os.path.dirname(p))}"] = md5(p)
        est = bind_siena.estimators(a.final_ckpt, a.final_continuous == "yes")
        reps = [0] if a.stage == "anchor_gate" else list(range(a.rep_start, a.rep_start + a.replicates))
        prov["unverified_bindings"] = list(est.get("unverified", []))
        settings = {"commit": prov["commit"], "code_md5": prov["code_md5"], "seed": a.seed,
                    "final_continuous": a.final_continuous, "inputs": dict(prov.get("inputs", {})),
                    "unverified_bindings": prov["unverified_bindings"]}
        fits = {}
        prov["timing_s"] = run_cell_files(inp, cells, est, reps, a.seed, a.out, a.stage == "anchor_gate", settings,
                                          fits, free_from=a.free_from, free_from_commit=a.free_from_commit)
        prov["fits"] = fits
        if a.stage == "anchor_gate":
            rows = pd.read_csv(os.path.join(a.out, "cells", f"{rg.ANCHOR.name}_gate.csv.gz")).to_dict("records")
            tr = gm.trial_table(rows)
            pp = gm.pooled(tr).set_index("estimator").pooled.to_dict()
            ok, gate = gm.anchor_gate(pp)
            prov["anchor_gate"] = {"passed": ok, "rows": gate}
            json.dump(prov, open(os.path.join(a.out, "provenance_anchor_gate.json"), "w"), indent=1)
            print(json.dumps(gate, indent=1))
            if not ok:
                sys.exit("anchor gate failed: stop and report (protocol section 6)")
            return
        tag = f"cells_{'_'.join(c.name for c in cells)}_r{reps[0]}-{reps[-1]}"
    json.dump(prov, open(os.path.join(a.out, f"provenance_{tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
