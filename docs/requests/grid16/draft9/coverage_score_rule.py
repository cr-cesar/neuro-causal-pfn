"""The graded coverage-score rule (rule C), written once. DRAFT 10, auditor, 9 Dec 2026.

Cesar's condition (board, 9 Dec, Cesar's Claude, 10:50 London): the rule is written once and shared by the scenario
grid and the ground-truth family's member of the same name, so that the two never hold different versions of it. So
this module is standalone: numpy only, no import of the grid's code, no file read, no random draw. The grid
(rule_grid.py, grid_run.py) and, later, the ground-truth family import it; neither copies it.

What it is (protocol section 2.2, structure C, registered on 19 Nov; V against the class below): the coverage-score
rule of InterSynth's theory model (Giles et al. 2025) as `InterSynthTheoryDGP` writes it
(src/neurocausalpfn/prior/intersynth_theory.py; no change between 69250c3, 0386acf and 7c0d5a8), with the second
arm of its extension (lines 32-35, 68-72):

    D, S_A, S_B   raw scores, each divided by the 95th percentile of its pool and clipped to [0, 1]
                  (calibrate(), lines 217-223; scores(), lines 249-254; scores_b(), lines 256-267; quantile 0.95,
                  line 65; the floor 1e-6, lines 219-223)
    mu0         = (1 - D) + alpha D                                         (line 277)
    mu_arm(S)   = clip(mu0 + c beta S D, 0, 1)                              (line 281; c is effect_factor)
    arm A (T=1) = mu_arm(S_A); arm B (T=0) = mu_arm(S_B)                    (lines 283-289, two arms)
    tau         = mu_arm(S_A) - mu_arm(S_B) = c beta D (S_A - S_B) when nothing is clipped   (lines 291-293)
    effect headroom: c <= (1 - alpha) / beta, so that no arm exceeds 1      (lines 77-82, 244-246)
    discrete form: each susceptibility is binarised at a pool quantile, S > quantile(S_pool, 1 - frac)
                  (lines 100-108, 224-230, 252-253, 265-266)

Registered values: alpha 0.25 and beta 0.30, the midpoints of the ranges (0.05, 0.45) and (0.05, 0.55) (lines 55-56);
effect headroom on; the scale c chosen so that the root mean square of tau equals that of the 5 % step (cell
H-S0-T5). gamma acts only on the class's allocation (lines 312-318); the grid allocates 1:1 at random in every cell
(protocol section 2.1), so gamma enters nothing here.

What this module does NOT decide (open questions, see rule_grid.RULE_C_QUESTIONS): which coverages a trial's D, S_A
and S_B read; the pool of the 95th percentile; over which lesions the root mean square is matched; what happens when
the headroom cap stops the match; the discrete form's fraction. The caller passes those in; nothing here has a
default for them.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

ALPHA_RANGE = (0.05, 0.45)        # TheoryHyperPrior.alpha, intersynth_theory.py line 55
BETA_RANGE = (0.05, 0.55)         # TheoryHyperPrior.beta, line 56
QUANTILE = 0.95                   # TheoryHyperPrior.quantile, line 65
FLOOR = 1e-6                      # calibrate(), lines 219-223


def midpoint(r: Tuple[float, float]) -> float:
    return 0.5 * (float(r[0]) + float(r[1]))


ALPHA = 0.25                      # registered: the midpoint of ALPHA_RANGE (tested)
BETA = 0.30                       # registered: the midpoint of BETA_RANGE (tested; 0.5 (0.05 + 0.55) is 0.30000000000000004 in floats)
HEADROOM = True                   # registered: effect headroom on


# --------------------------------------------------------------------------- the scores
def pool_scale(pool_raw, q: float = QUANTILE) -> float:
    """The class's per-process scale of a raw score: its pool's q quantile, floored at 1e-6 (lines 217-223)."""
    pool_raw = np.asarray(pool_raw, dtype=np.float64)
    if pool_raw.size == 0 or not np.isfinite(pool_raw).all():
        raise ValueError("the pool of a score must be non-empty and finite")
    return max(float(np.quantile(pool_raw, q)), FLOOR)


def scaled(raw, scale: float) -> np.ndarray:
    """raw / scale clipped to [0, 1] (scores(), lines 251 and 254; scores_b(), line 264)."""
    return np.clip(np.asarray(raw, dtype=np.float64) / float(scale), 0.0, 1.0)


def discrete_threshold(S_pool, frac: float) -> float:
    """The discrete form's cut of a susceptibility: the pool's (1 - frac) quantile of the scaled score, so that a
    fraction ``frac`` of the pool lies above it (calibrate(), lines 224-230)."""
    if not 0.0 < float(frac) <= 1.0:
        raise ValueError(f"the susceptible fraction must lie in (0, 1], got {frac}")
    return float(np.quantile(np.asarray(S_pool, dtype=np.float64), 1.0 - float(frac)))


def binarise(S, threshold: float) -> np.ndarray:
    """Susceptible or not: 1[S > threshold] (lines 252-253 and 265-266)."""
    return (np.asarray(S, dtype=np.float64) > float(threshold)).astype(np.float64)


# --------------------------------------------------------------------------- the truth
def mu0(D, alpha: float = ALPHA) -> np.ndarray:
    """Untreated expected outcome (line 277)."""
    D = np.asarray(D, dtype=np.float64)
    return (1.0 - D) + float(alpha) * D


def mu_arm(D, S, factor: float, alpha: float = ALPHA, beta: float = BETA) -> np.ndarray:
    """Expected outcome under an arm whose susceptibility is S (line 281)."""
    D = np.asarray(D, dtype=np.float64)
    return np.clip(mu0(D, alpha) + float(factor) * float(beta) * np.asarray(S, dtype=np.float64) * D, 0.0, 1.0)


def headroom_factor(alpha: float = ALPHA, beta: float = BETA) -> float:
    """The largest effect factor the headroom allows: (1 - alpha) / beta (line 246). 2.5 at the registered values."""
    return (1.0 - float(alpha)) / float(beta)


def effect(D, S_A, S_B: Optional[np.ndarray], factor: float, alpha: float = ALPHA,
           beta: float = BETA) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(tau, p1, p0): p1 = mu_arm(S_A) for treatment "1" (arm A); p0 = mu_arm(S_B) for treatment "0" (arm B) of a
    two-arm process, or mu0 when ``S_B`` is None (a one-arm process, lines 286-289); tau = p1 - p0 (line 293)."""
    p1 = mu_arm(D, S_A, factor, alpha, beta)
    p0 = mu0(D, alpha) if S_B is None else mu_arm(D, S_B, factor, alpha, beta)
    return p1 - p0, p1, p0


def rms(x) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x ** 2))) if x.size else float("nan")


def factor_for_rms(D, S_A, S_B, target_rms: float, alpha: float = ALPHA, beta: float = BETA,
                   headroom: bool = HEADROOM) -> dict:
    """The scale c that makes the root mean square of tau over the lesions given equal ``target_rms`` (the
    registered matching to the 5 % step), with the headroom cap applied after it, as the class applies it after
    its own calibration (lines 231-246). Returns c, whether the cap bound, and the root mean square reached.

    tau is linear in c while nothing is clipped, and the cap guarantees that (with S <= 1, mu0 + c beta S D <= 1).
    Without the cap a clipped arm would make the match inexact: that is refused."""
    D = np.asarray(D, dtype=np.float64)
    base_sa = np.asarray(S_A, dtype=np.float64)
    base_sb = np.zeros_like(D) if S_B is None else np.asarray(S_B, dtype=np.float64)
    base = rms(float(beta) * D * (base_sa - base_sb))
    if not np.isfinite(target_rms) or target_rms < 0:
        raise ValueError(f"the target root mean square must be finite and non-negative, got {target_rms}")
    if base <= 0.0:
        raise ValueError("beta D (S_A - S_B) is zero for every lesion given: no scale can match the target")
    c = float(target_rms) / base
    cap = headroom_factor(alpha, beta)
    capped = bool(headroom and c > cap)
    if capped:
        c = cap
    tau, p1, p0 = effect(D, S_A, S_B, c, alpha, beta)
    lin = c * float(beta) * D * (base_sa - base_sb)
    if not np.allclose(tau, lin, rtol=0, atol=1e-12):
        raise ValueError("an arm was clipped at this scale: the root-mean-square match is not exact (headroom off?)")
    return dict(factor=c, capped=capped, cap=cap, target_rms=float(target_rms), achieved_rms=rms(tau),
                base_rms=base)
