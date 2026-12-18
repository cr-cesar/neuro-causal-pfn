"""Scenario grid of Brief 19, task 5: the rule module (protocol section 9, needs 2, 3 and 4). DRAFT 1, written by the
auditor on 24 Nov 2026 against `brief19/design/scenario_grid_protocol.md`. Not run on real data.

DRAFT 10 (9 Dec 2026, job G1): the 49 cells of protocol section 2.3 are defined (CELLS49), of which the 33 not yet run
(CELLS33) in the launch order of grid33_launch.sh; the coverage-score structure C reads coverage_score_rule.py, the
one module that holds that rule (Cesar's condition, 9 Dec). Every function of draft 9 for H, V, P, N and the common
random numbers is unchanged, text and behaviour (test_draft10.py checks the 16 cells against draft 9). The C cells are
refused while RULE_C is None: the registration leaves the points of RULE_C_QUESTIONS open, and the code does not
choose them.

DRAFT 11 (18 Dec 2026): RULE_C holds Cesar's decisions of 18 Dec 2026, 20:17 London (board), which answer the five
points of RULE_C_QUESTIONS (RULE_C_ANSWERS; one recorded amendment, RULE_C_AMENDMENT). Nothing else in this module
changes: the 16 and the 30 cells already run read exactly the code they ran with (test_draft11.py).

What it holds, for the 16 cells of protocol section 8 ("If the budget is cut to a third"):

- The five sharpness levels S0 to S4 of the two halves (structure H) at a threshold t (3, 5 or 8 %):
    S0  step, by voxel count as label_images does: rint(c v) > round(t v)  (giles_replica.py at 69250c3, line 162)
    S1  logistic, 10-90 % width 0.625 pp     S2  2.5 pp     S3  5 pp     (w = width / (2 ln 9), centre t)
    S4  linear, min(c / (2 t), 1)
  The effect is tau = s_A - s_B, with A the half mapped to treatment "1" (the larger one); P(Y = 1 | arm 1) = s_A,
  P(Y = 1 | arm 0) = s_B (ideal scenario: TE 1, RE 0).
- The rank rules on lesion volume (V) and on the centroid's coordinate on the first principal axis (P), inside each
  trial's enrolled lesions. S0 and S4 are the threshold and graded shapes of `feature_rules.py` (0386acf), copied
  here verbatim (the scorer tree on siena may not hold that file); S1 to S3 are logistic in rank units (widths 0.025,
  0.10, 0.20). P(Y = 1 | arm 1) = 0.5 + tau / 2, P(Y = 1 | arm 0) = 0.5 - tau / 2.
- The null rule N: tau = 0, P = 0.5 in both arms.
- Common random numbers: per (seed, replicate, split, network) one stream; per listed image one allocation uniform and
  one outcome uniform per arm. Every cell, level and estimator reads the same draws; a draw belongs to the image, not
  to the pseudo-fold, so an image has the same outcome on every training side it sits on.
- Binary outcome Y = 1[U_W < P_W]; continuous Y = P_W + 0.25 Phi^-1(U_W) (protocol section 2.2).

Nothing here reads a file. Aggregates only leave the scorer; this module returns arrays to the runner.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np

import coverage_score_rule as csr

LN9 = float(np.log(9.0))
SHARPNESS = ("S0", "S1", "S2", "S3", "S4")
WIDTH_PP = {"S1": 0.625, "S2": 2.5, "S3": 5.0}          # 10-90 % width of the rise, percentage points of coverage
RANK_WIDTH = {"S1": 0.025, "S2": 0.10, "S3": 0.20}       # the same for the rank rules, in rank units
THRESHOLDS = {"T3": 0.03, "T5": 0.05, "T8": 0.08}
ENROL_T = 0.05                                           # enrolment is fixed at 5 % in every cell (section 2.1)
SIGMA_CONT = 0.25                                        # noise SD of the continuous outcome (section 2.2)
STRUCTURES = ("H", "V", "P", "N", "C")
C_FORMS = ("graded", "discrete")                        # structure C: the two forms of section 2.2
OUTCOMES = ("bin", "cont")
SPLITS = ("receptor", "genetics")


def logistic_scale(width: float) -> float:
    """w such that 1 / (1 + exp(-(c - t) / w)) is 0.1 at t - width/2 and 0.9 at t + width/2."""
    return float(width) / (2.0 * LN9)


def _sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


# --------------------------------------------------------------------------- structure H: the two halves
def voxel_counts(cov, vol):
    """Covered voxels of a half from its stored coverage fraction: rint(cov * vol). The float32 coverage compared
    with t directly flips maps that sit exactly on the count (s19_val.py, 19 Nov; draft3 plugin_reading.py)."""
    return np.rint(np.asarray(cov, dtype=np.float64) * np.asarray(vol, dtype=np.float64)).astype(np.int64)


def step_hits(cov, vol, t: float):
    """S0: covered voxels > round(t * vol), the line of label_images (giles_replica.py at 69250c3, line 162)."""
    return voxel_counts(cov, vol) > np.round(np.asarray(vol, dtype=np.float64) * t).astype(np.int64)


def half_response(cov, vol, t: float, level: str) -> np.ndarray:
    """s_h = g(c_h) of protocol section 2.2 for one half (vectorised over images; ``vol`` the half's volume)."""
    c = np.asarray(cov, dtype=np.float64)
    if level == "S0":
        return step_hits(c, vol, t).astype(np.float64)
    if level in WIDTH_PP:
        w = logistic_scale(WIDTH_PP[level] / 100.0)
        return _sigmoid((c - t) / w)
    if level == "S4":
        return np.minimum(c / (2.0 * t), 1.0)
    raise ValueError(f"unknown sharpness level {level!r}; choose from {SHARPNESS}")


def two_halves(cov_a, cov_b, vol_a, vol_b, t: float, level: str):
    """(tau, p1, p0) for structure H: s_A - s_B, P(Y=1 | arm 1) = s_A, P(Y=1 | arm 0) = s_B."""
    s_a = half_response(cov_a, vol_a, t, level)
    s_b = half_response(cov_b, vol_b, t, level)
    return s_a - s_b, s_a, s_b


def enrolled(cov_a, cov_b, vol_a, vol_b):
    """Trial enrolment, fixed in every cell: either half covered above 5 % (deficit_slice, giles_replica.py at
    69250c3), by voxel count."""
    return step_hits(cov_a, vol_a, ENROL_T) | step_hits(cov_b, vol_b, ENROL_T)


def flag_disagreements(cov, vols, flags) -> int:
    """Step 0, point 2: images x halves whose 5 % step recomputed from the coverage differs from the stored hit
    flags. ``cov`` and ``flags`` [n_images, n_halves], ``vols`` [n_halves]. Must be 0."""
    return int((step_hits(cov, np.asarray(vols)[None, :], ENROL_T) != np.asarray(flags, dtype=bool)).sum())


# --------------------------------------------------------------------------- structures V and P: rank rules
# average_ranks, rule_effect and principal_coordinate are copied verbatim from
# src/neurocausalpfn/prior/feature_rules.py at 0386acf (test_rule_grid.py checks them against that file).
def average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks 1..n of ``values``; equal values share the mean of their positions."""
    v = np.asarray(values, dtype=np.float64).ravel()
    _, inverse, counts = np.unique(v, return_inverse=True, return_counts=True)
    last = np.cumsum(counts)                       # last position of each distinct value
    return (last - (counts - 1) / 2.0)[inverse]


def rule_effect(values: np.ndarray, shape: str) -> np.ndarray:
    """feature_rules.rule_effect (0386acf): ``threshold`` +1 / 0 / -1 by thirds of (r - 0.5) / n, ``graded``
    (2 r - n - 1) / (n - 1)."""
    if shape not in ("threshold", "graded"):
        raise ValueError(f"unknown rule shape {shape!r}")
    bad = int((~np.isfinite(np.asarray(values, dtype=np.float64))).sum())
    if bad:
        raise ValueError(f"{bad} of {np.size(values)} values are not finite: they cannot be ranked")
    r = average_ranks(values)
    n = len(r)
    twice = np.rint(2.0 * r).astype(np.int64)      # 2 r is an integer: no rounding below
    if shape == "graded":
        return np.zeros(n) if n < 2 else (twice - n - 1) / float(n - 1)
    pos = 3 * (twice - 1)                          # 6 (r - 0.5), against 6 n / 3 and 6 n 2 / 3
    return np.where(pos > 4 * n, 1.0, np.where(pos < 2 * n, -1.0, 0.0))


def principal_coordinate(centroids: np.ndarray) -> np.ndarray:
    """feature_rules.principal_coordinate (0386acf): coordinate on the first principal axis of the given
    centroids (centred); the axis's largest component is made positive."""
    c = np.asarray(centroids, dtype=np.float64)
    if not np.isfinite(c).all():
        raise ValueError(f"{int((~np.isfinite(c)).any(axis=-1).sum())} of {len(c)} centroids are not finite")
    c = c - c.mean(axis=0, keepdims=True)
    if len(c) < 2:
        return np.zeros(len(c))
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    axis = vt[0]
    if axis[int(np.argmax(np.abs(axis)))] < 0:
        axis = -axis
    return c @ axis


def rank_rule(values, level: str) -> np.ndarray:
    """tau in [-1, 1] of each lesion from its scalar, among the lesions given (one trial's enrolled lesions).
    S0 = feature_rules' threshold, S4 = its graded shape; S1 to S3: q = (r - 0.5) / n, s_hi = g(q - 2/3),
    s_lo = g(1/3 - q), g logistic with the 10-90 % widths of RANK_WIDTH, tau = s_hi - s_lo."""
    if level == "S0":
        return rule_effect(values, "threshold")
    if level == "S4":
        return rule_effect(values, "graded")
    if level not in RANK_WIDTH:
        raise ValueError(f"unknown sharpness level {level!r}")
    r = average_ranks(values)
    q = (r - 0.5) / len(r)
    w = logistic_scale(RANK_WIDTH[level])
    return _sigmoid((q - 2.0 / 3.0) / w) - _sigmoid((1.0 / 3.0 - q) / w)


def rank_truth(scalar_enrolled, level: str):
    """(tau, p1, p0) for structures V and P: P(Y=1 | arm 1) = 0.5 + tau/2, P(Y=1 | arm 0) = 0.5 - tau/2."""
    tau = rank_rule(scalar_enrolled, level)
    return tau, 0.5 + tau / 2.0, 0.5 - tau / 2.0


# --------------------------------------------------------------------------- cells
@dataclass(frozen=True)
class Cell:
    structure: str            # H, V, P, N
    level: Optional[str]      # S0..S4 (None for N)
    t: Optional[float]        # threshold of H (None otherwise)
    outcome: str              # bin, cont

    @property
    def name(self) -> str:
        if self.structure == "N":
            return f"N-{self.outcome}"
        if self.structure == "H":
            return f"H-{self.level}-T{int(round(self.t * 100))}-{self.outcome}"
        return f"{self.structure}-{self.level}-{self.outcome}"

    @property
    def truth_key(self) -> str:
        """The truth (and so rungs a and e) does not depend on the outcome type (section 2.2)."""
        return self.name.rsplit("-", 1)[0]

    @property
    def in_prior(self) -> bool:
        """The Neuro-CausalPFN is inside its prior only at H, S0, binary (section 4)."""
        return self.structure == "H" and self.level == "S0" and self.outcome == "bin"


def _h(level, tkey, o="bin"):
    return Cell("H", level, THRESHOLDS[tkey], o)


# Protocol section 8, the 16 cells in the order given there.
CELLS16 = (
    _h("S0", "T5"),                                                            # 1. anchor
    _h("S1", "T5"), _h("S2", "T5"), _h("S3", "T5"), _h("S4", "T5"),            # 2. P1-P4, P6, P12
    Cell("N", None, None, "bin"),                                              # 3. P9
    _h("S0", "T3"), _h("S4", "T3"), _h("S0", "T8"), _h("S4", "T8"),            # 4. P5
    _h("S0", "T5", "cont"), _h("S4", "T5", "cont"),                            # 5. P7
    Cell("V", "S0", None, "bin"), Cell("V", "S4", None, "bin"),                # 6. P11
    Cell("P", "S0", None, "bin"), Cell("P", "S4", None, "bin"),
)
ANCHOR = CELLS16[0]


# Draft 10. Protocol section 2.3, the 49 cells in the order of its table: block 1 (H: S x T x O = 30), block 2 (V and
# P: five levels binary = 10, S0 and S4 continuous = 4), block 3 (C: graded and discrete binary, graded continuous),
# block 4 (the null, binary and continuous).
def _c(form, o="bin"):
    return Cell("C", form, None, o)


CELLS49 = (
    tuple(_h(lv, tk, o) for tk in ("T3", "T5", "T8") for lv in SHARPNESS for o in OUTCOMES)
    + tuple(Cell(x, lv, None, "bin") for x in ("V", "P") for lv in SHARPNESS)
    + tuple(Cell(x, lv, None, "cont") for x in ("V", "P") for lv in ("S0", "S4"))
    + (_c("graded"), _c("discrete"), _c("graded", "cont"))
    + (Cell("N", None, None, "bin"), Cell("N", None, None, "cont"))
)
CELL_BY_NAME = {c.name: c for c in CELLS49}
# The 33 cells of job G1 in the launch order of grid33_launch.sh: within a rule the binary cell before the continuous
# one (the outcome-free rows are fitted once per rule); then block 2, the null, and block 3 last (it waits for
# RULE_C). The order changes no number: every cell has its own files and reads the same draws.
CELLS33 = tuple(CELL_BY_NAME[n] for n in (
    "H-S1-T5-cont", "H-S2-T5-cont", "H-S3-T5-cont",
    "H-S1-T3-bin", "H-S1-T3-cont", "H-S2-T3-bin", "H-S2-T3-cont", "H-S3-T3-bin", "H-S3-T3-cont",
    "H-S0-T3-cont", "H-S4-T3-cont",
    "H-S1-T8-bin", "H-S1-T8-cont", "H-S2-T8-bin", "H-S2-T8-cont", "H-S3-T8-bin", "H-S3-T8-cont",
    "H-S0-T8-cont", "H-S4-T8-cont",
    "V-S1-bin", "V-S2-bin", "V-S3-bin", "P-S1-bin", "P-S2-bin", "P-S3-bin",
    "V-S0-cont", "V-S4-cont", "P-S0-cont", "P-S4-cont",
    "N-cont",
    "C-graded-bin", "C-graded-cont", "C-discrete-bin",
))


# --------------------------------------------------------------------------- structure C: the grid's reading
# The registration (protocol section 2.2, row C) fixes alpha, beta, the headroom, the two forms and the matching of the
# scale to H-S0-T5 (coverage_score_rule.py). It leaves the points below open. Each is a field of RuleCSpec without a
# default; RULE_C stayed None until Cesar answered (draft 10); draft 11 sets it below (RULE_C_ANSWERS).
RULE_C_SETTLED = (
    "alpha 0.25 and beta 0.30, the midpoints of the class's ranges (protocol 2.2, row C)",
    "effect headroom on: c <= (1 - alpha) / beta = 2.5 (row C)",
    "two arms: tau = c beta D (S_A - S_B); arm A is treatment 1, arm B treatment 0, as every grid trial (row C)",
    "outcome probability per arm mu0 + c beta S D, as the class (row C, column 'Outcome probability')",
    "gamma: it acts only on the class's allocation; the grid allocates 1:1 at random in every cell (protocol 2.1), "
    "so 'gamma at its default' (a range, (0, 1)) enters nothing",
    "binary and continuous outcomes, the common random numbers, the cells C-graded-bin, C-discrete-bin, "
    "C-graded-cont (2.1, 2.2, 2.3)",
)
RULE_C_QUESTIONS = (
    "Q1 (read): which coverages a trial's D, S_A and S_B read. The class reads D from one half and S_A from the "
    "other half of one atlas split, each a Dirichlet-weighted sum over the 16 networks, and S_B from a second "
    "weighting of the column D reads (intersynth_theory.py lines 97-99, 211-212, 264); weights are drawn per "
    "process. A grid trial has one network and its two halves A (treatment 1) and B (treatment 0). Open: which "
    "halves or networks, and fixed or drawn weights (with which seed).",
    "Q2 (scale_pool): the pool of the 95th percentile that scales D, S_A and S_B (and of the discrete form's "
    "quantile): the trial's enrolled rows (which include other stored folds' test images as context, coverage only), "
    "the trial's enrolled validation images, or every listed image (4,119, UCLH test-fold images among them: under "
    "the standing rule 'nothing on the UCLH test folds' this one may be excluded).",
    "Q3 (target_scope, target_rows, discrete_scale, on_cap): what 'the root mean square of tau of cell H-S0-T5' is "
    "and where it is matched. (i) Section 4 says M-0's PEHE is that quantity; aggregated as section 5 (root mean "
    "square over a pseudo-fold's held-out validation images, mean over pseudo-folds, trials, splits) it gives one "
    "scale c for all 32 trials ('pehe0'); other readings: per trial ('trial') or over the 32 trials' rows together "
    "('pooled'), on the trial's rows or its validation images. (ii) The discrete form gets its own match or the "
    "graded form's c. (iii) The registration holds a contradiction: with headroom on c <= 2.5, so |tau| <= 0.75 "
    "D |S_A - S_B|, which cannot reach a step's root mean square near 1; which of the two holds ('cap': the cap, "
    "the shortfall recorded; 'stop').",
    "Q4 (disc_frac): 'that quantile set to the share of enrolled lesions with a half above 5 %'. (i) That share is 1 "
    "by the enrolment rule (every enrolled lesion has a half above 5 %), so read literally the form is degenerate. "
    "(ii) The direction: the class's disc_frac is the fraction susceptible, cut at the (1 - frac) quantile; a cut "
    "AT the share's quantile is the opposite (at share 1, nearly everyone susceptible against no one). (iii) One "
    "fraction for both arms, as the class (line 104), or one per arm (half A's share for S_A, half B's for S_B). "
    "(iv) Over which lesions: one trial or the 32, enrolled rows or validation images.",
    "Q5 (m_a_inputs): rung a's inputs ('the coverages D and S read'): the scores as the rule reads them (binarised "
    "in the discrete form), the continuous scaled scores, or the raw coverages before scaling.",
)


@dataclass(frozen=True)
class RuleCSpec:
    """The grid's answers to RULE_C_QUESTIONS. No field has a default.

    ``read(cov, vols, j1, j0)``: cov [n_rows, 64] every half of every network of both splits for the rows given (the
    coverage cache's columns), vols [64], j1 and j0 the trial's half of treatment 1 and 0 -> (d_raw, sa_raw, sb_raw).
    ``disc_frac(ctx)``: ctx = dict(cov [n_images, 64], vols, trials, i, rows (callable: trial -> boolean row mask),
    is_val) -> (frac_A, frac_B), equal when one fraction serves both arms."""
    name: str
    read: Callable            # Q1
    scale_pool: str           # Q2: "trial", "trial_validation" or "listing"
    target_scope: str         # Q3 (i): "pehe0", "trial" or "pooled"
    target_rows: str          # Q3 (i): "trial" or "trial_validation" ("pehe0" reads held-out validation images)
    discrete_scale: str       # Q3 (ii): "own_match" or "graded_factor"
    on_cap: str               # Q3 (iii): "cap" or "stop"
    disc_frac: Callable       # Q4
    m_a_inputs: str           # Q5: "as_read", "continuous" or "raw"

    CHOICES = {"scale_pool": ("trial", "trial_validation", "listing"), "target_scope": ("pehe0", "trial", "pooled"),
               "target_rows": ("trial", "trial_validation"), "discrete_scale": ("own_match", "graded_factor"),
               "on_cap": ("cap", "stop"), "m_a_inputs": ("as_read", "continuous", "raw")}

    def __post_init__(self):
        for k, allowed in self.CHOICES.items():
            if getattr(self, k) not in allowed:
                raise ValueError(f"RuleCSpec.{k} = {getattr(self, k)!r}; one of {allowed}")
        if self.target_scope == "pehe0" and self.target_rows != "trial_validation":
            raise ValueError("target_scope 'pehe0' is read on held-out validation images: target_rows 'trial_validation'")
        if not (callable(self.read) and callable(self.disc_frac)):
            raise ValueError("RuleCSpec.read and RuleCSpec.disc_frac must be callables")

    def record(self) -> Dict[str, str]:
        """What the calibration record keeps of the spec: the choices and the md5 of the two callables' source, so a
        changed reading under the same name is seen."""
        import inspect
        src = lambda f: hashlib.md5(inspect.getsource(f).encode()).hexdigest()
        return {"name": self.name, **{k: getattr(self, k) for k in self.CHOICES},
                "read_md5": src(self.read), "disc_frac_md5": src(self.disc_frac)}


# --------------------------------------------------------------------------- structure C: the decided reading
# Draft 11. Cesar's decisions of 18 Dec 2026, 20:17 London (board; his 20:21 change only says to run now), on the five
# points above, fixed before any rule C result was seen. One answer per question, in the words of the decision.
RULE_C_ANSWERS = {
    "Q1": "the trial's own network only: half A (treatment 1) for the treated arm's score S_A, half B (treatment 0) "
          "for the control arm's score S_B, fixed weights (one network, weight 1), no random draw; D, the "
          "disruption score, is how much of the trial's whole network is damaged: the covered voxels of both halves "
          "over the network's voxels (read_own_network)",
    "Q2": "scale_pool 'trial_validation': the 95th percentile of each score over the trial's enrolled validation "
          "images; never the listing (UCLH test folds)",
    "Q3": "target_scope 'pehe0', target_rows 'trial_validation': one scale c for all 32 trials, matched to the spread "
          "of the true effects (the error of predicting no effect, M-0's PEHE as section 5 aggregates it) of the "
          "reference cell H-S0-T5, never to an estimator's error; discrete_scale 'own_match' (the discrete form gets "
          "its own c); on_cap 'cap': the headroom cap is kept and the shortfall recorded (rule_c.json summary)",
    "Q4": "the discrete form as the theory defines it: one susceptible fraction per arm, cut at the (1 - frac) "
          "quantile of the arm's scaled score over the trial's enrolled validation images (the class's direction, "
          "coverage_score_rule.discrete_threshold); the theory draws frac per process from a range and does not fix "
          "it, so frac is the share of the trial's enrolled validation images that the 5 % step makes susceptible "
          "for that half (frac_step_share). Recorded as an amendment (RULE_C_AMENDMENT)",
    "Q5": "m_a_inputs 'continuous': the truth-fed fit (rung a, and the S-learner on the true quantities, M-b) "
          "receives the continuous scaled scores D, S_A, S_B, as it receives the continuous coverage in the other "
          "cells",
}
RULE_C_AMENDMENT = (
    "Amendment to protocol section 2.2, row C (Cesar, 18 Dec 2026, decision 4): the registered sentence 'that quantile "
    "set to the share of enrolled lesions with a half above 5 %' is degenerate (that share is 1 by the enrolment rule). "
    "It is replaced by: per arm, a fraction frac of the trial's enrolled validation images is susceptible, cut at the "
    "(1 - frac) quantile of that arm's scaled score over the same images, with frac the share of those images whose "
    "half is above 5 % by voxel count (the 5 % step's share for that half). A half that no image covers above 5 % "
    "makes no image susceptible to that arm.")


def read_own_network(cov, vols, j1, j0):
    """Q1, decided (RULE_C_ANSWERS): the raw scores of one trial's rows from its own network only. ``cov`` [n, 64]
    coverage of every half (columns of the coverage cache), ``vols`` [64] the halves' voxel counts, ``j1``/``j0`` the
    trial's half of treatment 1 (A) and 0 (B). Returns (d_raw, sa_raw, sb_raw): D the whole network's covered
    fraction, (c_A v_A + c_B v_B) / (v_A + v_B); S_A = c_A; S_B = c_B. Fixed weights: no draw."""
    cov = np.asarray(cov, dtype=np.float64)
    ca, cb = cov[:, j1], cov[:, j0]
    va, vb = float(vols[j1]), float(vols[j0])
    if va <= 0 or vb <= 0:
        raise ValueError("a half of the trial's network has no voxels")
    return (ca * va + cb * vb) / (va + vb), ca, cb


def frac_step_share(ctx):
    """Q4, decided (RULE_C_ANSWERS, RULE_C_AMENDMENT): per arm, the share of the trial's enrolled validation images
    whose half is above 5 % by voxel count (step_hits at the enrolment threshold) -> (frac_A, frac_B). ``ctx`` as
    RuleCSpec says: cov, vols, trials, i, rows (trial -> boolean row mask), is_val (boolean over the listing)."""
    _, _, j1, j0 = ctx["trials"][ctx["i"]]
    r = np.asarray(ctx["rows"](ctx["i"]), dtype=bool) & np.asarray(ctx["is_val"], dtype=bool)
    if not r.any():
        raise ValueError(f"trial {ctx['i']} enrols no validation image: no susceptible fraction")
    cov, vols = ctx["cov"], ctx["vols"]
    return (float(step_hits(cov[r, j1], vols[j1], ENROL_T).mean()),
            float(step_hits(cov[r, j0], vols[j0], ENROL_T).mean()))


RULE_C: Optional[RuleCSpec] = RuleCSpec(
    name="Cesar, 18 Dec 2026, 20:17 London (board)", read=read_own_network, scale_pool="trial_validation",
    target_scope="pehe0", target_rows="trial_validation", discrete_scale="own_match", on_cap="cap",
    disc_frac=frac_step_share, m_a_inputs="continuous")


def rule_c_open() -> bool:
    return RULE_C is None


def cells_from_names(names) -> Tuple[Cell, ...]:
    """Only the 49 cells of protocol section 2.3 can be run with this code (draft 9: the 16 of section 8); anything
    else is refused. The C cells are refused while RULE_C is None."""
    out = []
    for n in names:
        if n not in CELL_BY_NAME:
            raise ValueError(f"{n!r} is not one of the 49 cells of protocol section 2.3: {sorted(CELL_BY_NAME)}")
        if CELL_BY_NAME[n].structure == "C" and rule_c_open():
            raise ValueError(f"{n}: rule C is not runnable until the registration answers RULE_C_QUESTIONS:\n  "
                             + "\n  ".join(RULE_C_QUESTIONS))
        out.append(CELL_BY_NAME[n])
    return tuple(out)


def truth(cell: Cell, cov_a, cov_b, vol_a, vol_b, scalar=None, rule_c=None):
    """(tau, p1, p0) over the trial's enrolled lesions (rows in the same order as the inputs). ``scalar``: lesion
    volume (V) or principal coordinate (P) of the same lesions; the ranks are cut among them. ``rule_c`` (draft 10,
    structure C only): the scores of the same rows and the trial's calibration, from rule_c_scores."""
    if cell.structure == "H":
        return two_halves(cov_a, cov_b, vol_a, vol_b, cell.t, cell.level)
    if cell.structure in ("V", "P"):
        if scalar is None:
            raise ValueError(f"{cell.name} needs the lesions' {'volume' if cell.structure == 'V' else 'coordinate'}")
        return rank_truth(scalar, cell.level)
    if cell.structure == "C":
        if rule_c is None:
            raise ValueError(f"{cell.name} needs the rule C scores and calibration (rule_c_scores)")
        return csr.effect(rule_c["D"], rule_c["S_A"], rule_c["S_B"], rule_c["factor"])
    n = len(np.atleast_1d(cov_a))
    return np.zeros(n), np.full(n, 0.5), np.full(n, 0.5)


def true_quantities(cell: Cell, cov_a, cov_b, scalar=None, rule_c=None) -> Optional[np.ndarray]:
    """The inputs of rungs a and b (section 4): c_A, c_B (H); the volume (V); the coordinate (P); none for N;
    draft 10: D, S_A, S_B for C ("the coverages D and S read"; which form of S is Q5)."""
    if cell.structure == "H":
        return np.column_stack([np.asarray(cov_a, float), np.asarray(cov_b, float)])
    if cell.structure in ("V", "P"):
        return np.asarray(scalar, float).reshape(-1, 1)
    if cell.structure == "C":
        return np.column_stack([rule_c[k] for k in rule_c["m_a_keys"]])
    return None


def rule_c_scores(cell: Cell, d_raw, sa_raw, sb_raw, calib: Dict, spec: RuleCSpec) -> Dict:
    """Draft 10. The scores of one trial's rows under its calibration (grid_run.calibrate_rule_c): D, S_A, S_B
    scaled by the pool's 95th percentile and clipped; in the discrete form S_A and S_B binarised at the trial's
    thresholds; the form's scale c. Returns the dict that truth() and true_quantities() read."""
    if cell.structure != "C" or cell.level not in C_FORMS:
        raise ValueError(f"{cell.name} is not a rule C cell")
    D = csr.scaled(d_raw, calib["scale_d"])
    S_A, S_B = csr.scaled(sa_raw, calib["scale_sa"]), csr.scaled(sb_raw, calib["scale_sb"])
    out = {"D": D, "S_A_cont": S_A, "S_B_cont": S_B}
    if cell.level == "discrete":
        out["S_A"], out["S_B"] = csr.binarise(S_A, calib["thr_a"]), csr.binarise(S_B, calib["thr_b"])
    else:
        out["S_A"], out["S_B"] = S_A, S_B
    out["factor"] = float(calib[f"factor_{cell.level}"])
    out["D_raw"], out["S_A_raw"], out["S_B_raw"] = (np.asarray(x, dtype=np.float64) for x in (d_raw, sa_raw, sb_raw))
    out["m_a_keys"] = {"as_read": ("D", "S_A", "S_B"), "continuous": ("D", "S_A_cont", "S_B_cont"),
                       "raw": ("D_raw", "S_A_raw", "S_B_raw")}[spec.m_a_inputs]
    return out


# --------------------------------------------------------------------------- common random numbers
def _stream(seed: int, replicate: int, split: str, network: int) -> np.random.Generator:
    """One generator per (seed, replicate, split, network): the same for every cell, level and estimator;
    independent across trials, so the 16 deficits stay separate units of the paired intervals."""
    tag = int(hashlib.sha256(f"grid19|{split}|{network}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(replicate), tag]))


def _open_uniform(rng: np.random.Generator, n: int) -> np.ndarray:
    """Uniforms strictly inside (0, 1), so Phi^-1 is finite."""
    return (rng.integers(0, 2 ** 53, size=n, dtype=np.int64).astype(np.float64) + 0.5) / float(2 ** 53)


def crn_draws(seed: int, replicate: int, split: str, network: int, n_images: int) -> Dict[str, np.ndarray]:
    """Per listed image: the allocation uniform and one outcome uniform per arm. Index by listing position."""
    rng = _stream(seed, replicate, split, network)
    return {"u_alloc": _open_uniform(rng, n_images), "u1": _open_uniform(rng, n_images),
            "u0": _open_uniform(rng, n_images)}


def allocate(draws: Dict[str, np.ndarray], idx) -> np.ndarray:
    """1:1 at random (BIAS 0): W = 1[u_alloc < 0.5], a fair coin per patient as GilesTrial at BIAS 0."""
    return (draws["u_alloc"][np.asarray(idx)] < 0.5).astype(np.int64)


def outcomes(draws: Dict[str, np.ndarray], idx, W, p1, p0, outcome: str) -> np.ndarray:
    """Y for the rows ``idx`` (listing positions) under arm W, from the arm's own uniform."""
    idx = np.asarray(idx)
    W = np.asarray(W)
    u = np.where(W == 1, draws["u1"][idx], draws["u0"][idx])
    p = np.where(W == 1, np.asarray(p1, float), np.asarray(p0, float))
    if outcome == "bin":
        return (u < p).astype(np.float64)
    if outcome == "cont":
        from scipy.special import ndtri
        return p + SIGMA_CONT * ndtri(u)
    raise ValueError(f"unknown outcome type {outcome!r}")
