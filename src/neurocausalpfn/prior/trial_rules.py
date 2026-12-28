"""Other trial rules for Paper A's virtual trials (28 Dec 2026): the construct-shift check of b3 and the deficit x
rule analysis (registration 6.7 and 6.9; design 5.4.4 and 8.5).

The virtual trials of ``giles_replica`` keep their enrolment: network d's trial enrols the lesions that cover either
half of network d above the half cut, as ``deficit_slice`` does. A rule here replaces only the true effect of the
enrolled lesions and the way outcomes are drawn from it. Off by default: ``evaluate_representation(rule=None)`` is the
Giles trial, unchanged.

The rules, with their sources:

- ``volume_threshold``, ``volume_graded``, ``centroid_threshold``, ``centroid_graded``: the second family of rules,
  as run 2 scored them (Project Map, Map 8: "the five outcome rules of run 2") and as the Paper B scenario grid
  computes them inside each trial's enrolled lesions (``brief19/grid_code/draft11/rule_grid.py``, structures V and P,
  levels S0 and S4). The scalar is the lesion's volume (voxels of the binarised map, the label table's ``vol``) or the
  coordinate of its centroid on the first principal axis of the enrolled lesions' centroids. ``threshold``: the top
  third of the scalar has effect +1, the bottom third -1, the middle 0; ``graded``: linear in the rank from -1 to +1.
  ``average_ranks``, ``rule_effect`` and ``principal_coordinate`` are copied verbatim from
  ``src/neurocausalpfn/prior/feature_rules.py`` at 0386acf (branch jobG-rule-families), as the grid copies them.
  P(Y = 1 | arm 1) = 0.5 + tau / 2 and P(Y = 1 | arm 0) = 0.5 - tau / 2. The sign is fixed: the high end of the
  scalar has effect +1 (run 2's map; the grid's ``rank_truth``).
- ``coverage_s1`` to ``coverage_s4``: the graded coverage rules, the sharpness levels S1 to S4 of the grid's
  structure H at the half cut t (5 % by default): S1, S2 and S3 logistic in the half's coverage, centred at t, with
  10-90 % widths of 0.625, 2.5 and 5 percentage points; S4 linear, min(c / (2 t), 1). With s_A and s_B the two halves'
  responses (A the half mapped to treatment "1", the larger one): tau = s_A - s_B, P(Y = 1 | arm 1) = s_A,
  P(Y = 1 | arm 0) = s_B. S0 would be the Giles step itself, which is the default trial. These rules read the
  coverage fractions ``{deficit}_cov_W1`` and ``{deficit}_cov_W0`` of the label table
  (``label_images(coverage=True)``).
- ``null``: tau = 0, P = 0.5 in both arms: a negative control.

Common random numbers, as in the grid: one stream per (redraw, split, network), indexed by the image's position in
the label table (the sorted listing). Each image has one allocation uniform and one outcome uniform per arm; the
allocation is 1:1 at random (W = 1[u_alloc < 0.5]) and Y = 1[u_W < P_W]. So every encoder, rule and fold reads the
same draws, a draw belongs to the image and not to the fold, and encoders stay paired. Redraw r > 0 is its own
stream. Randomised allocation only (the ideal scenario): TE 1, RE 0, BIAS 0.

The true effect enters the replica's scales through y_true = (tau + 1) / 2, so ``pehe_paper`` is the RMS of
tau_hat - tau, as for the Giles trial (tau in {-1, 0, +1} there). For the threshold rules and the null, y_true is
0, 0.5 or 1 as in the Giles trial.
"""
from __future__ import annotations

import hashlib
from typing import Dict, Optional, Tuple

import numpy as np

RANK_RULES = {"volume_threshold": ("volume", "threshold"), "volume_graded": ("volume", "graded"),
              "centroid_threshold": ("centroid", "threshold"), "centroid_graded": ("centroid", "graded")}
LN9 = float(np.log(9.0))
COVERAGE_LEVELS = {"coverage_s1": 0.625, "coverage_s2": 2.5, "coverage_s3": 5.0, "coverage_s4": None}
RULES = tuple(RANK_RULES) + tuple(COVERAGE_LEVELS) + ("null",)
RULE_SEED = 20261228


# ----------------------------------------------------------------------------------------------- rank rules
# average_ranks, rule_effect and principal_coordinate: verbatim from feature_rules.py at 0386acf.
def average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks 1..n of ``values``; equal values share the mean of their positions."""
    v = np.asarray(values, dtype=np.float64).ravel()
    _, inverse, counts = np.unique(v, return_inverse=True, return_counts=True)
    last = np.cumsum(counts)                       # last position of each distinct value
    return (last - (counts - 1) / 2.0)[inverse]


def rule_effect(values: np.ndarray, shape: str) -> np.ndarray:
    """The effect in [-1, 1] of each lesion from its scalar, before the
    process's sign. ``threshold``: with r the average rank of a lesion among n,
    +1 when (r - 0.5) / n is above 2/3, -1 when it is below 1/3, else 0 (for n
    a multiple of 3 and no ties: n / 3 lesions each; a group of equal values
    goes where its mean rank falls, to 0 when it sits exactly on a cut).
    ``graded``: 2 (r - 1) / (n - 1) - 1, computed as (2 r - n - 1) / (n - 1)
    so that reversing the order of the values flips the sign exactly."""
    if shape not in ("threshold", "graded"):
        raise ValueError(f"unknown rule shape {shape!r}; choose from ('threshold', 'graded')")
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
    """Coordinate of each centroid on the first principal axis of the given
    centroids (centred). The axis's direction is fixed by making its largest
    component positive, so the coordinate does not depend on the solver."""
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


# ------------------------------------------------------------------------------------------- coverage rules
def _sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def half_response(cov, t: float, rule: str) -> np.ndarray:
    """s = g(c) of one half for the graded coverage rules (the grid's half_response, levels S1 to S4)."""
    c = np.asarray(cov, dtype=np.float64)
    if rule not in COVERAGE_LEVELS:
        raise ValueError(f"{rule!r} is not a coverage rule; choose from {tuple(COVERAGE_LEVELS)}")
    width = COVERAGE_LEVELS[rule]
    if width is None:
        return np.minimum(c / (2.0 * float(t)), 1.0)
    w = (width / 100.0) / (2.0 * LN9)
    return _sigmoid((c - float(t)) / w)


# ------------------------------------------------------------------------------------------------- truths
def enrolled_mask(labels_df, deficit_name: str) -> np.ndarray:
    """The rows network ``deficit_name``'s trial enrols: either half hit (``deficit_slice``'s rule)."""
    return ((labels_df[f"{deficit_name}_W0"] == 1) | (labels_df[f"{deficit_name}_W1"] == 1)).to_numpy()


def rule_truth(rule: str, labels_df, deficit_name: str, half_cut: float = 0.05
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(enrolled mask over the label table's rows, tau, p1, p0 over the enrolled rows, in table order).

    The rank rules rank among the trial's enrolled lesions of the whole table (every fold's training and evaluation
    images), so an image's effect is the same in every fold."""
    if rule not in RULES:
        raise ValueError(f"unknown trial rule {rule!r}; choose from {RULES}")
    m = enrolled_mask(labels_df, deficit_name)
    rows = labels_df.loc[m]
    n = int(m.sum())
    if rule == "null":
        return m, np.zeros(n), np.full(n, 0.5), np.full(n, 0.5)
    if rule in RANK_RULES:
        feature, shape = RANK_RULES[rule]
        if feature == "volume":
            scalar = rows["vol"].to_numpy(dtype=np.float64)
        else:
            scalar = principal_coordinate(rows[["centroid_x", "centroid_y", "centroid_z"]].to_numpy(dtype=np.float64))
        tau = rule_effect(scalar, shape)
        return m, tau, 0.5 + tau / 2.0, 0.5 - tau / 2.0
    cols = (f"{deficit_name}_cov_W1", f"{deficit_name}_cov_W0")
    missing = [c for c in cols if c not in labels_df.columns]
    if missing:
        raise ValueError(f"rule {rule!r} needs the label table's coverage columns {missing} "
                         "(label_images(coverage=True))")
    s_a = half_response(rows[cols[0]].to_numpy(dtype=np.float64), half_cut, rule)
    s_b = half_response(rows[cols[1]].to_numpy(dtype=np.float64), half_cut, rule)
    return m, s_a - s_b, s_a, s_b


# ------------------------------------------------------------------------------------- common random numbers
def _stream(split: str, deficit_name: str, redraw: int) -> np.random.Generator:
    tag = int(hashlib.sha256(f"paperA-rules|{split}|{deficit_name}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng(np.random.SeedSequence([RULE_SEED, int(redraw), tag]))


def _open_uniform(rng: np.random.Generator, n: int) -> np.ndarray:
    return (rng.integers(0, 2 ** 53, size=n, dtype=np.int64).astype(np.float64) + 0.5) / float(2 ** 53)


def crn_draws(split: str, deficit_name: str, n_rows: int, redraw: int = 0) -> Dict[str, np.ndarray]:
    """Per row of the label table: the allocation uniform and one outcome uniform per arm."""
    rng = _stream(split, deficit_name, redraw)
    return {"u_alloc": _open_uniform(rng, n_rows), "u1": _open_uniform(rng, n_rows),
            "u0": _open_uniform(rng, n_rows)}


def simulate(draws: Dict[str, np.ndarray], rows, p1, p0) -> Tuple[np.ndarray, np.ndarray]:
    """(W, Y) of the rows ``rows`` (positions in the label table) with arm probabilities p1, p0 (same order)."""
    rows = np.asarray(rows)
    W = (draws["u_alloc"][rows] < 0.5).astype(np.int64)
    u = np.where(W == 1, draws["u1"][rows], draws["u0"][rows])
    p = np.where(W == 1, np.asarray(p1, float), np.asarray(p0, float))
    return W, (u < p).astype(np.int64)


class RuleTrials:
    """Per network: the rule's truth over the whole label table and the draws, computed once and read per fold."""

    def __init__(self, rule: str, labels_df, split: str, half_cut: float = 0.05, redraw: int = 0):
        if rule not in RULES:
            raise ValueError(f"unknown trial rule {rule!r}; choose from {RULES}")
        self.rule, self.labels_df, self.split = rule, labels_df, str(split)
        self.half_cut, self.redraw = float(half_cut), int(redraw)
        self._cache: Dict[str, tuple] = {}

    def network(self, deficit_name: str):
        """(tau over all rows (nan off the trial), p1, p0 over all rows, draws)."""
        if deficit_name not in self._cache:
            n = len(self.labels_df)
            m, tau, p1, p0 = rule_truth(self.rule, self.labels_df, deficit_name, self.half_cut)
            full = [np.full(n, np.nan) for _ in range(3)]
            for arr, v in zip(full, (tau, p1, p0)):
                arr[m] = v
            self._cache[deficit_name] = (*full, crn_draws(self.split, deficit_name, n, self.redraw))
        return self._cache[deficit_name]

    def slices(self, deficit_name: str, rows_tr: np.ndarray, rows_te: np.ndarray
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(y_true of the training rows, W, Y, y_true of the evaluation rows); rows are label-table positions."""
        tau, p1, p0, draws = self.network(deficit_name)
        if np.isnan(tau[rows_tr]).any() or np.isnan(tau[rows_te]).any():
            raise ValueError(f"{deficit_name}: a row outside the trial's enrolment was asked for")
        W, Y = simulate(draws, rows_tr, p1[rows_tr], p0[rows_tr])
        return (tau[rows_tr] + 1.0) / 2.0, W, Y, (tau[rows_te] + 1.0) / 2.0


def record(rule: Optional[str], half_cut: float) -> Dict[str, object]:
    """What the results rows carry about the rule (nothing for the Giles trial)."""
    if rule is None:
        return {}
    out: Dict[str, object] = {"rule": rule}
    if rule in COVERAGE_LEVELS:
        out["rule_half_cut"] = float(half_cut)
    return out
