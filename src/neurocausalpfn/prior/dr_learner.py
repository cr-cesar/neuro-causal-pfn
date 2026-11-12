"""Doubly robust learner and doubly robust risk, cross-fitted inside one trial's context (Brief 13, step 0).

The AIPW pseudo-outcome of a context row with treatment W in {0, 1} and binary outcome Y is

    phi = mu1(x) - mu0(x) + W (Y - mu1(x)) / e(x) - (1 - W) (Y - mu0(x)) / (1 - e(x)),

with mu_w(x) = P(Y = 1 | X = x, W = w) and e(x) = P(W = 1 | X = x). E[phi | X = x] = tau(x) when either the
outcome models or the propensity are right; with the propensity known (randomised allocation, e = 0.5) it is
unbiased whatever the outcome models are.

Everything is cross-fitted inside the context: the rows are split into K disjoint folds, stratified by arm, and the
nuisances that give the pseudo-outcome of a row are fitted on the other K - 1 folds only.

- As an estimator (``DRLearner``): regress phi on X over the context (the final stage) and predict tau on the
  queries. It plugs into ``giles_replica.register_estimator`` like the PFNs: ``(Xtr, W, Y, Xte) -> (p1, p0)``. Only
  p1 - p0 is scored, so p0 is the arm-B outcome model fitted on the whole context and p1 = p0 + tau_hat.
- As a score (``dr_risk``, ``select_by_dr_risk``): the mean of (phi - tau_hat)^2 over the context, where tau_hat
  of a row comes from a candidate that never saw that row. Up to a term that does not depend on the candidate, it
  estimates the candidate's mean squared error against the true effect, without the true effect.

The propensity is the known 0.5 unless ``propensity="estimate"`` (biased allocation only), in which case a
cross-fitted logistic regression gives e(x), clipped to [clip, 1 - clip].
"""
import atexit
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

Propensity = Union[float, str]


def crossfit_folds(W: np.ndarray, k: int = 5, seed: int = 0) -> List[np.ndarray]:
    """K disjoint folds covering every row once, stratified by arm. ``k`` is lowered to the size of the smaller
    arm when that arm is small, so that every fold holds both arms."""
    W = np.asarray(W).astype(int)
    k = int(max(2, min(k, (W == 0).sum(), (W == 1).sum())))
    rng = np.random.default_rng(seed)
    folds: List[list] = [[] for _ in range(k)]
    for w in (0, 1):
        idx = rng.permutation(np.flatnonzero(W == w))
        for j, part in enumerate(np.array_split(idx, k)):
            folds[j].extend(part.tolist())
    return [np.array(sorted(f), dtype=int) for f in folds]


def pseudo_outcome(Y, W, mu1, mu0, e, clip: float = 0.01) -> np.ndarray:
    """The AIPW pseudo-outcome; ``e`` is a number or an array, clipped to [clip, 1 - clip]."""
    Y, W = np.asarray(Y, float), np.asarray(W, float)
    e = np.clip(np.broadcast_to(np.asarray(e, float), Y.shape), clip, 1 - clip)
    return mu1 - mu0 + W * (Y - mu1) / e - (1 - W) * (Y - mu0) / (1 - e)


def _fit_proba(factory: Callable, X: np.ndarray, y: np.ndarray, Xq: np.ndarray) -> np.ndarray:
    """P(y = 1) on Xq from a classifier fitted on (X, y); a constant when y has one class (or no rows)."""
    y = np.asarray(y).astype(int)
    if len(y) == 0:
        return np.full(len(Xq), 0.5)
    if len(np.unique(y)) == 1:
        return np.full(len(Xq), float(y[0]))
    m = factory()
    m.fit(X, y)
    p = m.predict_proba(Xq)
    return p[:, list(m.classes_).index(1)]


def _logistic():
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(max_iter=1000)


def crossfit_pseudo_outcome(X, W, Y, nuisance: Callable, k: int = 5, propensity: Propensity = 0.5,
                            seed: int = 0, clip: float = 0.01,
                            propensity_model: Optional[Callable] = None) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Cross-fitted pseudo-outcome of every context row, and the folds used. ``nuisance`` is a factory of
    sklearn-style classifiers (fit / predict_proba / classes_) for the two outcome models."""
    X, W, Y = np.asarray(X, float), np.asarray(W).astype(int), np.asarray(Y).astype(int)
    folds = crossfit_folds(W, k, seed)
    phi = np.empty(len(Y))
    for te in folds:
        tr = np.setdiff1d(np.arange(len(Y)), te)
        Xtr, Wtr, Ytr = X[tr], W[tr], Y[tr]
        mu1 = _fit_proba(nuisance, Xtr[Wtr == 1], Ytr[Wtr == 1], X[te])
        mu0 = _fit_proba(nuisance, Xtr[Wtr == 0], Ytr[Wtr == 0], X[te])
        if propensity == "estimate":
            e = _fit_proba(propensity_model or _logistic, Xtr, Wtr, X[te])
        else:
            e = float(propensity)
        phi[te] = pseudo_outcome(Y[te], W[te], mu1, mu0, e, clip)
    return phi, folds


def dr_risk(tau_hat: np.ndarray, phi: np.ndarray) -> float:
    """Doubly robust risk of a candidate: mean of (phi - tau_hat)^2 over the context rows. ``tau_hat`` must be
    out-of-fold (see ``select_by_dr_risk``); lower is better."""
    return float(np.mean((np.asarray(phi, float) - np.asarray(tau_hat, float)) ** 2))


def out_of_fold_tau(candidate: Callable, X, W, Y, folds: Sequence[np.ndarray]) -> np.ndarray:
    """tau_hat of every context row from ``candidate`` (an estimator ``(Xtr, W, Y, Xte) -> (p1, p0)``) given the
    other folds as its context, so that no row is predicted by a candidate that saw it."""
    X, W, Y = np.asarray(X, float), np.asarray(W).astype(int), np.asarray(Y).astype(int)
    out = np.empty(len(Y))
    for te in folds:
        tr = np.setdiff1d(np.arange(len(Y)), te)
        p1, p0 = candidate(X[tr], W[tr], Y[tr], X[te])
        out[te] = np.asarray(p1, float).ravel() - np.asarray(p0, float).ravel()
    return out


def select_by_dr_risk(candidates: Dict[str, Callable], X, W, Y, nuisance: Callable, k: int = 5,
                      propensity: Propensity = 0.5, seed: int = 0) -> Tuple[str, Dict[str, float]]:
    """The candidate with the lowest cross-fitted DR risk on this context, and every candidate's risk. The
    pseudo-outcomes and the candidates' out-of-fold predictions use the same folds."""
    phi, folds = crossfit_pseudo_outcome(X, W, Y, nuisance, k, propensity, seed)
    risks = {name: dr_risk(out_of_fold_tau(c, X, W, Y, folds), phi) for name, c in candidates.items()}
    return min(risks, key=risks.get), risks


class DRLearner:
    """DR-learner as an in-context estimator: cross-fitted pseudo-outcomes on the context, a final regressor of
    phi on X, tau_hat on the queries. ``nuisance`` and ``final`` are factories of sklearn-style models
    (``final`` needs fit / predict)."""

    def __init__(self, nuisance: Callable, final: Callable, k: int = 5, propensity: Propensity = 0.5,
                 seed: int = 0, clip: float = 0.01, label: str = "dr"):
        self.nuisance, self.final, self.k = nuisance, final, k
        self.propensity, self.seed, self.clip, self.label = propensity, seed, clip, label
        self.k_used: Counter = Counter()           # folds actually used per call (lowered for a small arm)
        atexit.register(self.report)

    def report(self) -> None:
        if self.k_used:
            print(f"{self.label}: {sum(self.k_used.values())} calls; cross-fitting folds used "
                  + ", ".join(f"K={k}: {n}" for k, n in sorted(self.k_used.items())), flush=True)

    def __call__(self, Xtr, W, Y, Xte):
        Xtr, Xte = np.asarray(Xtr, float), np.asarray(Xte, float)
        W, Y = np.asarray(W).astype(int), np.asarray(Y).astype(int)
        phi, folds = crossfit_pseudo_outcome(Xtr, W, Y, self.nuisance, self.k, self.propensity, self.seed, self.clip)
        if not self.k_used:
            print(f"{self.label}: K={self.k} requested, propensity {self.propensity}, clip {self.clip}", flush=True)
        self.k_used[len(folds)] += 1
        m = self.final()
        m.fit(Xtr, phi)
        if sum(self.k_used.values()) == 1:
            print(f"{self.label}: final stage ensemble size {getattr(m, 'n_estimators_', getattr(m, 'n_estimators', '?'))}",
                  flush=True)
        tau = np.clip(np.asarray(m.predict(Xte), float).ravel(), -1.0, 1.0)
        p0 = _fit_proba(self.nuisance, Xtr[W == 0], Y[W == 0], Xte)
        return p0 + tau, p0


def make_tabpfn_dr(propensity: Propensity = 0.5, k: int = 5, n_estimators="auto", seed: int = 0,
                   device: Optional[str] = None) -> DRLearner:
    """The DR-learner of Brief 10 task 4 / Brief 13: TabPFN-3.5 classifiers as outcome models, a TabPFN-3.5
    regressor as the final stage, K = 5 folds. ``n_estimators`` is TabPFN's ensemble size (forward passes per
    fit), "auto" as in the panel's TabPFN (8 with tabpfn 9.2.0; the resolved value is logged at the first call);
    with K = 5 one call makes 2K + 1 classifier fits and one regressor fit."""
    from tabpfn import TabPFNClassifier, TabPFNRegressor

    from neurocausalpfn.pfn.panel import _device

    dev = _device(device)
    kw = dict(device=dev, n_estimators=n_estimators, random_state=seed, ignore_pretraining_limits=True)
    from neurocausalpfn.pfn.panel import _version

    print(f"dr: TabPFN {_version('tabpfn')} on {dev}; outcome models TabPFNClassifier n_estimators={n_estimators}, "
          f"final stage TabPFNRegressor n_estimators={n_estimators}; K={k}; propensity {propensity}", flush=True)
    return DRLearner(lambda: TabPFNClassifier(**kw), lambda: TabPFNRegressor(**kw), k=k,
                     propensity=propensity, seed=seed)
