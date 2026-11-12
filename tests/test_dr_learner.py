"""The doubly robust learner and risk (Brief 13 step 0): pseudo-outcome unbiased, constant effect recovered,
cross-fitting folds disjoint, the risk ranks the true effect above wrong ones."""
import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from neurocausalpfn.prior import dr_learner as dr


def _trial(n, tau_fn, seed=0, e_fn=None):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    mu0 = 0.45 + 0.15 * np.tanh(X[:, 1])                                # in (0.3, 0.6): mu1 stays in [0, 1]
    tau = tau_fn(X)
    mu1 = mu0 + tau
    e = np.full(n, 0.5) if e_fn is None else e_fn(X)
    W = (rng.random(n) < e).astype(int)
    Y = (rng.random(n) < np.where(W == 1, mu1, mu0)).astype(int)
    return X, W, Y, tau, mu1, mu0, e


def _lr():
    return LogisticRegression(max_iter=1000)


def _het(X):
    return 0.3 * np.sign(X[:, 0])


def test_pseudo_outcome_unbiased_with_true_nuisances():
    X, W, Y, tau, mu1, mu0, e = _trial(200_000, _het, seed=1)
    d = dr.pseudo_outcome(Y, W, mu1, mu0, e) - tau
    for m in (np.ones(len(d), bool), X[:, 0] > 0, X[:, 0] <= 0):       # overall and conditional on x
        assert abs(d[m].mean()) < 3 * d[m].std() / np.sqrt(m.sum())


def test_pseudo_outcome_unbiased_with_wrong_outcome_models_when_propensity_known():
    X, W, Y, tau, mu1, mu0, e = _trial(200_000, _het, seed=2)
    wrong = np.full(len(Y), 0.5)                                          # outcome models ignore x entirely
    d = dr.pseudo_outcome(Y, W, wrong, wrong, 0.5) - tau
    for m in (np.ones(len(d), bool), X[:, 0] > 0, X[:, 0] <= 0):
        assert abs(d[m].mean()) < 3 * d[m].std() / np.sqrt(m.sum())


def test_crossfit_pseudo_outcome_mean_is_the_average_effect():
    X, W, Y, tau, *_ = _trial(20_000, _het, seed=3)
    phi, _ = dr.crossfit_pseudo_outcome(X, W, Y, _lr, k=5, propensity=0.5)
    assert abs(phi.mean() - tau.mean()) < 3 * phi.std() / np.sqrt(len(phi))


def test_constant_effect_recovered():
    X, W, Y, tau, *_ = _trial(4_000, lambda X: np.full(len(X), 0.2), seed=4)
    Xq = np.random.default_rng(5).normal(size=(500, 3))
    p1, p0 = dr.DRLearner(_lr, LinearRegression, k=5)(X, W, Y, Xq)
    t = p1 - p0
    assert abs(t.mean() - 0.2) < 0.03
    assert t.std() < 0.05


def test_crossfit_folds_disjoint_and_cover_every_row():
    W = np.r_[np.zeros(37, int), np.ones(41, int)]
    folds = dr.crossfit_folds(W, k=5, seed=0)
    allrows = np.concatenate(folds)
    assert len(allrows) == len(W) and len(np.unique(allrows)) == len(W)
    for i, a in enumerate(folds):
        assert set(W[a]) == {0, 1}                                        # both arms in every fold
        for b in folds[i + 1:]:
            assert not set(a) & set(b)


def test_nuisances_never_see_the_rows_they_score():
    seen = []

    class Spy(LogisticRegression):
        def fit(self, X, y):
            seen.append(set(X[:, -1].astype(int)))
            return super().fit(X[:, :-1], y)

        def predict_proba(self, X):
            return super().predict_proba(X[:, :-1])

    X, W, Y, *_ = _trial(300, _het, seed=6)
    Xid = np.c_[X, np.arange(len(Y))]                                    # row id as the last column
    _, folds = dr.crossfit_pseudo_outcome(Xid, W, Y, Spy, k=5, propensity="estimate", propensity_model=Spy)
    assert len(seen) == 3 * len(folds)                                    # mu1, mu0 and e per fold
    for j, te in enumerate(folds):
        for fitted in seen[3 * j: 3 * j + 3]:
            assert not fitted & set(te.tolist())


def test_k_lowered_for_a_small_arm():
    W = np.r_[np.zeros(40, int), np.ones(3, int)]
    folds = dr.crossfit_folds(W, k=5)
    assert len(folds) == 3 and all(set(W[f]) == {0, 1} for f in folds)


def test_risk_ranks_the_true_effect_above_wrong_ones():
    X, W, Y, tau, *_ = _trial(5_000, _het, seed=7)
    phi, _ = dr.crossfit_pseudo_outcome(X, W, Y, _lr, k=5)
    r_true = dr.dr_risk(tau, phi)
    for wrong in (np.zeros_like(tau), -tau, 0.5 * tau, tau + 0.2):
        assert r_true < dr.dr_risk(wrong, phi)


def test_selection_picks_the_oracle_candidate():
    X, W, Y, *_ = _trial(3_000, _het, seed=8)

    def const(c):
        return lambda Xtr, W, Y, Xte: (np.full(len(Xte), 0.5 + c / 2), np.full(len(Xte), 0.5 - c / 2))

    def oracle(Xtr, W, Y, Xte):
        t = _het(Xte)
        return 0.5 + t / 2, 0.5 - t / 2

    best, risks = dr.select_by_dr_risk({"oracle": oracle, "zero": const(0.0), "flipped":
                                        lambda *a: oracle(*a)[::-1]}, X, W, Y, _lr)
    assert best == "oracle" and risks["oracle"] < risks["zero"] < risks["flipped"]


def test_estimated_propensity_corrects_biased_allocation():
    e_fn = lambda X: 1 / (1 + np.exp(-1.5 * X[:, 1]))                    # allocation follows x1, which moves mu0
    X, W, Y, tau, *_ = _trial(40_000, _het, seed=9, e_fn=e_fn)
    flat = lambda: _ConstantProba()
    phi_known, _ = dr.crossfit_pseudo_outcome(X, W, Y, flat, propensity=0.5)
    phi_est, _ = dr.crossfit_pseudo_outcome(X, W, Y, flat, propensity="estimate")
    se = phi_est.std() / np.sqrt(len(phi_est))
    assert abs(phi_est.mean() - tau.mean()) < 3 * se                     # right propensity rescues bad outcome models
    assert abs(phi_known.mean() - tau.mean()) > 3 * se                    # the wrong (0.5) one does not


class _ConstantProba:
    """An outcome model that ignores x: the arm's base rate."""
    classes_ = np.array([0, 1])

    def fit(self, X, y):
        self.p = float(np.mean(y))
        return self

    def predict_proba(self, X):
        return np.c_[np.full(len(X), 1 - self.p), np.full(len(X), self.p)]
