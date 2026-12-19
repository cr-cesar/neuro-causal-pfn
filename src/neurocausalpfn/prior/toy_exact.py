"""A toy prior whose exact answer is known (job J, 29 Nov 2026; in the repository since 18 Dec 2026).

No patient data: every covariate is simulated. train_pfn._build_prior builds it
for cfg["prior"]["kind"] == "toy_exact" (d from cfg["prior"]["d"], default 50).

Why: on this prior the Bayes-optimal estimate of the CATE has a closed form,
so the error of a network trained on the prior splits exactly into
    PEHE^2(network) = PEHE^2(Bayes) + E[(network - Bayes)^2]   (in expectation),
and the second term is the amortisation gap (GPU_queue_preliminary.md, job J;
estimands.md, sensitivity (2)). The final prior has no such closed form.

The prior (one simulated trial = one process):
- d covariates, X ~ N(0, I_d) (d = 50 by default, the width of the final
  model's latents, so the same network can be trained unchanged).
- Allocation T ~ Bernoulli(1/2): a randomised trial.
- A structure g: with probability pi_null, no subgroup (g = 0); otherwise one
  coordinate j in 1..d, uniformly, and the subgroup s(x) = 1[x_j > 0].
- Outcome probabilities, one per cell: p[t, s] ~ Beta(a, b) independently
  (for g = 0 one per arm, p[t]). Y ~ Bernoulli(p[T, s(X)]).
- So mu_t(x) = p[t, s_g(x)] and CATE(x) = p[1, s_g(x)] - p[0, s_g(x)].

Exact posterior: for each g the marginal likelihood is a product of
Beta-Binomial terms over its cells; P(g | data) follows by enumeration over
d + 1 structures; E[mu_t(x) | data] = sum_g P(g | data) (a + k) / (a + b + n)
with k successes of n in x's cell under g. The posterior mean of the CATE is
the difference of the two, and it minimises the expected squared error.

Interface: ToyExactPrior.sample_batch(B, n_context=None) returns the keys of
NeuroPriorCohort.sample_batch (cohort.py:446-452, R siena agent 25 Nov):
Xc, Tc, Yc, Xq, Tq, mu_q, mu0, mu1, plus "processes". Hooking it into
train_pfn._build_prior is Cesar's one-line change (README.md).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy.special import betaln, logsumexp


@dataclass
class ToyExactPrior:
    d: int = 50
    n_query: int = 64
    ctx_min: int = 256
    ctx_max: int = 3000
    a: float = 2.0
    b: float = 2.0
    pi_null: float = 0.2
    seed: int = 0
    rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self):
        if self.d < 1 or not (0.0 < self.pi_null < 1.0) or self.a <= 0 or self.b <= 0:
            raise ValueError("d >= 1, 0 < pi_null < 1, a > 0, b > 0")
        self.rng = np.random.default_rng(self.seed)
        self.d_x = self.d

    # ----------------------------------------------------------------- draws
    def context_size(self) -> int:
        lo, hi = math.log(self.ctx_min), math.log(self.ctx_max)
        return int(round(math.exp(self.rng.uniform(lo, hi))))

    def draw_process(self) -> Dict:
        rng = self.rng
        g = 0 if rng.random() < self.pi_null else int(rng.integers(1, self.d + 1))
        p = rng.beta(self.a, self.b, size=(2, 2))
        if g == 0:
            p[:, 1] = p[:, 0]                       # one probability per arm
        return dict(g=g, p=p)

    @staticmethod
    def cell(X: np.ndarray, g: int) -> np.ndarray:
        return (X[:, g - 1] > 0).astype(int) if g > 0 else np.zeros(X.shape[0], int)

    def sample_one(self, n: int) -> Dict:
        rng = self.rng
        proc = self.draw_process()
        g, p = proc["g"], proc["p"]
        Xc = rng.standard_normal((n, self.d))
        Tc = rng.integers(0, 2, n)
        Yc = (rng.random(n) < p[Tc, self.cell(Xc, g)]).astype(float)
        Xq = rng.standard_normal((self.n_query, self.d))
        sq = self.cell(Xq, g)
        mu0, mu1 = p[0, sq], p[1, sq]
        Tq = rng.integers(0, 2, self.n_query)
        mu_q = np.where(Tq == 1, mu1, mu0)
        return dict(Xc=Xc, Tc=Tc.astype(float), Yc=Yc, Xq=Xq, Tq=Tq.astype(float),
                    mu_q=mu_q, mu0=mu0, mu1=mu1, process=proc)

    def sample_batch(self, B: int, n_context: Optional[int] = None) -> Dict:
        n = int(n_context) if n_context is not None else self.context_size()
        items = [self.sample_one(n) for _ in range(B)]
        keys = ("Xc", "Tc", "Yc", "Xq", "Tq", "mu_q", "mu0", "mu1")
        out = {k: np.stack([it[k] for it in items], axis=0) for k in keys}
        out["processes"] = [it["process"] for it in items]
        return out

    # ------------------------------------------------------ exact posterior
    def log_prior_g(self) -> np.ndarray:
        lp = np.full(self.d + 1, math.log((1 - self.pi_null) / self.d))
        lp[0] = math.log(self.pi_null)
        return lp

    def _counts(self, Xc, Tc, Yc):
        """k[t, s, j], n[t, s, j] for every split j (s = 1[x_j > 0]); j = 0 is no split."""
        S = (np.asarray(Xc) > 0).astype(float)                   # [n, d]
        T = np.asarray(Tc).astype(int)
        Y = np.asarray(Yc).astype(float)
        k = np.zeros((2, 2, self.d + 1))
        m = np.zeros((2, 2, self.d + 1))
        for t in (0, 1):
            w = (T == t).astype(float)
            n_t, k_t = w.sum(), (w * Y).sum()
            n1, k1 = w @ S, (w * Y) @ S                           # [d]
            m[t, 1, 1:], k[t, 1, 1:] = n1, k1
            m[t, 0, 1:], k[t, 0, 1:] = n_t - n1, k_t - k1
            m[t, 0, 0], k[t, 0, 0] = n_t, k_t                     # g = 0: one cell per arm
        return k, m

    def posterior(self, Xc, Tc, Yc) -> Dict[str, np.ndarray]:
        k, m = self._counts(Xc, Tc, Yc)
        a, b = self.a, self.b
        cell_ml = betaln(a + k, b + m - k) - betaln(a, b)          # [2, 2, d+1]
        ll = cell_ml.sum(axis=(0, 1))
        ll[0] = cell_ml[:, 0, 0].sum()                             # g = 0 has no s = 1 cells
        lw = self.log_prior_g() + ll
        w = np.exp(lw - logsumexp(lw))
        mean = (a + k) / (a + b + m)                               # [2, 2, d+1]
        return dict(weights=w, cell_mean=mean, log_evidence=float(logsumexp(lw)))

    def bayes_potential_outcomes(self, Xc, Tc, Yc, Xq):
        post = self.posterior(Xc, Tc, Yc)
        w, cm = post["weights"], post["cell_mean"]
        Sq = (np.asarray(Xq) > 0).astype(int)                      # [nq, d]
        out = []
        for t in (0, 1):
            per_g = np.empty((Sq.shape[0], self.d + 1))
            per_g[:, 0] = cm[t, 0, 0]
            per_g[:, 1:] = np.where(Sq == 1, cm[t, 1, 1:], cm[t, 0, 1:])
            out.append(per_g @ w)
        return out[0], out[1]

    def bayes_cate(self, Xc, Tc, Yc, Xq) -> np.ndarray:
        m0, m1 = self.bayes_potential_outcomes(Xc, Tc, Yc, Xq)
        return m1 - m0


def pehe(est: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(est) - np.asarray(truth)) ** 2)))


def eval_trials(n_trials: int = 1000, seed: int = 2000, **kw) -> List[Dict]:
    """Fixed evaluation trials, drawn once from their own seed (never the training seed)."""
    pr = ToyExactPrior(seed=seed, **kw)
    return [dict(pr.sample_one(pr.context_size()), trial=i) for i in range(n_trials)]
