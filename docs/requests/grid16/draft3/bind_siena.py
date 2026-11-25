"""Scenario grid: the binding to run 1's learners. DRAFT 3, auditor, 24 Nov 2026: draft 2 with siena's binding
(step0/bind_siena.diff, written on siena 25 Nov, not run) and the binding audit's conditions (step0/AUDIT_binding.md):
the TabPFN environment guard, md5 pins of the label tables and constant_effect.py, sys.path changed once, and the
continuous S- and T-learners (new code, no anchor of their own: request revision 2, change 21).

risk_model is UNVERIFIED until siena answers questions (a) to (d) of AUDIT_binding.md section 1 (fit signature,
coef_ layout, scaling of the latents in b17_pass.py's const(), md5 of b17_pass.py). M-K has no anchor.

===================================================================================================================
ASSUMPTION S1 (siena only; step 0, point 1 of the request). Run 1's learners live in
scripts/audit_20261112/b13_oracle.py (commit 3dac4f6) on siena, in no local branch. The grid needs them in the four
call conventions below, with run 1's settings unchanged (TabPFN-3.5, regressor ensemble 8, the S- and T-learners of
run 1's panel, the final model as run 1 called it). If run 1 fitted rung a and rung e with different settings, each
has its own callable. The siena agent replaces each `_unbound(...)` on the right of
BIND with run 1's own callable, adapting argument order only, and names in its reply the function and line it bound.
Nothing else in this folder changes. The anchor gate (protocol section 6) is the proof that the binding is run 1's:
M-a 0.0096, M-e 0.2413, M-f1 0.2693, M-f2 0.2788 to four decimals, or the grid stops.
===================================================================================================================

Conventions (X arrays are float, rows = images; W in {0, 1}; Y float, binary 0/1 or real for continuous cells):
  regressor_a(Xtr, ytr, Xte) -> yhat                      rung a, and M-a' (TabPFN-3.5 regressor fitted to tau on
                                                          the true quantities, as run 1's rung a: ensemble 8)
  regressor_e(Xtr, ytr, Xte) -> yhat                      rung e, and M-eN (the same on the latents, as run 1's rung e)
  s_learner(Xtr, W, Y, Xte, outcome) -> (p1, p0)          rungs b, f1 (classifier if outcome == "bin", regressor if
                                                          "cont": the regressor form is new code, change 21)
  t_learner(Xtr, W, Y, Xte, outcome) -> (p1, p0)          M-T (the same two forms)
  risk_model(Xtr, W, Y, Xte) -> (p1, p0)                  M-K, the constant-effect logistic model of the scoring
                                                          pass (binary cells; scoring-pass branch on siena)
  run1_draws(split, network, pseudo_fold, rest_idx) -> (W, Y)
                                                          the anchor gate only: run 1's allocation and outcome for the
                                                          enrolled training rows ``rest_idx`` (listing positions, in
                                                          listing order). ``split`` "receptor" or "genetics";
                                                          ``network`` the deficit name of giles_replica.DEFICIT_NAMES
                                                          (a string, not 1-16); ``pseudo_fold`` 0-9 in the order
                                                          extras_folds returns them
  final_model: PFNEstimator(ckpt)(Xtr, W, Y, Xte) -> (p1, p0), src/neurocausalpfn/pfn/estimator.py at 69250c3,
               lines 95-135 (verified locally); three checkpoints, one per seed.
"""
from __future__ import annotations

import hashlib
import os
import sys
from typing import Callable, Dict, List, Optional

import numpy as np

# TabPFN settings read from the environment: TABPFN_MODEL_PATH and TABPFN_N_ESTIMATORS by pfn/panel.py make_tabpfn
# (69250c3), which, if set, silently swap the panel's "tabpfn" member (a fine-tuned checkpoint, another ensemble
# size; run 1 had both unset, R); TABPFN_MODEL_VERSION by tabpfn's own settings (env prefix TABPFN_, V in tabpfn
# 6.3.1 here), which would swap the weights of every TabPFN fit. The version tabpfn resolves is also recorded in
# provenance (grid_run.package_versions), since a .env file can set it too.
TABPFN_ENV = ("TABPFN_MODEL_PATH", "TABPFN_N_ESTIMATORS", "TABPFN_MODEL_VERSION")
# bindings that run but are not yet checked against run 1 or siena's answers; recorded in every cell file's settings
UNVERIFIED = ("risk_model",)


def env_guard() -> None:
    """Stop if the environment would change run 1's TabPFN settings (binding audit, condition 2)."""
    bad = [v for v in TABPFN_ENV if os.environ.get(v) is not None]
    if bad:
        raise SystemExit(f"{bad} set in the environment: run 1 had them unset; unset them before any run")


def md5_pin(path: str, expected: str) -> str:
    """Stop unless the file's md5 starts with ``expected`` (the full md5, or a prefix of at least 12 hex digits as
    siena reported it)."""
    if len(expected) < 12:
        raise ValueError(f"md5 pin {expected!r}: at least 12 hex digits")
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    got = h.hexdigest()
    if not got.startswith(expected.lower()):
        raise SystemExit(f"{path}: md5 {got}, pinned {expected}: the file differs from the one siena reported")
    return got


def _unbound(name: str) -> Callable:
    def f(*args, **kwargs):
        raise NotImplementedError(
            f"bind_siena.BIND[{name!r}] is not bound to run 1's learner yet (assumption S1, step 0 point 1)")
    f.unbound = True
    return f


# ---- siena's binding (proposed 25 Nov 2026, siena agent; NOT run). Run 1's callables, argument order adapted. ----
# Trees as run 1: scorer src ~/ncp_b13 (src = 1121036; b13_oracle.py at 3dac4f6, md5 b9f45b4ecb29 in 3dac4f6, 3f30e82,
# 4019a24, 74cb53f), per-fold tree ~/ncp_pf_b13 at 8c2203a; python ~/env_panel (tabpfn 9.2.0, model v3.5); device as
# run 1 ("auto" -> cuda). Helpers are needed above BIND because run1_draws needs run 1's label tables and atlas pairs.
import glob as _glob
import os as _os

_HOME = _os.path.expanduser("~")
_IMAGES = _os.path.join(_HOME, "export_bcb", "Full data", "disconnectomes")
_ATLAS = _os.path.join(_HOME, "export_bcb", "atlases")
_LABELS = _os.path.join(_HOME, "neuro-causal-pfn-perfold", "outputs_val_clean", "C1", "{split}", "labels",
                        "labels_{split}_disconnectomes_0836e4515c.csv")     # copied into every run-1 val tree by score_b13.sh
_LABELS_MD5 = {"receptor": "05dc2e9472084ba46b3c5a282b18abe2",          # step 0 answers, point 6 (V on siena)
               "genetics": "3b45e095a189687930534039b0428bd5"}


def _tabpfn_reg(Xtr, ytr, Xte):
    """b13_oracle.py (3dac4f6) lines 94-101, 111-120, 131: StandardScaler on the training side, then
    TabPFNRegressor(random_state=0 [repeat 0 of 'all'], device='auto', n_estimators='auto' [used 8],
    ignore_pretraining_limits=True); a constant target is returned as is. Rungs a and e used the same settings
    (logs a1_oracle_a_cov2_reg / e_latents_reg, 12 Nov: ensemble sizes used [8])."""
    from sklearn.preprocessing import StandardScaler
    from tabpfn import TabPFNRegressor
    ytr = np.asarray(ytr, float)
    if np.all(ytr == ytr[0]):
        return np.full(len(Xte), float(ytr[0]))
    sc = StandardScaler().fit(Xtr)
    m = TabPFNRegressor(random_state=0, device="auto", n_estimators="auto", ignore_pretraining_limits=True)
    return np.asarray(m.fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte)), float)


_PANEL = {}


def _panel_tabpfn():
    """Run 1's panel member: neurocausalpfn.pfn.panel.register_panel(['tabpfn']) (panel.py:263, make_tabpfn :156;
    n_estimators 'auto' [used 8], random_state 0, ignore_pretraining_limits, TABPFN_N_ESTIMATORS unset), one
    instance reused, as ncpfold.score.resolve_classifiers (score.py:337) registers it."""
    env_guard()
    if not _PANEL:
        from neurocausalpfn.pfn.panel import register_panel
        _PANEL.update(register_panel(["tabpfn"], warm_up=True))
    from neurocausalpfn.prior import giles_replica as gr
    return gr


# ---- continuous outcomes: NEW CODE (auditor, draft 3; request revision 2, change 21). Run 1's panel has classifiers
# only (step 0 point 9), so these are not run 1's learners and have no anchor of their own. They copy giles_replica's
# one- and two-model forms (69250c3 lines 457-479) with TabPFN-3.5's regressor in place of the classifier, and run 1's
# classifier settings (make_tabpfn: n_estimators 'auto', random_state 0, ignore_pretraining_limits, device 'auto';
# X raw, as float32 as LoggedClassifier passes it). Predictions are not clipped.
def _make_regressor():
    env_guard()
    os.environ.setdefault("TABPFN_MODEL_CACHE_SIZE", "2")     # as make_tabpfn: keep the model in memory (speed only)
    from tabpfn import TabPFNRegressor
    return TabPFNRegressor(random_state=0, device="auto", n_estimators="auto", ignore_pretraining_limits=True)


def _f32(X):
    return np.asarray(X, dtype=np.float32)


def _reg_one_model(Xtr, W, Y, Xte):
    """S-learner: one regressor on [X, W]; predicted at W = 1 and W = 0. A constant Y is returned as is."""
    Xtr, Xte, W, Y = _f32(Xtr), _f32(Xte), np.asarray(W), np.asarray(Y, dtype=np.float64)
    if len(set(Y.tolist())) <= 1:
        return np.full(len(Xte), float(Y[0])), np.full(len(Xte), float(Y[0]))     # two arrays, not one aliased
    m = _make_regressor()
    m.fit(np.hstack([Xtr, W.reshape(-1, 1).astype(np.float32)]), Y)
    p1 = m.predict(np.hstack([Xte, np.ones((len(Xte), 1), np.float32)]))
    p0 = m.predict(np.hstack([Xte, np.zeros((len(Xte), 1), np.float32)]))
    return np.asarray(p1, np.float64), np.asarray(p0, np.float64)


def _reg_two_model(Xtr, W, Y, Xte):
    """T-learner: one regressor per arm (1, then 0). An arm with a constant outcome returns it as is, an empty arm 0."""
    Xtr, Xte, W, Y = _f32(Xtr), _f32(Xte), np.asarray(W), np.asarray(Y, dtype=np.float64)
    p = []
    for w in (1, 0):
        Xw, Yw = Xtr[W == w], Y[W == w]
        if len(set(Yw.tolist())) <= 1:
            p.append(np.full(len(Xte), float(Yw[0]) if len(Yw) else 0.0))
        else:
            p.append(np.asarray(_make_regressor().fit(Xw, Yw).predict(Xte), np.float64))
    return p[0], p[1]


def _learner(one: bool):
    def f(Xtr, W, Y, Xte, outcome):
        if outcome == "cont":
            return (_reg_one_model if one else _reg_two_model)(Xtr, W, Y, Xte)
        if outcome != "bin":
            raise ValueError(f"outcome {outcome!r}: 'bin' or 'cont'")
        gr = _panel_tabpfn()
        fit = gr._fit_predict_one_model if one else gr._fit_predict_two_model     # giles_replica.py:487 / :474
        return fit(np.asarray(Xtr), np.asarray(W), np.asarray(Y), np.asarray(Xte), "tabpfn")
    return f


_B17 = _os.path.join(_HOME, "ncp_b17", "scripts", "audit_b17")
_CONST_MD5 = "d1a55f9ebade"            # constant_effect.py, prefix as siena reported it (step 0 answers, point 3)
_CONST = {}


def _risk_model(Xtr, W, Y, Xte):
    """UNVERIFIED until siena answers (a) to (d) of AUDIT_binding.md section 1: the fit signature (X, W, Y), the
    coef_ layout [intercept, allocation, latents...], whether b17_pass.py's const() scales the latents (the L2
    penalty C = 1 depends on scale), and b17_pass.py's md5. M-K has no anchor: a wrong reading runs without error.
    As siena bound it: the scoring pass's M-K, ConstantEffect() of ~/ncp_b17 scripts/audit_b17/constant_effect.py
    (branch brief17, 3702a93; last change 86f403e; md5 d1a55f9ebade), called as b17_pass.py's const() (lines
    254-258). Also to ask: which modules constant_effect.py imports from its own folder (they are not pinned).
    The folder is appended to sys.path once, after every installed package, so it can shadow nothing."""
    from scipy.special import expit
    if not _CONST:
        md5_pin(_os.path.join(_B17, "constant_effect.py"), _CONST_MD5)
        if _B17 not in sys.path:
            sys.path.append(_B17)
        from constant_effect import ConstantEffect
        _CONST["cls"] = ConstantEffect
    b = _CONST["cls"]().fit(Xtr, W, Y).coef_
    zq = b[0] + np.asarray(Xte, float) @ b[2:]
    return expit(zq + b[1]), expit(zq)


_DRAWS = {}


def _run1_draws(split, network, pseudo_fold, rest_idx):
    """Run 1's W and Y for the enrolled training rows: giles_replica.evaluate_representation (lines 700-702) with
    scenario 'ideal' (TE 1, RE 0, BIAS 0, observed; line 71), GilesTrial(k=pseudo_fold).simulate(slice, centroids),
    slice = deficit_slice(labels.iloc[rest_idx]) (line 185); no context cap (GILES_CONTEXT_CAP unset in run 1)."""
    import pandas as pd
    if split not in _DRAWS:
        md5_pin(_LABELS.format(split=split), _LABELS_MD5[split])
    from neurocausalpfn.prior import giles_replica as gr
    if split not in _DRAWS:
        lab = pd.read_csv(_LABELS.format(split=split))
        names = [_os.path.basename(f) for f in sorted(_glob.glob(_os.path.join(_glob.escape(_IMAGES), "*.nii*")))]
        if list(lab["filename"].map(_os.path.basename)) != names:
            raise SystemExit(f"run 1's {split} label table is not in listing order")
        _DRAWS[split] = (lab, gr.load_atlas_pairs(_ATLAS, split))
    lab, pairs = _DRAWS[split]
    d = gr.DEFICIT_NAMES.index(network) + 1
    sl = gr.deficit_slice(lab.iloc[np.asarray(rest_idx)].reset_index(drop=True), d)
    if sl is None or len(sl) != len(rest_idx):
        raise SystemExit(f"{split} {network} pseudo-fold {pseudo_fold}: rows passed are not all enrolled")
    sc = gr.HEADLINE_SCENARIOS["ideal"]
    trial = gr.GilesTrial(sc["TE"], sc["RE"], sc["BIAS"], sc["BIASTYPE"], int(pseudo_fold))
    return trial.simulate(sl, pairs[d].centroids)


BIND: Dict[str, Callable] = {
    "regressor_a": _tabpfn_reg,
    "regressor_e": _tabpfn_reg,
    "s_learner": _learner(one=True),
    "t_learner": _learner(one=False),
    "risk_model": _risk_model,
    "run1_draws": _run1_draws,
}
# ---------------------------------------------------------------------------------------------------------------


def final_models(ckpts: List[str], device: Optional[str] = None) -> List[Callable]:
    """The Neuro-CausalPFN, one estimator per seed, exactly as constructed in pfn/estimator.py (69250c3)."""
    from neurocausalpfn.pfn.estimator import PFNEstimator
    return [PFNEstimator(p, device=device) for p in ckpts]


def unbound_names(bind: Dict[str, Callable]) -> List[str]:
    return [k for k, f in bind.items() if getattr(f, "unbound", False)]


def estimators(final_ckpts: List[str], final_continuous: bool, device: Optional[str] = None) -> Dict:
    """The registry the runner reads. Refuses to start while any learner is unbound."""
    missing = unbound_names(BIND)
    if missing:
        raise SystemExit(f"unbound learners {missing}: bind them to run 1's (assumption S1) before any run")
    env_guard()
    return dict(BIND, final_model=final_models(final_ckpts, device) if final_ckpts else [],
                final_model_continuous=bool(final_continuous), unverified=list(UNVERIFIED))


def zero_effect(Xtr, ytr, Xte):
    """M-0, the predictor of no effect."""
    return np.zeros(len(Xte))
