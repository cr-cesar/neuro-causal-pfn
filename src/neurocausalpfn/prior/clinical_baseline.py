"""Clinical baseline on the virtual trial (secondary analysis, 11 Dec 2026).

Question: how much of what an encoder's latents give the fixed estimator could
three routine clinical variables give instead? On one representation (V1 in
the plan), in every trial (network x split), the patients with NIHSS recorded
are kept (amended 12 Dec 2026, see "Which patients are kept" below), and the
fixed estimator (default TabPFN as an S-learner, the same classifier and
learner as the primary scoring) is fitted three times on that same subset:

- ``latents``: the representation alone;
- ``clinical``: NIHSS, age and sex alone;
- ``latents+clinical``: both, columns concatenated.

The trial itself is the primary scoring's trial: same folds, same slice of
susceptible patients, same ``MIN_N`` rule on the full slice, and the same
simulated allocation W and response Y (``GilesTrial`` with the fold's seed,
run on the full training slice). Only then are the patients missing any
clinical variable removed, from the training side (with their simulated W and
Y) and from the evaluation side. So the subset is a restriction of the
primary trial, not a new trial, and the three fits see exactly the same
patients with exactly the same W and Y. A fold whose kept training side
falls below ``MIN_N``, or loses every evaluation patient, or has one arm
empty, is skipped and reported.

Which patients are kept (César, 12 Dec 2026, replacing the 11 Dec
complete-case rule). NIHSS is required: a clinical baseline without severity
is not one. Age and sex are not required by default: TabPFN-3.5, the fixed
estimator, takes missing feature values natively (its input check accepts
NaN in X; the v3.5 architecture records a NaN indicator per cell and then
imputes the training mean, as TabPFN v2 does), so a missing age or sex is
passed as missing (``require=("nihss",)``). In the virtual trials missingness
cannot relate to the effect, which depends only on the map. For an estimator
without native missing values the rule is ``choose_rule``: sex is dropped as a
variable if requiring it loses more than 5 % of the patients with NIHSS, age
only if requiring it loses more than 20 %; otherwise the variable is required.
The two thresholds were fixed before any count was read. Latents alone are
always fitted on the same patients as the clinical variables.

Clinical values enter the estimator as they are (NIHSS points, age in years,
sex 1 = male / 0 = female, nan = missing), with no scaling: the primary
scoring applies none to the latents either.

Output: one row per (deficit, fold, feature set) with the counts (enrolled on
the evaluation side before and after the restriction, and per arm on the
training side) and every PEHE column of ``score_predictions``; the rows of one
(deficit, fold) carry the same ``subset_md5``, the digest of the patients used.

Learners (César, 19 Dec 2026, recorded as an amendment before the clinical
baseline's next read). The three fits are scored with each of the primary
scoring's learners: ``learner="one"`` (S-learner, primary), ``"two"``
(T-learner) and ``"dr"``, the secondary DR-learner of
``giles_replica._fit_predict_dr``, exactly as the encoders are scored: the
classifier's probabilities as outcome models, cross-fitted over ``dr_folds``
folds seeded with ``dr_seed`` inside the kept training side, the known
propensity 0.5, and the regressor registered under the classifier's name as
final stage. Its rows carry ``learner_analysis = "secondary"`` (the encoders'
DR rows carry ``analysis = "secondary"``; the clinical driver keeps
``analysis`` for its own label). It needs the randomised allocation, so a
scenario with allocation bias is refused, as in ``evaluate_representation``.

Clinical sources. ``CLINICAL_SOURCES`` maps a source name to a loader
``(path, filenames) -> array [n, 3]`` (nan = missing), row-aligned with the
image list. ``table`` reads a CSV (see ``load_clinical_table``). ``soop`` is
the hook for the SOOP cohort, to be written when its files are in hand: the
three fits are the same, only the loader differs.
"""
from __future__ import annotations

import hashlib
import os
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from . import giles_replica as gr

CLINICAL_COLUMNS = ("nihss", "age", "sex")
FEATURE_SETS = ("latents", "clinical", "latents+clinical")
# S-learner (primary), T-learner, DR-learner (secondary); César, 19 Dec 2026
LEARNERS = ("one", "two", "dr")
DEFAULT_REQUIRE = ("nihss",)
# fixed estimators that take a missing feature value as missing (TabPFN-3.5)
NAN_NATIVE = frozenset({"tabpfn"})
# César, 12 Dec 2026: fixed before any count was read
SEX_MAX_LOSS = 0.05
AGE_MAX_LOSS = 0.20

_MISSING = {"", "NA", "N/A", "NAN", "NONE", "NULL", "."}
_MALE = {"M", "MALE", "1", "1.0"}
_FEMALE = {"F", "FEMALE", "0", "0.0"}


def _sex(raw) -> float:
    tok = str(raw).strip().upper()
    if tok in _MALE:
        return 1.0
    if tok in _FEMALE:
        return 0.0
    return float("nan")


def _number(raw) -> float:
    tok = str(raw).strip()
    if tok.upper() in _MISSING:
        return float("nan")
    try:
        return float(tok)
    except ValueError:
        return float("nan")


def load_clinical_table(path: str, filenames: Sequence[str]) -> np.ndarray:
    """``[n, 3]`` array (nihss, age, sex; nan = missing) row-aligned with
    ``filenames``, read from a CSV with columns nihss, age, sex and a key
    column: ``filename`` (the image file name, the key of the scoring's label
    table and fold table) or ``id`` (the image id of the Phase 1b label files,
    ``phase1b.labels.image_id``). Headers are case-insensitive. Sex is M/F,
    male/female or 1/0 (1 = male); any other value, an empty cell or NA is
    missing. Images absent from the table are missing on all three."""
    import pandas as pd

    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"clinical table not found: {path!r}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    cols = {c.strip().lower(): c for c in df.columns}
    absent = [c for c in CLINICAL_COLUMNS if c not in cols]
    if absent:
        raise ValueError(f"{path}: missing column(s) {absent} (found {list(df.columns)})")
    if "filename" in cols:
        keys = [os.path.basename(str(f)).strip() for f in df[cols["filename"]]]
        key_of = lambda f: os.path.basename(f)                           # noqa: E731
    elif "id" in cols:
        from ..phase1b.labels import image_id
        keys = [str(k).strip() for k in df[cols["id"]]]
        key_of = image_id
    else:
        raise ValueError(f"{path}: needs a 'filename' or an 'id' column (found {list(df.columns)})")
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path}: a key is listed twice")
    rows = {}
    for k, nihss, age, sex in zip(keys, df[cols["nihss"]], df[cols["age"]], df[cols["sex"]]):
        rows[k] = (_number(nihss), _number(age), _sex(sex))
    nan3 = (float("nan"),) * 3
    return np.array([rows.get(key_of(f), nan3) for f in filenames], dtype=float).reshape(-1, 3)


def _soop_loader(path: str, filenames: Sequence[str]) -> np.ndarray:
    raise NotImplementedError("SOOP clinical loading is not written yet: add a loader returning "
                              "[n, 3] (nihss, age, sex; nan = missing) row-aligned with the images")


CLINICAL_SOURCES: Dict[str, Callable] = {"table": load_clinical_table, "soop": _soop_loader}


def _columns(names: Sequence[str]):
    bad = [c for c in names if c not in CLINICAL_COLUMNS]
    if bad:
        raise ValueError(f"unknown clinical column(s) {bad}; choose from {CLINICAL_COLUMNS}")
    return [CLINICAL_COLUMNS.index(c) for c in names]


def keep_mask(clinical: np.ndarray, require: Sequence[str] = DEFAULT_REQUIRE) -> np.ndarray:
    """True for the rows with every variable of ``require`` recorded."""
    clinical = np.asarray(clinical, dtype=float)
    return np.isfinite(clinical[:, _columns(require)]).all(axis=1)


def complete_mask(clinical: np.ndarray) -> np.ndarray:
    """True for the rows with NIHSS, age and sex all recorded."""
    return keep_mask(clinical, CLINICAL_COLUMNS)


KEEP_OPTIONS = (("nihss",), ("nihss", "age"), ("nihss", "sex"), ("nihss", "age", "sex"))


def option_counts(clinical: np.ndarray, rows=None) -> Dict[str, int]:
    """Patients kept under each option of ``KEEP_OPTIONS`` (keys "nihss",
    "nihss+age", ...), among ``rows`` (a boolean mask or indices; all rows by
    default). Counts only."""
    clinical = np.asarray(clinical, dtype=float)
    if rows is not None:
        clinical = clinical[rows]
    return {"+".join(o): int(keep_mask(clinical, o).sum()) for o in KEEP_OPTIONS}


def choose_rule(counts: Dict[str, int], nan_native: bool):
    """``(require, drop, reason)`` from the counts of ``option_counts`` alone
    (never from an effect error). With a fixed estimator that takes missing
    values: require NIHSS only and drop nothing. Otherwise (César, 12 Dec):
    age is dropped as a variable only if requiring it loses more than
    ``AGE_MAX_LOSS`` of the patients with NIHSS, sex if requiring it loses
    more than ``SEX_MAX_LOSS``; a variable not dropped is required."""
    n = counts["nihss"]
    if n <= 0:
        raise ValueError("no patient has NIHSS recorded")
    if nan_native:
        return ("nihss",), (), "missing age or sex passed as missing (estimator takes missing values)"
    age_loss = 1 - counts["nihss+age"] / n
    keep_age = age_loss <= AGE_MAX_LOSS
    base = counts["nihss+age"] if keep_age else n
    with_sex = counts["nihss+age+sex"] if keep_age else counts["nihss+sex"]
    sex_loss = (base - with_sex) / n
    keep_sex = sex_loss <= SEX_MAX_LOSS
    require = ("nihss",) + (("age",) if keep_age else ()) + (("sex",) if keep_sex else ())
    drop = tuple(c for c, k in (("age", keep_age), ("sex", keep_sex)) if not k)
    reason = (f"requiring age loses {age_loss:.1%} (limit {AGE_MAX_LOSS:.0%}), "
              f"requiring sex loses {sex_loss:.1%} (limit {SEX_MAX_LOSS:.0%})")
    return require, drop, reason


def _features(which: str, Z: np.ndarray, C: np.ndarray) -> np.ndarray:
    if which == "latents":
        return Z
    if which == "clinical":
        return C
    return np.hstack([Z, C])


def evaluate_clinical_baseline(Z, clinical: np.ndarray, labels_df, pairs, scenario: Dict,
                               folds: Sequence[Tuple[np.ndarray, np.ndarray]],
                               deficits: Optional[Sequence[int]] = None,
                               classifier: str = "tabpfn", learner: str = "one",
                               feature_sets: Sequence[str] = FEATURE_SETS,
                               require: Sequence[str] = DEFAULT_REQUIRE,
                               drop: Sequence[str] = (),
                               allow_missing: Optional[bool] = None,
                               dr_folds: int = 5, dr_seed: int = 0,
                               collect_preds: Optional[list] = None):
    """Per-(deficit, fold, feature set) rows of the three fits on the kept
    subset of each trial (the patients with every variable of ``require``
    recorded; NIHSS must be among them). ``drop``: clinical variables left
    out of the features (the fallback of ``choose_rule``). A missing value in
    a variable used but not required is passed as nan, which only an
    estimator that takes missing values may receive: ``allow_missing``
    defaults to ``classifier in NAN_NATIVE``. ``Z`` is an array [n, d] or a per-fold
    lookup ``(tr_idx, te_idx) -> (Z_tr, Z_te)`` exactly as for
    ``giles_replica.evaluate_representation``; ``clinical`` is [n, 3]
    row-aligned with ``labels_df``. ``classifier`` / ``learner`` are the
    primary scoring's (default TabPFN, one-model = S-learner); ``learner="dr"``
    is the secondary DR-learner (see the module docstring), cross-fitted over
    ``dr_folds`` folds seeded with ``dr_seed``.

    ``collect_preds`` (28 Dec 2026, the external clinical read): a list that,
    when given, receives one dict per kept evaluation patient of every scored
    fit (filename, deficit, fold, features, learner, y_true, p1, p0), so a
    subset's per-fold value can be read from the same fits, as
    ``evaluate_representation``'s ``collect_preds`` does for the encoders. It
    changes nothing else: the rows returned are the same with or without it."""
    import pandas as pd

    if learner not in LEARNERS:
        raise ValueError(f"learner must be one of {LEARNERS}, got {learner!r}")
    if learner == "dr":
        if float(scenario.get("BIAS", 0.0)) != 0.0:
            raise ValueError("the DR-learner uses the known propensity 0.5 of a randomised trial; "
                             f"scenario has BIAS = {scenario.get('BIAS')}")
        if classifier not in gr.REGRESSORS:
            raise ValueError(f"the DR-learner of {classifier!r} needs a regressor registered under "
                             "the same name (its final stage); none is")
    clinical = np.asarray(clinical, dtype=float)
    if clinical.shape != (len(labels_df), len(CLINICAL_COLUMNS)):
        raise ValueError(f"clinical has shape {clinical.shape}, expected ({len(labels_df)}, 3)")
    require, drop = tuple(require), tuple(drop)
    if "nihss" not in require:
        raise ValueError("NIHSS is required: a clinical baseline without severity is not one")
    if "nihss" in drop or set(require) & set(drop):
        raise ValueError(f"a variable cannot be both required and dropped (require={require}, drop={drop})")
    use = [c for c in CLINICAL_COLUMNS if c not in drop]
    ok_all = keep_mask(clinical, require)
    C_use = clinical[:, _columns(use)]
    if allow_missing is None:
        allow_missing = classifier in NAN_NATIVE
    if not allow_missing and not np.isfinite(C_use[ok_all]).all():
        raise ValueError(f"classifier {classifier!r} is not known to take missing values, and a kept "
                         f"patient lacks one of {use}: require it, drop it, or pass allow_missing")
    i_age, i_sex = CLINICAL_COLUMNS.index("age"), CLINICAL_COLUMNS.index("sex")
    if learner == "dr":
        def fit(Xtr, W, Y, Xte, name):
            return gr._fit_predict_dr(Xtr, W, Y, Xte, name, dr_folds, dr_seed)
    else:
        fit = gr._fit_predict_one_model if learner == "one" else gr._fit_predict_two_model
    extra = ({"learner_analysis": "secondary", "dr_folds": int(dr_folds), "dr_seed": int(dr_seed)}
             if learner == "dr" else {"learner_analysis": "primary"})
    deficits = list(deficits) if deficits is not None else list(range(1, 17))
    files = labels_df["filename"].astype(str).to_numpy()
    rows = []
    for k, (tr_idx, te_idx) in enumerate(folds):
        df_tr, df_te = labels_df.iloc[tr_idx], labels_df.iloc[te_idx]
        Z_tr_all, Z_te_all = Z(tr_idx, te_idx) if callable(Z) else (Z[tr_idx], Z[te_idx])
        for d in deficits:
            sl_tr = gr.deficit_slice(df_tr.reset_index(drop=True), d)
            sl_te = gr.deficit_slice(df_te.reset_index(drop=True), d)
            # the primary scoring's rule, on the full slice: same set of trials
            if sl_tr is None or sl_te is None or len(sl_tr) < gr.MIN_N or not len(sl_te):
                continue
            name = gr.DEFICIT_NAMES[d - 1]
            trial = gr.GilesTrial(scenario["TE"], scenario["RE"], scenario["BIAS"],
                                  scenario["BIASTYPE"], k)
            W, Y = trial.simulate(sl_tr, pairs[d].centroids)
            true_ITE = sl_te["y_true"].to_numpy()
            mask_tr = ((df_tr[f"{name}_W0"] == 1) | (df_tr[f"{name}_W1"] == 1)).to_numpy()
            mask_te = ((df_te[f"{name}_W0"] == 1) | (df_te[f"{name}_W1"] == 1)).to_numpy()
            idx_tr, idx_te = np.asarray(tr_idx)[mask_tr], np.asarray(te_idx)[mask_te]
            keep_tr, keep_te = ok_all[idx_tr], ok_all[idx_te]
            base = {"deficit": name, "fold": k, "classifier": classifier, "learner": learner,
                    "require": "+".join(require), "dropped_vars": "+".join(drop),
                    "n_enrolled_eval": int(len(idx_te)),
                    "n_eval": int(keep_te.sum()),
                    "n_dropped_eval": int((~keep_te).sum()),
                    "n_missing_age_eval": int((~np.isfinite(clinical[idx_te[keep_te], i_age])).sum()),
                    "n_missing_sex_eval": int((~np.isfinite(clinical[idx_te[keep_te], i_sex])).sum()),
                    "n_enrolled_train": int(len(idx_tr)),
                    "n_train": int(keep_tr.sum()),
                    "n_dropped_train": int((~keep_tr).sum()),
                    "n_arm1_train": int((W[keep_tr] == 1).sum()),
                    "n_arm0_train": int((W[keep_tr] == 0).sum()),
                    "n_arm1_train_enrolled": int((W == 1).sum()),
                    "n_arm0_train_enrolled": int((W == 0).sum()), **extra, **scenario}
            skip = None
            if keep_tr.sum() < gr.MIN_N:
                skip = "kept training side below MIN_N"
            elif not keep_te.any():
                skip = "no kept evaluation patient"
            elif base["n_arm1_train"] == 0 or base["n_arm0_train"] == 0:
                skip = "an arm is empty after the restriction"
            if skip:
                rows.append({**base, "features": "", "skipped": skip})
                continue
            digest = hashlib.md5("\n".join(list(files[idx_tr[keep_tr]]) + ["|"]
                                           + list(files[idx_te[keep_te]])).encode()).hexdigest()
            Wk, Yk, tk = W[keep_tr], Y[keep_tr], true_ITE[keep_te]
            Ztr, Zte = Z_tr_all[mask_tr][keep_tr], Z_te_all[mask_te][keep_te]
            Ctr, Cte = C_use[idx_tr[keep_tr]], C_use[idx_te[keep_te]]
            for which in feature_sets:
                Xtr, Xte = _features(which, Ztr, Ctr), _features(which, Zte, Cte)
                p1, p0 = fit(Xtr, Wk, Yk, Xte, classifier)
                rows.append({**base, "features": which, "skipped": "", "subset_md5": digest,
                             "d_in": int(Xtr.shape[1]),
                             **gr.score_predictions(np.asarray(p1, float), np.asarray(p0, float), tk)})
                if collect_preds is not None:
                    p1a, p0a = np.asarray(p1, float).ravel(), np.asarray(p0, float).ravel()
                    for fn, yt, a1, a0 in zip(files[idx_te[keep_te]], tk, p1a, p0a):
                        collect_preds.append({"filename": str(fn), "deficit": name, "fold": k,
                                              "features": which, "learner": learner,
                                              "y_true": float(yt), "p1": float(a1), "p0": float(a0)})
    return pd.DataFrame(rows)


def per_trial(results, split: str, metric: str = "pehe_paper"):
    """One row per deficit of one split: counts (evaluation side summed over
    folds, so each patient once; training side as the mean per fold) and the
    metric of each feature set as the mean over folds, the primary scoring's
    per-trial value."""
    import pandas as pd

    if results.empty:
        return pd.DataFrame()
    out = []
    for name, sub in results.groupby("deficit", sort=False):
        firsts = sub.drop_duplicates(["fold"])
        done = sub[sub["skipped"] == ""]
        row = {"split": split, "deficit": name,
               "n_enrolled": int(firsts["n_enrolled_eval"].sum()),
               "n_kept": int(firsts["n_eval"].sum()),
               "n_dropped": int(firsts["n_dropped_eval"].sum()),
               "n_kept_missing_age": int(firsts["n_missing_age_eval"].sum()),
               "n_kept_missing_sex": int(firsts["n_missing_sex_eval"].sum()),
               "train_n_kept_per_fold": float(firsts["n_train"].mean()),
               "train_arm1_per_fold": float(firsts["n_arm1_train"].mean()),
               "train_arm0_per_fold": float(firsts["n_arm0_train"].mean()),
               "folds_scored": int(done["fold"].nunique()),
               "folds_skipped": int(firsts["fold"].nunique() - done["fold"].nunique())}
        for which in FEATURE_SETS:
            v = done.loc[done["features"] == which, metric]
            row[f"{metric}_{which}"] = float(v.mean()) if len(v) else float("nan")
        out.append(row)
    return pd.DataFrame(out)


COMPARISONS = (("latents", "clinical"), ("latents+clinical", "latents"),
               ("latents+clinical", "clinical"))


def paired_comparisons(trials, metric: str = "pehe_paper"):
    """The paired interval of the primary scoring (``eval.paired``) for each
    pair of feature sets: over the trials (network x split) and over the 16
    split means. A - B < 0 means A has the lower (better) PEHE."""
    import pandas as pd

    from ..eval.paired import paired_summary, split_mean

    key = trials["split"].astype(str) + "|" + trials["deficit"].astype(str)
    rows = []
    for a, b in COMPARISONS:
        ca, cb = f"{metric}_{a}", f"{metric}_{b}"
        for over, sa, sb in (("trials", pd.Series(trials[ca].to_numpy(), index=key),
                              pd.Series(trials[cb].to_numpy(), index=key)),
                             ("split_mean", split_mean(trials, ca), split_mean(trials, cb))):
            try:
                s = paired_summary(sa, sb, a, b)
            except ValueError as e:              # fewer than two finite trials
                s = {"label_a": a, "label_b": b, "error": str(e)}
            rows.append({"over": over, "metric": metric, **s})
    return pd.DataFrame(rows)
