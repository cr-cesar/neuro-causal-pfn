"""Clinical baseline on the virtual trial (secondary analysis, 11 Dec 2026).

Question: how much of what an encoder's latents give the fixed estimator could
three routine clinical variables give instead? On one representation (V1 in
the plan), in every trial (network x split), only the patients with NIHSS, age
and sex all recorded are kept, and the fixed estimator (default TabPFN as an
S-learner, the same classifier and learner as the primary scoring) is fitted
three times on that same subset:

- ``latents``: the representation alone;
- ``clinical``: NIHSS, age and sex alone;
- ``latents+clinical``: both, columns concatenated.

The trial itself is the primary scoring's trial: same folds, same slice of
susceptible patients, same ``MIN_N`` rule on the full slice, and the same
simulated allocation W and response Y (``GilesTrial`` with the fold's seed,
run on the full training slice). Only then are the patients missing any
clinical variable removed, from the training side (with their simulated W and
Y) and from the evaluation side. So the subset is a complete-case restriction
of the primary trial, not a new trial, and the three fits see exactly the same
patients with exactly the same W and Y. A fold whose complete-case training
side falls below ``MIN_N``, or loses every evaluation patient, or has one arm
empty, is skipped and reported.

Clinical values enter the estimator as they are (NIHSS points, age in years,
sex 1 = male / 0 = female), with no scaling: the primary scoring applies none
to the latents either.

Output: one row per (deficit, fold, feature set) with the counts (enrolled on
the evaluation side before and after the restriction, and per arm on the
training side) and every PEHE column of ``score_predictions``; the rows of one
(deficit, fold) carry the same ``subset_md5``, the digest of the patients used.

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


def complete_mask(clinical: np.ndarray) -> np.ndarray:
    """True for the rows with NIHSS, age and sex all recorded."""
    clinical = np.asarray(clinical, dtype=float)
    return np.isfinite(clinical).all(axis=1)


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
                               feature_sets: Sequence[str] = FEATURE_SETS):
    """Per-(deficit, fold, feature set) rows of the three fits on the
    complete-case subset of each trial. ``Z`` is an array [n, d] or a per-fold
    lookup ``(tr_idx, te_idx) -> (Z_tr, Z_te)`` exactly as for
    ``giles_replica.evaluate_representation``; ``clinical`` is [n, 3]
    row-aligned with ``labels_df``. ``classifier`` / ``learner`` are the
    primary scoring's (default TabPFN, one-model = S-learner)."""
    import pandas as pd

    if learner not in ("one", "two"):
        raise ValueError(f"learner must be 'one' or 'two', got {learner!r}")
    clinical = np.asarray(clinical, dtype=float)
    if clinical.shape != (len(labels_df), len(CLINICAL_COLUMNS)):
        raise ValueError(f"clinical has shape {clinical.shape}, expected ({len(labels_df)}, 3)")
    ok_all = complete_mask(clinical)
    fit = gr._fit_predict_one_model if learner == "one" else gr._fit_predict_two_model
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
                    "n_enrolled_eval": int(len(idx_te)),
                    "n_eval": int(keep_te.sum()),
                    "n_dropped_eval": int((~keep_te).sum()),
                    "n_enrolled_train": int(len(idx_tr)),
                    "n_train": int(keep_tr.sum()),
                    "n_dropped_train": int((~keep_tr).sum()),
                    "n_arm1_train": int((W[keep_tr] == 1).sum()),
                    "n_arm0_train": int((W[keep_tr] == 0).sum()),
                    "n_arm1_train_enrolled": int((W == 1).sum()),
                    "n_arm0_train_enrolled": int((W == 0).sum()), **scenario}
            skip = None
            if keep_tr.sum() < gr.MIN_N:
                skip = "complete-case training side below MIN_N"
            elif not keep_te.any():
                skip = "no complete-case evaluation patient"
            elif base["n_arm1_train"] == 0 or base["n_arm0_train"] == 0:
                skip = "an arm is empty after the restriction"
            if skip:
                rows.append({**base, "features": "", "skipped": skip})
                continue
            digest = hashlib.md5("\n".join(list(files[idx_tr[keep_tr]]) + ["|"]
                                           + list(files[idx_te[keep_te]])).encode()).hexdigest()
            Wk, Yk, tk = W[keep_tr], Y[keep_tr], true_ITE[keep_te]
            Ztr, Zte = Z_tr_all[mask_tr][keep_tr], Z_te_all[mask_te][keep_te]
            Ctr, Cte = clinical[idx_tr[keep_tr]], clinical[idx_te[keep_te]]
            for which in feature_sets:
                Xtr, Xte = _features(which, Ztr, Ctr), _features(which, Zte, Cte)
                p1, p0 = fit(Xtr, Wk, Yk, Xte, classifier)
                rows.append({**base, "features": which, "skipped": "", "subset_md5": digest,
                             "d_in": int(Xtr.shape[1]),
                             **gr.score_predictions(np.asarray(p1, float), np.asarray(p0, float), tk)})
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
               "n_complete": int(firsts["n_eval"].sum()),
               "n_dropped": int(firsts["n_dropped_eval"].sum()),
               "train_n_complete_per_fold": float(firsts["n_train"].mean()),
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
