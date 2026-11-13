"""Item 3.2 of the request of 13 Nov: how well do the 246 Brainnetome coverages predict the 80 rule coverages?

Validation images only (the 1,291 test sides of the ten pseudo-folds, extras_folds, clean context); the ten
pseudo-folds are the CV folds (patient-grouped by construction). For each of the 80 coverages (64 network halves +
16 whole networks): out-of-fold R^2 with ridge regression (RidgeCV) and with gradient boosting
(HistGradientBoostingRegressor). For each of the 64 half labels of the rule (coverage above the half's threshold,
as the benchmark): out-of-fold balanced accuracy, logistic regression and gradient boosting. Features
standardised on each training side. Aggregates only.
    PYTHONPATH=src:<per-fold tree> python bn_diagnostic.py FEATURES_NPZ REP_FOLDS IMAGES_DIR ATLAS_DIR GROUPS OUT_DIR
"""
import glob, os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.preprocessing import StandardScaler
from ncpfold.folds import load_groups
from ncpfold.score import extras_folds, extras_mask
from neurocausalpfn.prior import giles_replica as gr

feats_npz, rep, images_dir, atlas_dir, groups_f, out = sys.argv[1:7]
names = [os.path.basename(f) for f in sorted(glob.glob(os.path.join(glob.escape(images_dir), "*.nii*")))]
groups = load_groups(groups_f)
with np.load(feats_npz) as z:
    cov, keys = z["cov"], [str(k) for k in z["keys"]]
assert cov.shape[0] == len(names)
col = {k: i for i, k in enumerate(keys)}
X_all = cov[:, sorted(i for k, i in col.items() if k.startswith("second:"))]
assert X_all.shape[1] == 246, X_all.shape
stored = []
for p in sorted(glob.glob(os.path.join(glob.escape(rep), "fold*.npz"))):
    with np.load(p, allow_pickle=False) as z:
        assert [os.path.basename(str(f)) for f in z["files"]] == names
        stored.append((int(z["fold"]), z["tr_idx"].copy(), z["te_idx"].copy()))
stored.sort(key=lambda f: f[0])
val = extras_folds([(tr, te) for _, tr, te in stored], extras_mask(names, groups), names, groups, context="clean")
te_sets = [np.asarray(te) for _, te in val]
idx = np.concatenate(te_sets); fold_of = np.concatenate([np.full(len(t), k) for k, t in enumerate(te_sets)])
assert len(np.unique(idx)) == len(idx)
X = X_all[idx]
print(f"validation images {len(idx)} in {len(te_sets)} pseudo-folds", flush=True)

thr = {}
for s in ("receptor", "genetics"):
    pairs = gr.load_atlas_pairs(atlas_dir, s)
    for k in range(1, 17):
        for v, t in zip(pairs[k].vols, pairs[k].treatments):
            thr[(s, k, int(t))] = int(np.round(v * gr.ROI_THRESH)) / v
targets = [k for k in keys if k.startswith(("half:", "whole:"))]
assert len(targets) == 80, len(targets)


def oof(make, y, clf=False):
    pred = np.empty(len(y), dtype=float if not clf else int)
    for k in range(len(te_sets)):
        tr, te = fold_of != k, fold_of == k
        sc = StandardScaler().fit(X[tr]); m = make().fit(sc.transform(X[tr]), y[tr])
        pred[te] = m.predict(sc.transform(X[te]))
    return pred


rows = []
for key in targets:
    y = cov[idx, col[key]]
    r = dict(target=key, kind=key.split(":")[0], mean=float(y.mean()), share_nonzero=float((y > 0).mean()),
             r2_ridge=r2_score(y, oof(lambda: RidgeCV(alphas=np.logspace(-2, 4, 13)), y)),
             r2_gbm=r2_score(y, oof(lambda: HistGradientBoostingRegressor(random_state=0), y)))
    if key.startswith("half:"):
        _, s, net, t = key.split(":")
        lab = (y > thr[(s, int(net), int(t))]).astype(int)
        r.update(share_hit=float(lab.mean()))
        if 0 < lab.sum() < len(lab):
            r.update(balacc_logistic=balanced_accuracy_score(lab, oof(lambda: LogisticRegression(max_iter=2000), lab, True)),
                     balacc_gbm=balanced_accuracy_score(lab, oof(lambda: HistGradientBoostingClassifier(random_state=0), lab, True)))
    rows.append(r); print(key, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
d = pd.DataFrame(rows)
os.makedirs(out, exist_ok=True)
d.to_csv(os.path.join(out, "bn246_diagnostic.csv"), index=False)
summ = pd.DataFrame([dict(statistic=s, **{c: getattr(d[c], s)() for c in ("r2_ridge", "r2_gbm", "balacc_logistic", "balacc_gbm")})
                     for s in ("median", "min", "max")])
summ.to_csv(os.path.join(out, "bn246_diagnostic_summary.csv"), index=False)
print(summ.round(3).to_string(index=False))
