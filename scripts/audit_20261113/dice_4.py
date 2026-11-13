"""Item 4 of the request of 13 Nov (Cesar): the check with the images. Scores nothing: only overlap between
binarised lesion masks (> 0.5), exact Dice from sparse voxel sets. Group and fold come from the fold table and are
used inside the code only. Three distributions:
  1. reference: Dice between pairs of validation images that share a group;
  2. for each validation image, the highest Dice against the test images;
  3. for each test image, the highest Dice against the other test images.
Deciles and the counts at or above 0.7, 0.8, 0.9, 0.95 and exactly 1. No file name or identifier is written.
    python dice_4.py LESION_DIR FOLD_TABLE OUT_PREFIX
"""
import glob, os, sys
import nibabel as nib, numpy as np, pandas as pd
from scipy import sparse

les, ft, out = sys.argv[1:4]
t = pd.read_csv(ft, dtype=str); t["base"] = t.filename.map(os.path.basename)
files = sorted(glob.glob(os.path.join(glob.escape(les), "*.nii*")))
names = [os.path.basename(f) for f in files]
info = t.set_index("base").reindex(names)
assert info.group.notna().all(), "fold table does not cover the lesion folder"
rows, cols = [], []
for i, f in enumerate(files):
    idx = np.flatnonzero(np.asarray(nib.load(f).get_fdata()).ravel() > 0.5)
    rows.append(np.full(len(idx), i)); cols.append(idx)
X = sparse.csr_matrix((np.ones(sum(map(len, cols)), np.float32), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(len(files), 91 * 109 * 91))
size = np.asarray(X.sum(1)).ravel()
val = np.flatnonzero(info.fold.values == "-1"); test = np.flatnonzero(info.fold.values != "-1")
print(f"images {len(files)}; validation {len(val)}; test {len(test)}; empty masks {int((size == 0).sum())}", flush=True)


def dice(a, b):
    inter = (X[a] @ X[b].T).toarray()
    den = size[a][:, None] + size[b][None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, 2 * inter / den, np.nan)


# 1. pairs of validation images sharing a group
g = info.group.values; ref = []
for grp in pd.unique(g[val]):
    m = val[g[val] == grp]
    if len(m) > 1:
        D = dice(m, m); iu = np.triu_indices(len(m), 1); ref += list(D[iu])
# 2. validation vs test; 3. test vs other test
best_vt = np.concatenate([np.nanmax(dice(val[i:i + 200], test), axis=1) for i in range(0, len(val), 200)])
best_tt = []
for i in range(0, len(test), 200):
    D = dice(test[i:i + 200], test)
    for k in range(D.shape[0]):
        D[k, i + k] = np.nan
    best_tt.append(np.nanmax(D, axis=1))
best_tt = np.concatenate(best_tt)


def summary(name, x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    r = dict(distribution=name, n=len(x), **{f"q{q}": float(np.quantile(x, q / 10)) for q in range(0, 11)})
    r.update({f"n_ge_{c}": int((x >= c).sum()) for c in (0.7, 0.8, 0.9, 0.95)}); r["n_eq_1"] = int((x >= 1 - 1e-9).sum())
    return r


s = pd.DataFrame([summary("1_validation_pairs_same_group", ref), summary("2_validation_best_vs_test", best_vt),
                  summary("3_test_best_vs_other_test", best_tt)])
s.to_csv(out + "_dice_summary.csv", index=False)
# how many test patients are behind validation images that look like the same patient (at the reference median and above)
thr = float(np.nanmedian(ref)) if len(ref) else np.nan
print(s.round(3).to_string(index=False))
print(f"reference median {thr:.3f}; validation images with best Dice vs test >= that: {int((best_vt >= thr).sum())}")
