"""Item 2b of the request of 13 Nov (Cesar): which side is true? An aggregate test. Only counts leave.

Array side: each map binarised as the trials do (> giles_replica.DISCO_THRESH), split at the mid-sagittal index
(x < c low-x, x > c high-x, the middle plane x = c not counted; c = (nx - 1) / 2); "low-x" or "high-x" if at least
90 % of the counted voxels lie in that half, otherwise "both" (excluded). Clinical columns (participants table, the
labels name the side): left-body = MotorArmLeft + MotorLegLeft, right-body = MotorArmRight + MotorLegRight; a
patient enters the motor table if all four items are >= 0 and the two sums differ. Language (BestLanguage) and
neglect (ExtinctionInattention): 0 against >= 1, values < 0 excluded. Code -1 is excluded everywhere.
Maps are matched to table rows by the file stem without 'sub-' (as combined_manifest.py). Cells under 5 are
written as "under 5". No row, name or identifier is written.
    python side_2b.py IMAGES_DIR PARTICIPANTS.tsv OUT_PREFIX COHORT_LABEL
"""
import glob, os, sys
import nibabel as nib, numpy as np, pandas as pd
from neurocausalpfn.prior import giles_replica as gr

img_dir, table, out, label = sys.argv[1:5]


def stem(p):
    b = os.path.basename(p)
    for e in (".nii.gz", ".nii"):
        if b.endswith(e):
            b = b[: -len(e)]
    return b[4:] if b.startswith("sub-") else b


files = sorted(glob.glob(os.path.join(glob.escape(img_dir), "*.nii*")))
side = {}
for f in files:
    a = np.asarray(nib.load(f).get_fdata()) > gr.DISCO_THRESH
    nx = a.shape[0]; c = (nx - 1) / 2
    xs = np.nonzero(a)[0]
    lo, hi = int((xs < c).sum()), int((xs > c).sum())
    side[stem(f)] = "empty" if lo + hi == 0 else ("low-x" if lo >= 0.9 * (lo + hi) else ("high-x" if hi >= 0.9 * (lo + hi) else "both"))
t = pd.read_csv(table, sep=None, engine="python", dtype=str)
t["key"] = t.participant_id.str.strip().str.replace(r"^sub-", "", regex=True)
t["array_side"] = t.key.map(side)
m = t[t.array_side.notna()].copy()
num = lambda c: pd.to_numeric(m[c], errors="coerce")
L = num("S2NihssArrivalMotorArmLeft") + num("S2NihssArrivalMotorLegLeft")
R = num("S2NihssArrivalMotorArmRight") + num("S2NihssArrivalMotorLegRight")
ok4 = pd.concat([num(c) for c in ("S2NihssArrivalMotorArmLeft", "S2NihssArrivalMotorLegLeft", "S2NihssArrivalMotorArmRight",
                                  "S2NihssArrivalMotorLegRight")], axis=1).ge(0).all(axis=1)
m["motor"] = np.where(~ok4, "excluded: code < 0 or missing", np.where(L > R, "left-body", np.where(R > L, "right-body", "excluded: tie")))
for col, nm in (("S2NihssArrivalBestLanguage", "language"), ("S2NihssArrivalExtinctionInattention", "neglect")):
    v = num(col); m[nm] = np.where(v.isna() | (v < 0), "excluded", np.where(v >= 1, ">= 1", "0"))
lines = [f"cohort {label}: maps {len(files)}; matched to table rows {len(m)}; unmatched maps {len(files) - len(m)}",
         "array side: " + str(m.array_side.value_counts().to_dict()),
         "motor: " + str(m.motor.value_counts().to_dict())]
sided = m[m.array_side.isin(["low-x", "high-x"])]


def tab(col, keep):
    x = pd.crosstab(sided.array_side, sided[col]).reindex(index=["low-x", "high-x"], columns=keep, fill_value=0)
    return x


def fmt(x):
    return x.map(lambda v: "under 5" if 0 < v < 5 else str(v))


t1 = tab("motor", ["left-body", "right-body"]); t2 = tab("language", ["0", ">= 1"]); t3 = tab("neglect", ["0", ">= 1"])
n1 = int(t1.values.sum()); d1 = int(t1.loc["low-x", "right-body"] + t1.loc["high-x", "left-body"])
d2 = int(t1.loc["low-x", "left-body"] + t1.loc["high-x", "right-body"])
rate = lambda x, s: float(x.loc[s, ">= 1"] / x.loc[s].sum()) if x.loc[s].sum() else float("nan")
lang = {s: rate(t2, s) for s in ("low-x", "high-x")}; neg = {s: rate(t3, s) for s in ("low-x", "high-x")}
lines += [f"table (i) array side x motor side (n {n1}):", fmt(t1).to_string(),
          f"  diagonal low-x/right-body + high-x/left-body: {d1} ({d1 / n1:.3f}); other diagonal: {d2} ({d2 / n1:.3f})" if n1 else "  n 0",
          f"table (ii) array side x language (n {int(t2.values.sum())}):", fmt(t2).to_string(),
          f"  share with language loss: low-x {lang['low-x']:.3f}, high-x {lang['high-x']:.3f}",
          f"table (iii) array side x neglect (n {int(t3.values.sum())}):", fmt(t3).to_string(),
          f"  share with neglect: low-x {neg['low-x']:.3f}, high-x {neg['high-x']:.3f}"]
if n1 >= 100 and max(d1, d2) / n1 >= 0.8:
    low_is_left = d1 > d2                      # low-x goes with right-body weakness -> low-x is the left hemisphere
    lang_half = "low-x" if low_is_left else "high-x"; neg_half = "high-x" if low_is_left else "low-x"
    agree = lang[lang_half] > lang[neg_half] and neg[neg_half] > neg[lang_half]
    verdict = ("RESOLVED: low-x is the LEFT hemisphere (arrays follow the atlases' header; the maps' header is wrong)" if low_is_left
               else "RESOLVED: low-x is the RIGHT hemisphere (the maps' header is right; atlases read raw are mirrored)") if agree \
        else "UNRESOLVED: motor diagonal met but language/neglect do not agree"
else:
    verdict = "UNRESOLVED: fewer than 100 patients in table (i) or under 80 % on one diagonal"
lines.append("READING: " + verdict)
open(out + ".txt", "w").write("\n".join(lines) + "\n")
for nm, x in (("motor", t1), ("language", t2), ("neglect", t3)):
    fmt(x).to_csv(f"{out}_{nm}.csv")
print("\n".join(lines))
