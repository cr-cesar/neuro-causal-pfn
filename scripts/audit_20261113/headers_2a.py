"""Item 2a of the request of 13 Nov (Cesar's decisions): headers of every image set, one row per set.

For each set: number of files, axis codes (nib.aff2axcodes), x row of the affine, shape, sform and qform codes
(majority values), and how many files deviate from the set's majority on any of them. Headers only, no voxel data.
Aggregates only: no file names are printed or written.
    python headers_2a.py OUT.csv NAME=GLOB [NAME=GLOB ...]
"""
import collections, glob, sys
import nibabel as nib, numpy as np, pandas as pd


def sig(f):
    im = nib.load(f); h = im.header; A = im.affine
    return (''.join(nib.aff2axcodes(A)), str([round(float(v), 3) for v in A[0]]), str(tuple(int(s) for s in im.shape)),
            int(h["sform_code"]), int(h["qform_code"]))


rows = []
for arg in sys.argv[2:]:
    name, pat = arg.split("=", 1)
    files = sorted(f for f in glob.glob(pat) if f.endswith((".nii", ".nii.gz")))
    s = [sig(f) for f in files]
    maj = collections.Counter(s).most_common(1)[0][0] if s else (None,) * 5
    dev = sum(x != maj for x in s)
    devs = collections.Counter(x for x in s if x != maj)
    rows.append(dict(set=name, files=len(files), axcodes=maj[0], affine_x_row=maj[1], shape=maj[2], sform=maj[3],
                     qform=maj[4], files_deviating=dev,
                     deviations="; ".join(f"{n}x {k}" for k, n in devs.most_common(5))))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
