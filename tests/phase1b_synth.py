"""Tiny synthetic cohort for the Phase 1b CPU tests: NIfTI files on disk and
a label CSV, so the trainers run through their real-file paths."""
import csv
import os

import numpy as np

SHAPE = (24, 28, 24)
CHANNELS = [8, 8, 8, 8, 8]


def _field(rng, shape):
    zz, yy, xx = np.indices(shape)
    c = [rng.integers(int(0.3 * s), int(0.7 * s)) for s in shape]
    r = [rng.integers(3, max(4, int(0.25 * s))) for s in shape]
    e = ((zz - c[0]) / r[0]) ** 2 + ((yy - c[1]) / r[1]) ** 2 + ((xx - c[2]) / r[2]) ** 2
    return np.clip(1.5 - e, 0.0, 1.0).astype(np.float32)


def write_cohort(root, n=14, missing_nihss=(1, 5), missing_age=(5,), seed=0):
    """``root/lesions`` and ``root/disconnectomes`` with ``n`` paired maps and
    ``root/labels.csv`` (id, nihss, age). NIHSS grows with the map's volume,
    so the predictor has something to learn. Returns (root, ids)."""
    import nibabel as nib

    rng = np.random.default_rng(seed)
    les, dis = os.path.join(root, "lesions"), os.path.join(root, "disconnectomes")
    os.makedirs(les, exist_ok=True)
    os.makedirs(dis, exist_ok=True)
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    rows, ids = [], []
    for i in range(n):
        soft = _field(rng, SHAPE)
        name = f"lesion{i:04d}_{50 + i}_{'M' if i % 2 else 'F'}.nii.gz"
        nib.save(nib.Nifti1Image((soft > 0.5).astype(np.float32), aff), os.path.join(les, name))
        nib.save(nib.Nifti1Image(soft, aff), os.path.join(dis, name))
        key = f"{i:04d}"
        ids.append(key)
        nihss = "" if i in missing_nihss else f"{2 + 40 * soft.mean() + rng.normal(0, 0.5):.2f}"
        age = "NA" if i in missing_age else str(40 + 3 * i)
        rows.append((key, nihss, age))
    with open(os.path.join(root, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "nihss", "age"])
        w.writerows(rows)
    return root, ids
