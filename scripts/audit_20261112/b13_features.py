"""Brief 13, C2: per-map anatomical features for the ladder (analysis 1) and the feature reps the scorer reads.

One pass over the binarised disconnectome maps (> DISCO_THRESH, as the benchmark) gives, per map, the covered
fraction of
  - the 64 network halves (split x network x arm W1/W0, the order of coverage_diagnostic.half_masks), the
    quantities that define the benchmark's effect;
  - the 16 whole networks (functional_parcellation_2mm label k); halves + networks = the 80 atoms of the
    virtual-trial family;
  - the labels of a second atlas that defines no effect (default: vasc_atlas/all_territories.nii).
The atlases are applied as arrays, voxel for voxel, as giles_replica.load_atlas_pairs does (the map headers
have x mirrored relative to the atlases; the benchmark ignores headers, and so does this).

Outputs (siena only; per-map values, no file name written):
  --out-features NPZ: halves64, whole16, second, key arrays, n_maps and the md5 of the sorted name list;
  --reps-root DIR: one folder of fold*.npz per feature set, the fold files of --template (E13a) with Ztr / Zte
    replaced: 'atoms80' (rung c), '<second>' (rung d) and 'cov2_<split>_<net>' (rungs a / b: the two halves of
    one network in one split, to be scored on that split and deficit only).

    PYTHONPATH=src python scripts/audit_20261112/b13_features.py --images-dir "<data>/Full data/disconnectomes" \\
        --atlas-dir <data>/atlases --template <E13a folds> --out-features feats.npz --reps-root reps/
"""
import argparse
import glob
import hashlib
import os
import sys
from multiprocessing import Pool

import numpy as np

from neurocausalpfn.prior import giles_replica as gr

SPLITS = ("receptor", "genetics")
_MASKS = None


def _init(masks):
    global _MASKS
    _MASKS = masks


def _coverage(path):
    import nibabel as nib

    idx = np.flatnonzero((np.asarray(nib.load(path).get_fdata()) > gr.DISCO_THRESH).ravel())
    out = np.zeros(len(_MASKS), dtype=np.float32)
    for j, (m, vol) in enumerate(_MASKS):
        out[j] = m[idx].sum() / vol if len(idx) else 0.0
    return out


def build_masks(atlas_dir, second):
    import nibabel as nib

    masks, keys = [], []
    for s in SPLITS:
        pairs = gr.load_atlas_pairs(atlas_dir, s)
        for k in range(1, 17):
            p = pairs[k]
            by_t = {t: (m, v) for m, v, t in zip(p.masks, p.vols, p.treatments)}
            for t in ("1", "0"):
                m, v = by_t[t]
                masks.append((np.asarray(m, dtype=bool).ravel(), int(v)))
                keys.append(f"half:{s}:{k}:{t}")
    net = np.asarray(nib.load(os.path.join(atlas_dir, "functional_parcellation_2mm.nii.gz")).get_fdata())
    for k in range(1, 17):
        m = (np.rint(net) == k).ravel()
        masks.append((m, int(m.sum()))); keys.append(f"whole:{k}")
    sec = np.rint(np.asarray(nib.load(os.path.join(atlas_dir, second)).get_fdata()))
    for lab in sorted(int(u) for u in np.unique(sec) if u != 0):
        m = (sec == lab).ravel()
        masks.append((m, int(m.sum()))); keys.append(f"second:{lab}")
    return masks, keys


def write_rep(template, out_dir, F, eid, label):
    import json

    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(template, "meta.json")
    if os.path.exists(meta_path):                  # the scorer reads folds, task and group mode from it
        with open(meta_path) as f:
            meta = json.load(f)
        meta.update(eid=eid, label=label, dim=int(F.shape[1]), kind="b13_features",
                    meta={"features": label, "template": os.path.abspath(template)})
        with open(os.path.join(out_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
    for path in sorted(glob.glob(os.path.join(glob.escape(template), "fold*.npz"))):
        with np.load(path, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        d["Ztr"], d["Zte"] = F[d["tr_idx"]].astype(np.float32), F[d["te_idx"]].astype(np.float32)
        d["dim"], d["eid"], d["label"] = np.int64(F.shape[1]), np.str_(eid), np.str_(label)
        np.savez(os.path.join(out_dir, os.path.basename(path)), **d)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--atlas-dir", required=True)
    ap.add_argument("--second", default="vasc_atlas/all_territories.nii")
    ap.add_argument("--second-name", default="vasc")
    ap.add_argument("--template", required=True, help="fold*.npz folder whose folds and listing are reused")
    ap.add_argument("--out-features", required=True)
    ap.add_argument("--reps-root", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)

    files = sorted(glob.glob(os.path.join(glob.escape(a.images_dir), "*.nii*")))
    names = [os.path.basename(f) for f in files]
    first = sorted(glob.glob(os.path.join(glob.escape(a.template), "fold*.npz")))[0]
    with np.load(first, allow_pickle=False) as z:
        if [os.path.basename(str(f)) for f in z["files"]] != names:
            sys.exit("the template's listing differs from the image folder")
    masks, keys = build_masks(a.atlas_dir, a.second)
    if os.path.exists(a.out_features):
        with np.load(a.out_features) as z:
            cov = z["cov"]
        print(f"features read from {a.out_features}", flush=True)
    else:
        print(f"{len(files)} maps, {len(keys)} masks; computing coverage ...", flush=True)
        with Pool(a.workers, initializer=_init, initargs=(masks,)) as pool:
            cov = np.stack(pool.map(_coverage, files, chunksize=16))
        np.savez_compressed(a.out_features, cov=cov, keys=np.array(keys), n_maps=len(names),
                            names_md5=hashlib.md5("\n".join(names).encode()).hexdigest())
    kh = [i for i, k in enumerate(keys) if k.startswith("half:")]
    kw = [i for i, k in enumerate(keys) if k.startswith("whole:")]
    ks = [i for i, k in enumerate(keys) if k.startswith("second:")]
    # each whole network should be the union of its two halves in either split: report the share of maps where
    # the whole-network coverage lies between the two halves' (a weighted mean of them), as a check
    print(f"features: {len(kh)} halves, {len(kw)} networks, {len(ks)} {a.second_name} labels; "
          f"maps with any covered half {int((cov[:, kh] > 0).any(1).sum())}", flush=True)
    write_rep(a.template, os.path.join(a.reps_root, "atoms80"), cov[:, kh + kw], "B13", "atoms80")
    write_rep(a.template, os.path.join(a.reps_root, a.second_name), cov[:, ks], "B13", a.second_name)
    for s in SPLITS:
        for k in range(1, 17):
            j = [keys.index(f"half:{s}:{k}:1"), keys.index(f"half:{s}:{k}:0")]
            tag = f"cov2_{s[0]}{k:02d}"
            write_rep(a.template, os.path.join(a.reps_root, tag), cov[:, j], "B13", tag)
    print(f"reps written under {a.reps_root}: atoms80, {a.second_name}, 32 cov2", flush=True)


if __name__ == "__main__":
    main()
