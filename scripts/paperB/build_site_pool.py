#!/usr/bin/env python3
"""The prior's lesion pool from one site's rows of a per-fold encoder's
training latents (Paper B, 28 Dec 2026).

The Neuro-CausalPFN trains on a pool of lesions: their anatomy (overlaps with
the atlas networks, centroid, volume) decides which lesions a simulated trial
can affect, and their encoder latents are the covariates the network reads.
The final model's pool is the 1,207 King's College Hospital (KCH) maps of the
first cohort, encoded by E13a seed 0's fold-0 encoder (siena's
``pools/kch_e13a_s0/fold0.npz``, built by build_fold_pool_cache.py
--extra-only). Paper B retrains on Paper A's base encoder, whose per-fold
latents already hold every KCH map: the fold table gives KCH maps fold -1, so
they sit on the training side of every fold, and ``fold<k>.npz`` stores their
fold-k latents in ``Ztr``. This script takes those rows from one fold file
instead of encoding the maps again:

1. the site's rows: fold-table rows whose file name starts with --site-prefix
   (``sub-K`` for KCH), all required to have fold -1 and to be on the
   training side of the fold file;
2. their latents from ``Ztr`` (matched by file name through ``tr_idx``);
3. their anatomy, from an existing anatomy cache (--anatomy-cache) or computed
   from the maps with scripts/build_prior_cache.py (--images-dir, --atlas-dir;
   the threshold and atlas split must be the final pool's: 0.5, receptor);
4. the pool, written by build_fold_pool_cache.build_fold(extra_only=True): the
   same keys, shapes and scalars as the final model's pool.

--all-rows (30 Dec 2026) takes every image of the fold file instead of one
site: its training side (Ztr) and the images the fold holds out (Zte), all
encoded by the same fold-k encoder. For E13a's fold 0 that is all 6,574 maps
(KCH and UCLH); the row counts by site, by side and by fold-table fold are
printed. The held-out images must carry the fold file's own fold in the table.

    python scripts/paperB/build_site_pool.py \\
        --fold-file .../E13a/E13a/seed0/folds/fold0.npz \\
        --fold-table .../allsite/fold_table_allsite.csv \\
        --images-dir ".../allsite/Full data/disconnectomes" --atlas-dir .../atlases \\
        --out pools/kch_e13a_s0_full/fold0.npz [--reference siena_pool.npz] [--no-names]

Prints counts, md5 prefixes and summaries only: never a file name.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                       # scripts/
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "src"))

NAME_KEYS = ("files", "images_dir", "fold_file")                # dropped by --no-names
SCALARS = ("channel", "threshold", "modality")


def md5_prefix(path: str, n: int = 12) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:n]


def site_names(fold_table: str, prefix: str) -> List[str]:
    """Basenames of the fold table's rows of the site; every one must have fold -1."""
    import pandas as pd

    t = pd.read_csv(fold_table)
    for c in ("filename", "fold"):
        if c not in t.columns:
            sys.exit(f"the fold table has no column {c!r}")
    base = t["filename"].astype(str).map(os.path.basename)
    sel = t[base.str.startswith(prefix)]
    if sel.empty:
        sys.exit(f"no fold-table row starts with {prefix!r}")
    folds = sorted(set(int(f) for f in sel["fold"]))
    if folds != [-1]:
        sys.exit(f"the site's rows have folds {folds}; they must all be -1 (training side of every fold)")
    names = sorted(set(base[sel.index]))
    if len(names) != len(sel):
        sys.exit(f"{len(sel) - len(names)} duplicated file names among the site's rows")
    return names


def site_of(name: str, prefix: str) -> str:
    """Site label of a map from its file name: KCH (``prefix``, sub-K), the
    UCLH maps added on 7 Dec (sub-U), else the original UCLH maps."""
    return "KCH" if name.startswith(prefix) else ("UCLH (added, sub-U)" if name.startswith("sub-U") else "UCLH")


def all_names(fold_table: str, fold_file: str) -> Dict:
    """Every image of the fold file (``--all-rows``): its training side and the
    images it holds out. The fold table must list exactly the fold file's
    images, and the held-out ones must carry the fold file's own fold."""
    import pandas as pd

    t = pd.read_csv(fold_table)
    for c in ("filename", "fold"):
        if c not in t.columns:
            sys.exit(f"the fold table has no column {c!r}")
    base = t["filename"].astype(str).map(os.path.basename)
    if base.duplicated().any():
        sys.exit(f"{int(base.duplicated().sum())} duplicated file names in the fold table")
    fold_of = dict(zip(base, t["fold"].astype(int)))
    with np.load(fold_file, allow_pickle=False) as z:
        files = [os.path.basename(str(f)) for f in z["files"]]
        te = [files[i] for i in np.asarray(z["te_idx"])]
        k = int(z["fold"]) if "fold" in z.files else None
    if set(files) != set(fold_of):
        sys.exit(f"the fold table lists {len(fold_of)} images and the fold file {len(files)}; they must be the same images")
    bad = sorted({fold_of[n] for n in te} - {k})
    if bad:
        sys.exit(f"the fold file holds out images of fold(s) {bad}, not only its own fold {k}")
    return {"names": sorted(files), "held_out": set(te), "fold_of": fold_of, "fold": k}


def site_latents(fold_file: str, names: List[str], held_out_ok: bool = False) -> Dict:
    """Z [n, d] of the given rows in the order of ``names`` and the fold file's
    metadata (no file names). Rows come from Ztr (training side); with
    ``held_out_ok`` also from Zte (the images the fold holds out), which the
    same fold encoder encoded."""
    with np.load(fold_file, allow_pickle=False) as z:
        files = [os.path.basename(str(f)) for f in z["files"]]
        tr_idx, te_idx = np.asarray(z["tr_idx"]), np.asarray(z["te_idx"])
        Ztr = np.asarray(z["Ztr"], dtype=np.float32)
        Zte = np.asarray(z["Zte"], dtype=np.float32)
        meta = {k: z[k].item() for k in z.files if z[k].ndim == 0}
    if len(tr_idx) != len(Ztr) or len(te_idx) != len(Zte):
        sys.exit(f"{len(tr_idx)}/{len(te_idx)} training/held-out indices but {len(Ztr)}/{len(Zte)} latent rows")
    pos = {files[i]: Ztr[r] for r, i in enumerate(tr_idx)}
    if held_out_ok:
        pos.update({files[i]: Zte[r] for r, i in enumerate(te_idx)})
    missing = [n for n in names if n not in pos]
    if missing:
        where = "in this fold file" if held_out_ok else "on the training side of this fold"
        sys.exit(f"{len(missing)} of {len(names)} images are not {where}")
    Z = np.stack([pos[n] for n in names]).astype(np.float32)
    if not np.isfinite(Z).all():
        sys.exit("non-finite latents among the selected rows")
    return {"Z": Z, "meta": meta, "n_files": len(files), "n_train": len(tr_idx), "n_held_out": len(te_idx)}


def write_latents(path: str, Z: np.ndarray, names: List[str], meta: Dict, fold_file: str) -> None:
    """The npz build_prior_cache.py and build_fold_pool_cache.py read as latents."""
    channel = str(meta.get("channel", meta.get("task", "")) or "")
    np.savez_compressed(path, Z=Z, files=np.asarray(names),
                        representation=np.array(channel), images_channel=np.array(channel),
                        eid=np.array(str(meta.get("eid", ""))), seed=np.array(int(meta.get("seed", -1))),
                        fold=np.array(int(meta.get("fold", -1))), source_fold_file=np.array(os.path.abspath(fold_file)))


def build_anatomy(images_dir: str, atlas_dir: str, names: List[str], latents: str, out: str,
                  threshold: float, modality: str, work: str) -> None:
    """scripts/build_prior_cache.py on a folder of links to the site's maps."""
    import build_prior_cache

    links = os.path.join(work, "maps")
    os.makedirs(links, exist_ok=True)
    src = os.path.abspath(os.path.expanduser(images_dir))
    missing = [n for n in names if not os.path.exists(os.path.join(src, n))]
    if missing:
        sys.exit(f"{len(missing)} of {len(names)} site maps are not in the images folder")
    for n in names:
        dst = os.path.join(links, n)
        if not os.path.lexists(dst):
            os.symlink(os.path.join(src, n), dst)
    build_prior_cache.main(["--images-dir", links, "--atlas-dir", atlas_dir, "--threshold", str(threshold),
                            "--modality", modality, "--latents", latents, "--out", out])


def compare_reference(pool: Dict, ref_path: str) -> List[str]:
    """Differences in keys, trailing shapes, dtypes and scalars against a pool
    of the same format (the final model's); the rows themselves differ."""
    with np.load(ref_path, allow_pickle=True) as r:
        ref = {k: r[k] for k in r.files}
    skip = set(NAME_KEYS) | {"n_main", "n_extra", "fold", "site_prefix", "n_site_rows", "source"}
    bad = []
    for k in sorted((set(pool) | set(ref)) - skip):
        if k not in pool or k not in ref:
            bad.append(f"{k}: only in {'the reference' if k in ref else 'the new pool'}")
            continue
        a, b = np.asarray(pool[k]), np.asarray(ref[k])
        if a.ndim != b.ndim or a.shape[1:] != b.shape[1:] or a.dtype.kind != b.dtype.kind:
            bad.append(f"{k}: {a.dtype}{a.shape} against {b.dtype}{b.shape}")
        elif k in SCALARS + ("networks",) and not np.array_equal(a, b):
            bad.append(f"{k}: {a.tolist()} against {b.tolist()}")
    return bad


def summary(pool: Dict) -> Dict:
    from neurocausalpfn.prior.channel import format_summary, summarize_overlaps

    ov, vol, Z = np.asarray(pool["overlaps"]), np.asarray(pool["volumes"], float), np.asarray(pool["Z"])
    return {"rows": int(len(Z)), "latent_dims": int(Z.shape[1]), "finite": bool(np.isfinite(Z).all()),
            "volume_voxels_median": float(np.median(vol)), "volume_voxels_q10_q90": [float(np.quantile(vol, 0.1)),
                                                                                       float(np.quantile(vol, 0.9))],
            "any_network_hit_share": float((ov > 0.05).any(axis=(1, 2)).mean()),
            "overlaps": format_summary(summarize_overlaps(ov))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold-file", required=True, help="fold<k>.npz of the per-fold encoder (Ztr, tr_idx, files)")
    ap.add_argument("--fold-table", required=True, help="filename,group,rank,fold CSV the folds were made with")
    ap.add_argument("--site-prefix", default="sub-K", help="file-name prefix of the site's maps (KCH: sub-K)")
    ap.add_argument("--all-rows", action="store_true",
                    help="every image of the fold file (training side and held-out images), not one site")
    ap.add_argument("--anatomy-cache", default=None, help="existing anatomy cache holding every site map")
    ap.add_argument("--images-dir", default=None, help="folder of the maps (with --atlas-dir, instead of --anatomy-cache)")
    ap.add_argument("--atlas-dir", default=None)
    ap.add_argument("--threshold", type=float, default=0.5, help="binarisation of the maps (the final pool's: 0.5)")
    ap.add_argument("--modality", default="receptor", choices=["receptor", "genetics"])
    ap.add_argument("--limit", type=int, default=0, help="first N site rows only (a quick check, not a pool to train)")
    ap.add_argument("--work-dir", default=None, help="where the latents npz and the links go (default: next to --out)")
    ap.add_argument("--reference", default=None, help="a pool of the same format to compare keys and scalars with")
    ap.add_argument("--no-names", action="store_true", help="leave the file names and folders out of the pool")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not a.anatomy_cache and not (a.images_dir and a.atlas_dir):
        ap.error("give --anatomy-cache, or --images-dir and --atlas-dir")

    from build_fold_pool_cache import build_fold

    rows_by = {}
    if a.all_rows:
        info = all_names(a.fold_table, a.fold_file)
        names = info["names"]
    else:
        names = site_names(a.fold_table, a.site_prefix)
    n_site = len(names)
    if a.limit:
        names = names[: a.limit]
    lat = site_latents(a.fold_file, names, held_out_ok=a.all_rows)
    meta = lat["meta"]
    print(f"fold file: {meta.get('eid', '?')} seed {meta.get('seed', '?')} fold {meta.get('fold', '?')}, "
          f"md5 {md5_prefix(a.fold_file)}, {lat['n_files']} images, {lat['n_train']} on the training side, "
          f"{lat['n_held_out']} held out")
    if a.all_rows:
        from collections import Counter

        side = lambda n: f"held out (fold {info['fold']})" if n in info["held_out"] else "training side"
        rows_by = {"site": dict(sorted(Counter(site_of(n, a.site_prefix) for n in names).items())),
                   "side": dict(sorted(Counter(side(n) for n in names).items())),
                   "fold_table_fold": {str(k): v for k, v in sorted(Counter(info["fold_of"][n] for n in names).items())}}
        print(f"all rows: {len(names)} of {n_site} images of the fold file; latents {lat['Z'].shape}")
        for what, c in rows_by.items():
            print(f"  by {what.replace('_', ' ')}: " + ", ".join(f"{k} {v}" for k, v in c.items())
                  + f" (total {sum(c.values())})")
    else:
        print(f"site rows ({a.site_prefix}*): {n_site} in the fold table, all fold -1, all on the training side; "
              f"using {len(names)}; latents {lat['Z'].shape}")
    out = os.path.abspath(a.out)
    work = a.work_dir or os.path.join(os.path.dirname(out), "work_" + os.path.splitext(os.path.basename(out))[0])
    os.makedirs(work, exist_ok=True)
    lat_path = os.path.join(work, "site_latents.npz")
    write_latents(lat_path, lat["Z"], names, meta, a.fold_file)
    anat = a.anatomy_cache
    if not anat:
        anat = os.path.join(work, "site_anatomy.npz")
        if not os.path.exists(anat):
            build_anatomy(a.images_dir, a.atlas_dir, names, lat_path, anat, a.threshold, a.modality, work)
    with np.load(anat, allow_pickle=True) as z:
        cache = {k: z[k] for k in z.files}
    for k, want in (("threshold", a.threshold), ("modality", a.modality)):
        if k in cache and str(np.asarray(cache[k]).item()) != str(want):
            sys.exit(f"the anatomy cache has {k} {np.asarray(cache[k]).item()}, expected {want}")
    counts = build_fold(cache, a.fold_file, out, extra=cache, extra_latents=lat_path, extra_only=True)
    with np.load(out, allow_pickle=True) as z:
        pool = {k: z[k] for k in z.files}
    if counts["n_extra"] != len(names) or len(pool["Z"]) != len(names):
        sys.exit(f"the pool has {len(pool['Z'])} rows, expected {len(names)}")
    # the pool's rows must carry the fold file's latents, row for row
    order = {n: i for i, n in enumerate(names)}
    idx = [order[os.path.basename(str(f))] for f in pool["files"]]
    if not np.array_equal(pool["Z"], lat["Z"][idx]):
        sys.exit("the pool's latents differ from the fold file's latent rows")
    pool["site_prefix"] = np.array("all" if a.all_rows else a.site_prefix)
    pool["n_site_rows"] = np.array(n_site)
    pool["source"] = np.array(json.dumps({"eid": str(meta.get("eid", "")), "seed": int(meta.get("seed", -1)),
                                          "fold": int(meta.get("fold", -1)), "fold_file_md5": md5_prefix(a.fold_file),
                                          "limit": int(a.limit), "all_rows": bool(a.all_rows), "rows_by": rows_by}))
    if a.no_names:
        for k in NAME_KEYS:
            pool.pop(k, None)
    np.savez_compressed(out, **pool)
    print("pool:", json.dumps(summary(pool)))
    if a.reference:
        bad = compare_reference(pool, a.reference)
        print(f"against the reference pool (md5 {md5_prefix(a.reference)}): "
              + ("same keys, trailing shapes, dtypes and scalars" if not bad else "; ".join(bad)))
        if bad:
            return 1
    print(f"wrote {out}: {len(pool['Z'])} rows, md5 {md5_prefix(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
