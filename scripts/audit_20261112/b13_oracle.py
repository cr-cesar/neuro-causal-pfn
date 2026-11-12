"""Brief 13, C2: learners fitted to the TRUE effect (oracle rungs of analysis 1; reused by analysis 2), on the
validation pseudo-folds with clean context. Generalises audit_20261107/learning_curve_oracle.py (Brief 9 task 4)
to any feature set and to three learners.

Trials, folds and effect as the scorer: pseudo-fold k tests the never-tested images whose patient hashes to k;
its training side is stored fold k's training side without every image of the queried patients (extras_folds,
context clean). A trial is (split, network); its patients are those enrolled (either half covered above its
threshold, as label_images); tau = hit(W1) - hit(W0) in {-1, 0, +1}. PEHE per (trial, pseudo-fold) over the
enrolled test patients, as pehe_paper.

Features (--features): 'latents' (the --rep folds, rows of stored fold k's Ztr, as the Brief 9 script), or a
feature set of b13_features.py: 'cov2' (the two halves of the trial's own network and split), 'atoms80',
'second' (the second atlas). Standardised on each training side.
Learners (--learner): tabpfn_reg (TabPFNRegressor, the dissertation's latent reference), tabpfn_clf
(TabPFNClassifier on the three classes, tau_hat = P(+1) - P(-1)), gbm (HistGradientBoostingRegressor).
--sizes: subsample the enrolled training side to n (repeats per size) for the label-size curve; 'all' always.
Aggregates only: per (trial, pseudo-fold, n, repeat) PEHE and counts.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rep", required=True, help="E13a fold*.npz folder (folds, listing, latents)")
    ap.add_argument("--features", default="latents", choices=("latents", "cov2", "atoms80", "second"))
    ap.add_argument("--features-npz", help="b13_features.py output, for every --features but latents")
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--atlas-dir", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--learner", choices=("tabpfn_reg", "tabpfn_clf", "gbm"), default="tabpfn_reg")
    ap.add_argument("--sizes", type=int, nargs="*", default=[])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--n-estimators", default="auto", help="TabPFN ensemble size ('auto' as the panel)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--min-enrolled", type=int, default=15)
    a = ap.parse_args(argv)

    import pandas as pd
    from sklearn.preprocessing import StandardScaler

    from ncpfold.folds import load_groups
    from ncpfold.score import extras_folds, extras_mask

    files = sorted(glob.glob(os.path.join(glob.escape(a.images_dir), "*.nii*")))
    names = [os.path.basename(f) for f in files]
    groups = load_groups(a.groups)
    with np.load(a.features_npz) as z:
        cov, keys = z["cov"], [str(k) for k in z["keys"]]
    if cov.shape[0] != len(names):
        sys.exit("the features do not match the image folder")
    col = {k: i for i, k in enumerate(keys)}
    thr = {}
    from neurocausalpfn.prior import giles_replica as gr
    for s in ("receptor", "genetics"):
        pairs = gr.load_atlas_pairs(a.atlas_dir, s)
        for k in range(1, 17):
            p = pairs[k]
            for v, t in zip(p.vols, p.treatments):
                thr[(s, k, t)] = int(np.round(v * gr.ROI_THRESH)) / v
    hit = {key: cov[:, col[f"half:{key[0]}:{key[1]}:{key[2]}"]] > t for key, t in thr.items()}

    stored = []
    for path in sorted(glob.glob(os.path.join(glob.escape(a.rep), "fold*.npz"))):
        with np.load(path, allow_pickle=False) as z:
            if [os.path.basename(str(f)) for f in z["files"]] != names:
                sys.exit(f"{os.path.basename(path)}: listing differs from the image folder")
            stored.append((int(z["fold"]), z["tr_idx"].copy(), z["te_idx"].copy(), z["Ztr"].copy()))
    stored.sort(key=lambda f: f[0])
    if len(stored) != 10:
        sys.exit(f"{len(stored)} stored folds, expected 10")
    val = extras_folds([(tr, te) for _, tr, te, _ in stored], extras_mask(names, groups), names, groups,
                       context="clean")

    def feats(k, idx, s, net):
        if a.features == "latents":
            _, tr_k, _, Ztr_k = stored[k]
            pos = {int(i): p for p, i in enumerate(tr_k)}
            return Ztr_k[[pos[int(i)] for i in idx]]
        if a.features == "cov2":
            return cov[np.ix_(idx, [col[f"half:{s}:{net}:1"], col[f"half:{s}:{net}:0"]])]
        pre = "half:" if a.features == "atoms80" else "second:"
        cols = [i for kk, i in col.items() if kk.startswith(pre)] + \
            ([i for kk, i in col.items() if kk.startswith("whole:")] if a.features == "atoms80" else [])
        return cov[np.ix_(idx, sorted(cols))]

    ne = a.n_estimators if a.n_estimators == "auto" else int(a.n_estimators)
    if a.learner.startswith("tabpfn"):
        from importlib.metadata import version
        from tabpfn import TabPFNClassifier, TabPFNRegressor

        ver = f"tabpfn {version('tabpfn')}"
        kw = dict(device=a.device, n_estimators=ne, ignore_pretraining_limits=True)
        make = (lambda r: TabPFNRegressor(random_state=r, **kw)) if a.learner == "tabpfn_reg" else \
            (lambda r: TabPFNClassifier(random_state=r, **kw))
    else:
        from sklearn.ensemble import HistGradientBoostingRegressor

        ver = "sklearn HGB"
        make = lambda r: HistGradientBoostingRegressor(max_iter=200, random_state=r)
    print(f"oracle {a.tag}: features {a.features}; learner {a.learner} ({ver}, n_estimators {a.n_estimators}); "
          f"sizes {a.sizes} + all; repeats {a.repeats}", flush=True)

    def fit_predict(r, X, y, Xq):
        if np.all(y == y[0]):
            return np.full(len(Xq), float(y[0])), None
        m = make(r).fit(X, y)
        if a.learner == "tabpfn_clf":
            p = m.predict_proba(Xq); cls = list(m.classes_)
            t = sum(p[:, cls.index(c)] * c for c in cls)
        else:
            t = m.predict(Xq)
        return np.asarray(t, float), getattr(m, "n_estimators_", None)

    rows, used, t0 = [], set(), time.time()
    for k, (rest, te_k) in enumerate(val):
        for s in ("receptor", "genetics"):
            for net in range(1, 17):
                h1, h0 = hit[(s, net, "1")], hit[(s, net, "0")]
                en_tr = h1[rest] | h0[rest]; en_te = h1[te_k] | h0[te_k]
                N = int(en_tr.sum())
                if N < a.min_enrolled or not en_te.any():
                    continue
                itr, ite = rest[en_tr], te_k[en_te]
                Xtr, Xte = feats(k, itr, s, net), feats(k, ite, s, net)
                sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
                t_tr = h1[itr].astype(float) - h0[itr].astype(float)
                t_te = h1[ite].astype(float) - h0[ite].astype(float)
                plan = [(n, r) for n in a.sizes if n < N for r in range(a.repeats)] + [("all", 0)]
                for n, r in plan:
                    rng = np.random.default_rng(1000 * k + 37 * net + r)
                    sub = np.arange(N) if n == "all" else np.sort(rng.choice(N, size=n, replace=False))
                    pred, ens = fit_predict(r, Xtr[sub], t_tr[sub], Xte)
                    used.add(ens)
                    rows.append({"tag": a.tag, "features": a.features, "learner": a.learner, "split": s,
                                 "network": net, "pseudo_fold": k, "n_train_enrolled": N,
                                 "n_test_enrolled": int(en_te.sum()), "n": str(n), "repeat": r,
                                 "pehe": float(np.sqrt(((pred - t_te) ** 2).mean()))})
        print(f"  pseudo-fold {k + 1}/10 done ({time.time() - t0:.0f}s)", flush=True)
    print(f"oracle {a.tag}: ensemble sizes used {sorted(x for x in used if x is not None) or 'n/a'}", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, f"oracle_cells_{a.tag}.csv"), index=False)
    allr = df[df.n == "all"].groupby(["split", "network"]).pehe.mean().groupby("split").mean()
    print(f"oracle {a.tag}: PEHE (all) receptor {allr.get('receptor', np.nan):.4f} genetics "
          f"{allr.get('genetics', np.nan):.4f} mean {allr.mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
