"""Folds read from the fold table (filename, group, rank, fold), on synthetic names.

The table's logic: fold K tests exactly the images whose ``fold`` is K; every
other image trains (``fold == -1`` included) unless its group is tested in K.
The partition must not depend on how the files are named or sorted."""
import csv
import random

import numpy as np
import pytest

from neurocausalpfn.prior.giles_replica import load_fold_table, table_folds


def _synthetic_table(n_single=40, n_multi=8, n_folds=4, seed=0):
    """Single-acquisition patients spread over folds 0..n_folds-1 (rank 0);
    multi-acquisition patients never tested (fold -1, ranks 0..2). Names are
    random hex strings, as on a machine that holds hashed names."""
    rng = random.Random(seed)
    rows = []
    for p in range(n_single):
        rows.append((f"{rng.getrandbits(64):016x}.nii.gz", f"S{p}", 0, p % n_folds))
    for p in range(n_multi):
        for r in range(3):
            rows.append((f"{rng.getrandbits(64):016x}.nii.gz", f"M{p}", r, -1))
    rng.shuffle(rows)
    return rows


def _write(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "group", "rank", "fold"])
        w.writerows(rows)
    return str(path)


def _check_against_table(files, rows, folds, n_folds):
    by_name = {r[0]: r for r in rows}
    assert len(folds) == n_folds
    for k, (tr, te) in enumerate(folds):
        want_te = sorted(i for i, f in enumerate(files) if by_name[f][3] == k)
        te_groups = {by_name[files[i]][1] for i in want_te}
        want_tr = sorted(i for i, f in enumerate(files)
                         if by_name[f][3] != k and by_name[f][1] not in te_groups)
        assert te.tolist() == want_te
        assert tr.tolist() == want_tr
        assert not set(tr) & set(te)


def test_folds_equal_the_table(tmp_path):
    rows = _synthetic_table()
    table = load_fold_table(_write(rows, tmp_path / "t.csv"))
    files = sorted(r[0] for r in rows)
    folds = table_folds(files, table, n_folds=4)
    _check_against_table(files, rows, folds, 4)
    # every single-acquisition image is tested exactly once; fold -1 never
    tested = np.concatenate([te for _, te in folds])
    assert len(tested) == len(set(tested.tolist())) == 40
    never = {i for i, f in enumerate(files) if table[f][2] == -1}
    assert never.isdisjoint(tested.tolist())
    for tr, _ in folds:
        assert never <= set(tr.tolist())          # never-tested images train in every fold


def test_partition_does_not_depend_on_names_or_order(tmp_path):
    rows = _synthetic_table()
    table = load_fold_table(_write(rows, tmp_path / "t.csv"))
    a = sorted(r[0] for r in rows)
    b = list(reversed(a))
    fa, fb = table_folds(a, table, 4), table_folds(b, table, 4)
    for (tra, tea), (trb, teb) in zip(fa, fb):
        assert {a[i] for i in tea} == {b[i] for i in teb}
        assert {a[i] for i in tra} == {b[i] for i in trb}
    # renaming every file (same rows, new names) keeps each patient's fold
    rename = {r[0]: f"x{j:04d}.nii.gz" for j, r in enumerate(rows)}
    rows2 = [(rename[r[0]],) + tuple(r[1:]) for r in rows]
    t2 = load_fold_table(_write(rows2, tmp_path / "t2.csv"))
    f2 = sorted(rename.values())
    for (tr, te), (tr2, te2) in zip(fa, table_folds(f2, t2, 4)):
        assert {rename[a[i]] for i in te} == {f2[i] for i in te2}


def test_group_tested_in_k_does_not_train_in_k(tmp_path):
    rows = [("a.nii.gz", "G", 0, 0), ("b.nii.gz", "G", 1, -1),
            ("c.nii.gz", "H", 0, 1), ("d.nii.gz", "I", 0, -1)]
    table = load_fold_table(_write(rows, tmp_path / "t.csv"))
    files = [r[0] for r in rows]
    folds = table_folds(files, table, n_folds=2)
    assert folds[0][1].tolist() == [0] and folds[0][0].tolist() == [2, 3]   # b held out with a
    assert folds[1][1].tolist() == [2] and folds[1][0].tolist() == [0, 1, 3]


def test_errors(tmp_path):
    rows = _synthetic_table()
    table = load_fold_table(_write(rows, tmp_path / "t.csv"))
    files = sorted(r[0] for r in rows)
    with pytest.raises(KeyError):
        table_folds(files + ["not_in_table.nii.gz"], table, 4)
    with pytest.raises(ValueError):
        table_folds(files, table, 3)                       # fold 3 outside -1..2
    with pytest.raises(ValueError):
        table_folds(files, table, 5)                       # fold 4 tests nothing
    dup = _write(rows + [rows[0]], tmp_path / "dup.csv")
    with pytest.raises(ValueError):
        load_fold_table(dup)
    nofold = tmp_path / "nofold.csv"
    nofold.write_text("filename,group,rank\na.nii.gz,G,0\n")
    with pytest.raises(ValueError):
        load_fold_table(str(nofold))
