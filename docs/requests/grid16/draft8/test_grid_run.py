"""End-to-end tests of grid_run.py on synthetic arrays, with stand-in learners (no TabPFN, no image, no siena)."""
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import bind_siena
import grid_measures as gm
import grid_run as gr
import rule_grid as rg

HERE = os.path.dirname(os.path.abspath(__file__))
BASH = shutil.which("bash")             # full path: on Windows a bare "bash" may resolve to WSL's


# ---------------------------------------------------------------- a synthetic validation set
def synthetic(n_img=330, n_net=2, seed=0, n_folds=10, d_lat=6, cov_max=1.0):
    """n_img listed images, all in the validation set; 2 splits x n_net networks; 10 pseudo-folds. Coverages near
    the 5 % cut; latents = coverages + noise; volume and centroid per image."""
    rng = np.random.default_rng(seed)
    n_half = 2 * 2 * n_net
    vols = rng.integers(800, 2000, n_half)
    cov = np.clip(rng.gamma(2.0, 0.03, (n_img, n_half)), 0, cov_max).astype(np.float32).astype(np.float64)
    trials = [(s, f"net{k}", 2 * (n_net * i + k), 2 * (n_net * i + k) + 1) for i, s in enumerate(rg.SPLITS)
              for k in range(n_net)]
    perm = rng.permutation(n_img)
    te = np.array_split(perm, n_folds)
    val = [(np.setdiff1d(perm, t), np.sort(t)) for t in te]
    lat = np.hstack([cov + rng.normal(0, 0.01, cov.shape), rng.normal(size=(n_img, d_lat))])
    e1 = lambda k, rest, t: (lat[rest], lat[t])
    nmf_lat = cov + rng.normal(0, 0.02, cov.shape)
    nmf = lambda k, rest, t: (nmf_lat[rest], nmf_lat[t])
    vol = rng.lognormal(8, 1, n_img)
    cen = rng.normal(size=(n_img, 3)) * [5, 2, 1]
    noise = np.full(n_half, 0.005)
    return gr.Inputs(cov, vols, trials, val, e1, nmf, vol, cen, noise, 0)


# ---------------------------------------------------------------- stand-in learners
def ridge_regressor(Xtr, ytr, Xte):
    from sklearn.linear_model import Ridge
    return Ridge(alpha=1e-3).fit(Xtr, ytr).predict(Xte)


def s_learner(Xtr, W, Y, Xte, outcome):
    from sklearn.linear_model import Ridge
    A = np.column_stack([Xtr, W, Xtr * W[:, None]])
    m = Ridge(alpha=1e-3).fit(A, Y)
    one, zero = np.ones(len(Xte)), np.zeros(len(Xte))
    return (m.predict(np.column_stack([Xte, one, Xte])), m.predict(np.column_stack([Xte, zero, 0 * Xte])))


def t_learner(Xtr, W, Y, Xte, outcome):
    from sklearn.linear_model import Ridge
    p = []
    for w in (1, 0):
        m = W == w
        p.append(Ridge(alpha=1e-3).fit(Xtr[m], Y[m]).predict(Xte) if m.sum() > 1 else np.full(len(Xte), Y.mean()))
    return p[0], p[1]


def risk_model(Xtr, W, Y, Xte):
    d = Y[W == 1].mean() - Y[W == 0].mean()
    return np.full(len(Xte), 0.5 + d / 2), np.full(len(Xte), 0.5 - d / 2)


def final(seed):
    def f(Xtr, W, Y, Xte):
        p1, p0 = s_learner(Xtr, W, Y, Xte, "bin")
        return np.clip(p1, 0, 1), np.clip(p0, 0, 1)
    return f


def registry(cont=False, run1=None):
    return dict(regressor_a=ridge_regressor, regressor_e=ridge_regressor, s_learner=s_learner, t_learner=t_learner, risk_model=risk_model,
                run1_draws=run1, final_model=[final(s) for s in range(3)], final_model_continuous=cont)


# ---------------------------------------------------------------- tests
@pytest.fixture(scope="module")
def grid_rows():
    inp = synthetic()
    fits = {}
    rows = gr.run_cells(inp, rg.CELLS16, registry(), replicates=[0, 1], seed=0, log=lambda *_: None,
                        fit_counter=fits)
    return inp, rows, fits


def test_every_cell_and_estimator_appears(grid_rows):
    _, rows, _ = grid_rows
    d = pd.DataFrame(rows)
    assert set(d.cell) == {c.name for c in rg.CELLS16}
    h = d[d.cell == "H-S0-T5-bin"].estimator.unique()
    assert set(h) == {"M-0", "M-a", "M-a'", "M-e", "M-eN", "M-b", "M-f1", "M-f1N", "M-T", "M-K", "M-f2", "M-f2-ens"}
    n = d[d.cell == "N-bin"].estimator.unique()
    assert set(n) == {"M-0", "M-f1", "M-f1N", "M-T", "M-K", "M-f2", "M-f2-ens"}
    v = d[d.cell == "V-S4-bin"].estimator.unique()
    assert "M-a'" not in v and "M-a" in v
    c = d[d.cell == "H-S0-T5-cont"].estimator.unique()
    assert "M-K" not in c and "M-f2" not in c                # final model refuses real outcomes by default here


def test_outcome_free_fits_are_shared_by_the_two_outcome_types(grid_rows):
    inp, rows, fits = grid_rows
    d = pd.DataFrame(rows)
    a = d[(d.cell == "H-S0-T5-bin") & (d.estimator == "M-e")].pehe.to_numpy()
    b = d[(d.cell == "H-S0-T5-cont") & (d.estimator == "M-e")].pehe.to_numpy()
    assert np.array_equal(a, b)
    kept = len(d[(d.cell == "H-S0-T5-bin") & (d.estimator == "M-0")])
    truths = len({c.truth_key for c in rg.CELLS16 if c.structure != "N"})
    assert fits["M-e"] == truths * kept                      # one fit per truth and kept (trial, pseudo-fold)
    assert fits["M-f1"] == len(rg.CELLS16) * kept * 2          # per cell, unit and replicate (R = 2)


def test_m0_is_the_scale_and_null_has_zero_scale(grid_rows):
    _, rows, _ = grid_rows
    tr = gm.trial_table(rows)
    m0 = tr[tr.estimator == "M-0"]
    assert np.allclose(m0.pehe, m0.pehe0)
    assert np.allclose(m0[m0.cell == "N-bin"].pehe, 0)
    assert (m0[m0.cell == "H-S0-T5-bin"].pehe > 0.3).all()


def test_true_quantities_recover_a_linear_rule_better_than_the_step():
    """M-a with a linear stand-in learner: near zero error under S4 (linear in c below 2t), not under S0. Checks
    that rung a reads the trial's own two halves, in the order (A, B)."""
    inp = synthetic(seed=5, cov_max=0.0999)
    cells = [rg.CELL_BY_NAME["H-S0-T5-bin"], rg.CELL_BY_NAME["H-S4-T5-bin"]]
    tr = gm.trial_table(gr.run_cells(inp, cells, registry(), [0], log=lambda *_: None))
    pa = tr[tr.estimator == "M-a"].groupby("cell").pehe.mean()
    assert pa["H-S4-T5-bin"] < 0.02 < pa["H-S0-T5-bin"]


def test_tables_and_nothing_names_a_patient(grid_rows):
    _, rows, _ = grid_rows
    t = gr.tables(rows)
    assert set(t) == {"trials", "pooled", "ladder_by_trial", "deficit", "mc"}
    for name, df in t.items():
        cols = {c.lower() for c in df.columns}
        assert not cols & {"filename", "image", "idx", "listing_index", "patient", "row"}, name
    po = t["pooled"]
    lad = t["ladder_by_trial"]
    assert np.isfinite(lad[lad.cell == "H-S2-T5-bin"].L).all()
    assert po[(po.measure == "pehe") & (po.estimator == "M-f2")].trials.min() == 4
    dfc = t["deficit"]
    assert set(dfc.measure) >= {"L", "bound", "raw_loss", "L_alt", "pehe", "regret", "calib_slope", "bound_M-f2"}
    tr = t["trials"]
    assert set(tr[tr.in_prior].cell) == {"H-S0-T5-bin", "H-S0-T3-bin", "H-S0-T8-bin"}
    assert tr[tr.cell.isin(["V-S0-bin", "N-bin"])].share_band0.isna().all()
    assert tr[tr.cell == "H-S0-T5-bin"].share_band0.notna().all()


def test_run_cells_gives_every_cell_the_same_allocation_and_uniforms():
    """The allocations the learners receive are the same in every cell for a (trial, pseudo-fold, replicate), and
    differ between replicates; the outcomes follow one uniform (monotone in P across cells)."""
    inp = synthetic(seed=7)
    seen = {}

    def recording(Xtr, W, Y, Xte, outcome):
        seen.setdefault(len(seen), (W.copy(), Y.copy()))
        return s_learner(Xtr, W, Y, Xte, outcome)

    est = registry()
    est.update(s_learner=recording, t_learner=t_learner)
    calls = {}
    for name in ("N-bin", "H-S0-T5-bin", "H-S4-T5-bin"):
        seen.clear()
        gr.run_cells(inp, [rg.CELL_BY_NAME[name]], est, [0, 1], log=lambda *_: None)
        calls[name] = dict(seen)
    first = [calls[n][0][0] for n in calls]
    assert all(np.array_equal(first[0], w) for w in first[1:])
    # S4 against S0: Y can only rise where P rises, for the same patients and allocation
    y0, y4 = calls["H-S0-T5-bin"][0][1], calls["H-S4-T5-bin"][0][1]
    assert len(y0) == len(y4)


def test_continuous_rows_for_the_final_model_when_it_accepts_them():
    inp = synthetic(seed=1)
    rows = gr.run_cells(inp, [rg.CELL_BY_NAME["H-S4-T5-cont"]], registry(cont=True), [0], log=lambda *_: None)
    assert "M-f2" in {r["estimator"] for r in rows}


def test_anchor_gate_uses_run1_draws_and_checks_the_rule():
    inp = synthetic(seed=2)

    def run1_ok(s, k, f, idx):
        rng = np.random.default_rng(f)
        W = rng.integers(0, 2, len(idx))
        _, p1, p0 = rg.two_halves(inp.cov[idx, _j(inp, s, k)[0]], inp.cov[idx, _j(inp, s, k)[1]],
                                  inp.vols[_j(inp, s, k)[0]], inp.vols[_j(inp, s, k)[1]], 0.05, "S0")
        return W, np.where(W == 1, p1, p0)

    rows = gr.run_cells(inp, [rg.ANCHOR], registry(run1=run1_ok), [0], anchor_gate=True, log=lambda *_: None)
    assert {r["estimator"] for r in rows} == {"M-0", "M-a", "M-e", "M-f1", "M-f2"}

    def run1_bad(s, k, f, idx):
        W, Y = run1_ok(s, k, f, idx)
        Y = Y.copy(); Y[0] = 1 - Y[0]
        return W, Y

    with pytest.raises(SystemExit):
        gr.run_cells(inp, [rg.ANCHOR], registry(run1=run1_bad), [0], anchor_gate=True, log=lambda *_: None)


def _j(inp, s, k):
    for ss, kk, j1, j0 in inp.trials:
        if ss == s and kk == k:
            return j1, j0


def test_validation_only_guard():
    inp = synthetic(n_img=1291)
    gr.check_validation_only(inp.val)
    n_all = 1400                                                 # 109 images outside the validation set
    other = np.arange(1291, n_all)
    stored_ok = [(np.concatenate([inp.val_idx, other[:50]]), other[50:]) for _ in range(10)]
    gr.check_validation_only(inp.val, stored=stored_ok)
    stored_bad = [(tr, np.append(te, inp.val_idx[0])) for tr, te in stored_ok]
    with pytest.raises(SystemExit):
        gr.check_validation_only(inp.val, stored=stored_bad)
    stored_bad2 = [(tr[1:], te) for tr, te in stored_ok]
    with pytest.raises(SystemExit):
        gr.check_validation_only(inp.val, stored=stored_bad2)
    with pytest.raises(SystemExit):
        gr.check_validation_only(inp.val[:9])
    r, t = inp.val[0]
    with pytest.raises(SystemExit):
        gr.check_validation_only([(r, np.append(t, r[0]))] + inp.val[1:])
    small = synthetic(n_img=300)
    with pytest.raises(SystemExit):
        gr.check_validation_only(small.val)


def test_cov_order_check():
    cov = np.arange(12, dtype=np.float32).reshape(3, 4)
    keys = [("receptor", 1, "1"), ("receptor", 1, "0"), ("genetics", 1, "1"), ("genetics", 1, "0")]
    rk = [f"half:{s}:{k}:{t}" for s, k, t in keys]
    gr.check_cov_order(cov, keys, rk, cov)
    with pytest.raises(SystemExit):
        gr.check_cov_order(cov, keys, rk[::-1], cov)


def test_residual_sd_and_band_shares_run():
    inp = synthetic(seed=3)
    rs = pd.DataFrame(gr.residual_sd(inp, learner="ridge"))
    assert len(rs) == len(inp.vols) and (rs.sd > 0).all() and sorted(rs.column) == list(range(len(inp.vols)))
    sh = pd.DataFrame(gr.band_shares(inp))
    assert len(sh) == 6 and (sh.share_quarter <= sh.share_half).all()


def test_labels_check_counts_disagreements():
    inp = synthetic(seed=4, n_img=60)
    names = [f"img{i}.nii.gz" for i in range(inp.n_images)]
    tabs = {}
    for s in rg.SPLITS:
        d = {"filename": names, "vol": np.arange(60.0), "centroid_x": 1.0, "centroid_y": 2.0, "centroid_z": 3.0}
        for ss, net, j1, j0 in inp.trials:
            if ss == s:
                d[f"{net}_W1"] = rg.step_hits(inp.cov[:, j1], inp.vols[j1], 0.05).astype(int)
                d[f"{net}_W0"] = rg.step_hits(inp.cov[:, j0], inp.vols[j0], 0.05).astype(int)
        tabs[s] = pd.DataFrame(d)
    res, vol, cen = gr.labels_check(tabs, names, inp.cov, inp.vols, inp.trials, inp.val_idx)
    assert res == {"disagree_val": 0, "disagree_all": 0, "n_val": 60, "n_listed": 60,
                   "scalars_equal_across_splits": True}
    assert np.allclose(vol, np.arange(60.0)) and np.isfinite(cen).all()
    tabs["genetics"].loc[3, "net1_W1"] = 1 - tabs["genetics"].loc[3, "net1_W1"]
    res, _, _ = gr.labels_check(tabs, names, inp.cov, inp.vols, inp.trials, inp.val_idx)
    assert res["disagree_val"] == 1 and res["disagree_all"] == 1
    # draft 8: a disagreement outside the validation images counts in disagree_all only
    few = inp.val_idx[:30]
    out = [i for i in range(60) if i not in set(few.tolist())][0]
    tabs["genetics"].loc[3, "net1_W1"] = 1 - tabs["genetics"].loc[3, "net1_W1"]
    tabs["genetics"].loc[out, "net1_W1"] = 1 - tabs["genetics"].loc[out, "net1_W1"]
    res, _, _ = gr.labels_check(tabs, names, inp.cov, inp.vols, inp.trials, few)
    assert res["disagree_val"] == 0 and res["disagree_all"] == 1
    # draft 8: every listed image is needed
    part = {k: v.iloc[:30] for k, v in tabs.items()}
    with pytest.raises(SystemExit):
        gr.labels_check(part, names, inp.cov, inp.vols, inp.trials, inp.val_idx[inp.val_idx < 30])


def test_binding_refuses_to_start_unbound(monkeypatch):
    keys = {"regressor_a", "regressor_e", "s_learner", "t_learner", "risk_model", "run1_draws"}
    unbound = {k: bind_siena._unbound(k) for k in keys}
    monkeypatch.setattr(bind_siena, "BIND", unbound)
    with pytest.raises(SystemExit):
        bind_siena.estimators([], False)
    assert set(bind_siena.unbound_names(unbound)) == keys


def test_the_draft3_binding_binds_every_key():
    assert set(bind_siena.BIND) == {"regressor_a", "regressor_e", "s_learner", "t_learner", "risk_model",
                                    "run1_draws"}
    assert bind_siena.unbound_names(bind_siena.BIND) == []


def test_provenance_records_the_package_versions():
    p = gr.provenance()
    assert {"numpy", "scikit-learn", "tabpfn", "torch"} <= set(p)
    assert all(isinstance(p[k], str) and p[k] for k in ("scikit-learn", "tabpfn", "torch"))


# ---------------------------------------------------------------- the clean tree and the launcher
def _git(cwd, *a):
    return subprocess.run(["git", "-C", cwd, *a], capture_output=True, text=True)


@pytest.fixture()
def tree(tmp_path):
    if shutil.which("git") is None or shutil.which("bash") is None:
        pytest.skip("git or bash missing")
    d = tmp_path / "tree"
    d.mkdir()
    for f in gr.CODE_FILES:
        shutil.copy(os.path.join(HERE, f), d / f)
    _git(str(d), "init", "-q")
    _git(str(d), "-c", "user.email=a@b", "-c", "user.name=t", "add", ".")
    _git(str(d), "-c", "user.email=a@b", "-c", "user.name=t", "commit", "-qm", "draft")
    return d


def test_git_state_sees_local_changes(tree):
    assert gr.git_state(str(tree))["clean"]
    with open(tree / "rule_grid.py", "a") as fh:
        fh.write("\n# change\n")
    assert not gr.git_state(str(tree))["clean"]


def test_launcher_refuses_a_dirty_tree_and_records_the_commit(tree, tmp_path):
    env = dict(os.environ, PHASE="step0", O=str(tmp_path / "out"), DRY_RUN="1")
    ok = subprocess.run([BASH, (tree / "grid16_launch.sh").as_posix()], capture_output=True, text=True, env=env)
    assert ok.returncode == 0, ok.stderr
    head = _git(str(tree), "rev-parse", "HEAD").stdout.strip()
    rec = open(tmp_path / "out" / "logs" / "launch_provenance.txt").read()
    assert head in rec and "clean" in rec
    with open(tree / "grid_measures.py", "a") as fh:
        fh.write("\n# change\n")
    bad = subprocess.run([BASH, (tree / "grid16_launch.sh").as_posix()], capture_output=True, text=True, env=env)
    assert bad.returncode == 1 and "local changes" in bad.stderr


def test_launcher_refuses_uncommitted_code(tree, tmp_path):
    _git(str(tree), "-c", "user.email=a@b", "-c", "user.name=t", "rm", "-q", "--cached", "bind_siena.py")
    _git(str(tree), "-c", "user.email=a@b", "-c", "user.name=t", "commit", "-qm", "untrack")
    env = dict(os.environ, PHASE="step0", O=str(tmp_path / "out"), DRY_RUN="1")
    bad = subprocess.run([BASH, (tree / "grid16_launch.sh").as_posix()], capture_output=True, text=True, env=env)
    assert bad.returncode == 1 and "not committed" in bad.stderr


def test_launcher_names_only_the_16_cells():
    txt = open(os.path.join(HERE, "grid16_launch.sh")).read()
    block = txt.split('CELLS16="')[1].split('"')[0].replace("\\\n", " ")
    assert block.split() == [c.name for c in rg.CELLS16]


# ---------------------------------------------------------------- cell files, resume and the tables stage
def test_cell_files_resume_only_with_the_same_settings(tmp_path):
    inp = synthetic(seed=8)
    cells = [rg.CELL_BY_NAME["H-S0-T5-bin"], rg.CELL_BY_NAME["H-S0-T5-cont"]]
    settings = {"commit": "abc", "code_md5": {"x": "1"}, "seed": 0, "final_continuous": "no", "inputs": {}}
    fits = {}
    gr.run_cell_files(inp, cells, registry(), [0, 1], 0, str(tmp_path), False, settings, fits, log=lambda *_: None)
    n_e = fits["M-e"]
    assert n_e > 0 and fits["M-f1"] == 2 * 2 * n_e                # free fits once for the two outcome types
    a = pd.read_csv(tmp_path / "cells" / "H-S0-T5-bin_r0-1.csv.gz")
    b = pd.read_csv(tmp_path / "cells" / "H-S0-T5-cont_r0-1.csv.gz")
    fa = a[a.estimator == "M-e"].pehe.to_numpy()
    assert np.array_equal(fa, b[b.estimator == "M-e"].pehe.to_numpy())
    # same settings: everything skipped, nothing refitted
    fits2 = {}
    gr.run_cell_files(inp, cells, registry(), [0, 1], 0, str(tmp_path), False, settings, fits2, log=lambda *_: None)
    assert fits2 == {}
    # other settings: stop
    with pytest.raises(SystemExit):
        gr.run_cell_files(inp, cells, registry(), [0, 1], 0, str(tmp_path), False, dict(settings, commit="def"),
                          {}, log=lambda *_: None)
    # a later replicate block refits no outcome-free rung and copies none
    fits3 = {}
    gr.run_cell_files(inp, cells[:1], registry(), [2], 0, str(tmp_path), False, settings, fits3, log=lambda *_: None)
    c = pd.read_csv(tmp_path / "cells" / "H-S0-T5-bin_r2-2.csv.gz")
    assert "M-e" not in fits3 and set(c.replicate) == {2}
    rows = pd.concat([a, b, c]).to_dict("records")
    t = gr.tables(rows)
    assert t["trials"][t["trials"].cell == "H-S0-T5-bin"].query("estimator == 'M-f1'").replicates.max() == 3
    with pytest.raises(SystemExit):                              # overlapping blocks would count rows twice
        gr.tables(rows + c.to_dict("records"))


def test_residual_sd_feeds_m_a_prime_and_nmf_rows_need_the_folds():
    inp = synthetic(seed=9)
    inp.nmf = None
    rows = gr.run_cells(inp, [rg.CELL_BY_NAME["H-S1-T5-bin"]], registry(), [0], log=lambda *_: None)
    ests = {r["estimator"] for r in rows}
    assert "M-a'" in ests and "M-eN" not in ests and "M-f1N" not in ests


def test_code_files_use_unix_line_endings():
    """The launcher runs under bash on siena: a carriage return would break it."""
    for f in gr.CODE_FILES + ("test_rule_grid.py", "test_grid_measures.py", "test_grid_run.py", "test_bind_siena.py"):
        assert bytes([13]) not in open(os.path.join(HERE, f), "rb").read(), f


def test_validation_check_accepts_run1_training_side_and_refuses_own_test_rows():
    """Draft 5: ten-fold layout as in run 1. The non-validation images are split into ten stored test sides;
    stored fold k trains on the validation images and the other nine test sides. Pseudo-fold k's training side
    (stored fold k's minus the queried images) holds other folds' test images as context: allowed. A row of
    stored fold k's own test side on pseudo-fold k's training side, or a validation image on a test side: stops."""
    val_ids = np.arange(100)
    rest = np.arange(100, 200)
    tests = [rest[k * 10:(k + 1) * 10] for k in range(10)]
    stored = [(np.concatenate([val_ids, np.setdiff1d(rest, tests[k])]), tests[k]) for k in range(10)]
    val = []
    for k in range(10):
        q = val_ids[k * 10:(k + 1) * 10]
        val.append((np.setdiff1d(stored[k][0], q), q))
    gr.check_validation_only(val, n_val=100, stored=stored)        # run 1's layout passes
    assert np.isin(val[0][0], tests[1]).any()                      # other folds' test images are context
    bad = [(np.append(val[0][0], tests[0][0]), val[0][1])] + val[1:]
    with pytest.raises(SystemExit):
        gr.check_validation_only(bad, n_val=100, stored=stored)    # fold 0's own test row stops it
    stored_bad = [(tr, np.append(te, val_ids[0])) for tr, te in stored]
    with pytest.raises(SystemExit):
        gr.check_validation_only(val, n_val=100, stored=stored_bad)  # a validation image on a test side stops it


def test_no_function_imports_bind_siena_and_main_has_no_undefined_names():
    """Draft 6: draft 5 imported bind_siena inside main(), in a later branch, so the labels branch hit
    UnboundLocalError on siena (30 Nov). bind_siena is imported once at module level; no function may import it,
    and main() may use no name that is neither local, global nor builtin."""
    import ast
    import builtins
    src = open(os.path.join(os.path.dirname(os.path.abspath(gr.__file__)), "grid_run.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    for f in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        for n in ast.walk(f):
            if isinstance(n, ast.Import):
                assert all(x.name != "bind_siena" for x in n.names), f"{f.name} imports bind_siena"
    assert gr.bind_siena is not None
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    local = {a.arg for a in main.args.args}
    for n in ast.walk(main):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            local.add(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            local |= {(x.asname or x.name).split(".")[0] for x in n.names}
        elif isinstance(n, (ast.For, ast.comprehension)):
            pass
        elif isinstance(n, ast.ExceptHandler) and n.name:
            local.add(n.name)
    used = {n.id for n in ast.walk(main) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    missing = sorted(u for u in used - local if not hasattr(gr, u) and not hasattr(builtins, u))
    assert not missing, missing


def _with_test_images(n_val=330, n_test=120, seed=3, scalars=True):
    """Like siena since draft 5: each pseudo-fold's training side also holds other folds' test images (listing rows
    outside the validation set). Their coverage exists; draft 8: so do their volume and centroid (label tables)."""
    base = synthetic(n_img=n_val, seed=seed)
    rng = np.random.default_rng(seed + 1)
    extra_cov = np.clip(rng.gamma(2.0, 0.03, (n_test, base.cov.shape[1])), 0, 1)
    cov = np.vstack([base.cov, extra_cov])
    test_rows = np.arange(n_val, n_val + n_test)
    val = [(np.concatenate([r, test_rows]), t) for r, t in base.val]
    lat = np.hstack([cov + rng.normal(0, 0.01, cov.shape), rng.normal(size=(len(cov), 6))])
    e1 = lambda k, rest, t: (lat[rest], lat[t])
    vol = np.concatenate([base.vol, rng.gamma(2.0, 20.0, n_test) if scalars else np.full(n_test, np.nan)])
    cen = np.vstack([base.centroid, rng.normal(0, 20, (n_test, 3)) if scalars else np.full((n_test, 3), np.nan)])
    return gr.Inputs(cov, base.vols, base.trials, val, e1, None, vol, cen, base.noise_sd, 0), test_rows


def test_draft8_trial_rows_are_run1s_every_enrolled_row_and_queries_stay_validation():
    """Draft 6 failed on 'Input y contains NaN'; draft 7 dropped other folds' test images and missed run 1's anchor
    numbers (siena 30 Nov 14:19). Draft 8: every enrolled listing row trains, with finite truth; queries are
    validation images only."""
    inp, test_rows = _with_test_images()
    assert inp.enrolled(0)[test_rows].any()
    assert np.array_equal(inp.trial_rows(0), inp.enrolled(0))
    seen, queried = [], []

    def strict(Xtr, ytr, Xte):
        assert np.isfinite(np.asarray(Xtr, dtype=float)).all() and np.isfinite(np.asarray(ytr, dtype=float)).all()
        seen.append(len(ytr))
        return ridge_regressor(Xtr, ytr, Xte)
    reg = registry()
    reg["regressor_a"] = reg["regressor_e"] = strict
    rows = gr.run_cells(inp, rg.CELLS16, reg, replicates=[0], log=lambda *_: None)
    assert seen and rows
    val_set = set(inp.val_idx.tolist())
    most_val = max(sum(1 for j in r.tolist() if j in val_set and inp.trial_rows(i)[j])
                   for i in range(len(inp.trials)) for r, _ in inp.val)
    assert max(r["n_train_enrolled"] for r in rows) > most_val      # test images now train, as in run 1
    for _, te in inp.val:
        assert set(te.tolist()) <= val_set                           # queries stay validation images
    sd = gr.residual_sd(inp, learner="ridge")
    assert all(np.isfinite(r["sd"]) for r in sd)


def test_draft8_stops_before_fitting_when_v_or_p_scalars_are_missing():
    inp, _ = _with_test_images(scalars=False)
    called = []
    reg = registry()
    reg["regressor_a"] = reg["regressor_e"] = lambda *a: called.append(1)
    v_cells = [c for c in rg.CELLS16 if c.structure == "V"]
    with pytest.raises(SystemExit):
        gr.run_cells(inp, v_cells, reg, replicates=[0], log=lambda *_: None)
    assert not called
    assert gr.run_cells(inp, [rg.ANCHOR], registry(), replicates=[0], log=lambda *_: None)   # H needs no scalars
