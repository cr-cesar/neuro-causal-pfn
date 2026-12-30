"""Paper B's retraining on E13a (28 Dec 2026): the no/weak-effect share of the
virtual trials, its launch string, the site pool from a fold file's training
latents, and the toy check's precision switch. CPU only."""
import importlib.util
import os

import numpy as np
import pytest

from neurocausalpfn.prior.atlas import FunctionalAtlas
from neurocausalpfn.prior.neuro_prior import HyperPrior, NeuroPriorDGP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(rel):
    spec = importlib.util.spec_from_file_location(os.path.basename(rel)[:-3], os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def atlas():
    return FunctionalAtlas.synthetic(shape=(24, 28, 24), n_networks=6, seed=0)


FINAL = dict(p_te=(0.9, 1.0), p_re=(0.0, 0.05), threshold=(0.03, 0.08), label_noise=(0.0, 0.0))


def _dgps(atlas, hyper, n, seed=0):
    rng = np.random.default_rng(seed)
    return [NeuroPriorDGP(atlas, rng, hyper) for _ in range(n)], rng


# ---------------------------------------------------------------- no/weak-effect share

def test_default_share_draws_the_same_processes_as_before(atlas):
    """Shares of 0 (the default) make no extra draw: the processes and the
    generator's state are those of the final prior."""
    a, ra = _dgps(atlas, HyperPrior(**FINAL), 200)
    b, rb = _dgps(atlas, HyperPrior(**FINAL, p_null=0.0, p_weak=0.0, p_te_weak=(0.2, 0.3)), 200)
    assert [d.describe() for d in a] == [d.describe() for d in b]
    assert ra.uniform() == rb.uniform()
    assert all("effect_kind" not in d.describe() for d in a)
    assert all(0.9 <= d.p_te <= 1.0 for d in a)


def test_null_share_gives_trials_without_effect(atlas):
    dgps, _ = _dgps(atlas, HyperPrior(**FINAL, p_null=1.0), 50)
    for d in dgps:
        assert d.p_te == 0.0 and d.effect_kind == "null" and d.describe()["effect_kind"] == "null"
        for n in d.networks:
            for s in (0.0, 1.0, d.both_hit_value):
                assert d.cate(n, s) == 0.0                     # both arms recover with RE only
                assert d.mu(n, s, 1) == pytest.approx(d.p_re)


def test_null_and_weak_shares_and_ranges(atlas):
    dgps, _ = _dgps(atlas, HyperPrior(**FINAL, p_null=0.2, p_weak=0.3, p_te_weak=(0.1, 0.9)), 4000)
    kinds = np.array([d.effect_kind for d in dgps])
    te = np.array([d.p_te for d in dgps])
    assert abs((kinds == "null").mean() - 0.2) < 0.03 and abs((kinds == "weak").mean() - 0.3) < 0.03
    assert np.all(te[kinds == "null"] == 0.0)
    assert np.all((te[kinds == "weak"] >= 0.1) & (te[kinds == "weak"] <= 0.9))
    assert np.all((te[kinds == "base"] >= 0.9) & (te[kinds == "base"] <= 1.0))


def test_fixed_te_is_never_replaced(atlas):
    d = NeuroPriorDGP(atlas, np.random.default_rng(0), HyperPrior(**FINAL, p_null=1.0), p_te=1.0)
    assert d.p_te == 1.0 and d.effect_kind == "base"


@pytest.mark.parametrize("kw", [dict(p_null=0.7, p_weak=0.5), dict(p_null=-0.1), dict(p_weak=1.5),
                                dict(p_te_weak=(0.5, 0.2)), dict(p_te_weak=(0.1, 1.2))])
def test_bad_shares_or_ranges_are_refused(kw):
    with pytest.raises(ValueError):
        HyperPrior(**kw)


def test_launch_string_reaches_the_virtual_trial_hyper():
    from neurocausalpfn.train.launch_cfg import cfg_from_env
    from neurocausalpfn.train.train_pfn import _as_ranges

    env = {"FAMILY": "mixture", "FAMILY_WEIGHTS": "0 1", "CACHE": "pool.npz", "CURRICULUM": "loguniform",
           "GILES_HYPER": "random_partitions=1 threshold=0.03:0.08 p_te=0.9:1 p_re=0:0.05 label_noise=0:0 "
                          "p_null=0.2 p_weak=0.3 p_te_weak=0.1:0.9"}
    cfg = cfg_from_env(env)
    g = cfg["prior"]["hyper_giles"]
    assert g["p_null"] == 0.2 and g["p_weak"] == 0.3 and g["p_te_weak"] == [0.1, 0.9]
    assert cfg["pfn"]["curriculum"] == "loguniform"
    h = HyperPrior(**_as_ranges(g))
    assert h.p_null == 0.2 and h.p_te_weak == (0.1, 0.9) and h.p_te == (0.9, 1.0)
    # without the new keys the cfg is the final launch's
    env.pop("CURRICULUM")
    env["GILES_HYPER"] = "random_partitions=1 threshold=0.03:0.08 p_te=0.9:1 p_re=0:0.05 label_noise=0:0"
    cfg = cfg_from_env(env)
    assert "p_null" not in cfg["prior"]["hyper_giles"] and "curriculum" not in cfg["pfn"]


# ---------------------------------------------------------------- site pool

def _site_inputs(tmp_path, n_uclh=6, n_kch=5, d=4, kch_fold=-1, anat_all=False):
    rng = np.random.default_rng(0)
    uclh = [f"{i:016x}.nii.gz" for i in range(n_uclh)]
    kch = [f"sub-K{i}.nii.gz" for i in range(n_kch)]
    names = uclh + kch
    rows = ["filename,group,rank,fold"]
    for i, n in enumerate(uclh):
        rows.append(f"{n},g{i},0,{i % 2}")
    for n in kch:
        rows.append(f"{n},site_{n[:-7]},0,{kch_fold}")
    (tmp_path / "fold_table.csv").write_text("\n".join(rows) + "\n")
    Z = rng.normal(size=(len(names), d)).astype(np.float32)
    te = [i for i, n in enumerate(uclh) if i % 2 == 0]                 # fold 0's test images
    tr = [i for i in range(len(names)) if i not in te]
    tr = tr[::-1]                                                      # an order unlike the table's
    np.savez(tmp_path / "fold0.npz", Ztr=Z[tr], Zte=Z[te], tr_idx=np.array(tr), te_idx=np.array(te),
             files=np.array(names), fold=0, n_folds=2, eid="E13a", seed=0, channel="disconnectome")
    anat_names = sorted(names) if anat_all else sorted(kch)
    m = len(anat_names)
    np.savez(tmp_path / "anatomy.npz", overlaps=rng.random((m, 3, 2)).astype(np.float32),
             overlaps_network=rng.random((m, 3)).astype(np.float32),
             overlaps_receptor=rng.random((m, 3, 2)).astype(np.float32),
             overlaps_genetics=rng.random((m, 3, 2)).astype(np.float32),
             centroids=rng.random((m, 3)).astype(np.float32), volumes=rng.random(m) * 1000,
             files=np.array(anat_names), networks=np.array([1, 2, 3]), channel=np.array("disconnectome"),
             images_dir=np.array("/img"), threshold=np.array(0.5), modality=np.array("receptor"))
    return names, kch, Z, tr


def test_site_pool_takes_the_site_rows_of_ztr(tmp_path, capsys):
    bsp = _load("scripts/paperB/build_site_pool.py")
    names, kch, Z, tr = _site_inputs(tmp_path)
    out = tmp_path / "pool" / "fold0.npz"
    rc = bsp.main(["--fold-file", str(tmp_path / "fold0.npz"), "--fold-table", str(tmp_path / "fold_table.csv"),
                   "--anatomy-cache", str(tmp_path / "anatomy.npz"), "--out", str(out)])
    assert rc == 0
    text = capsys.readouterr().out
    assert "site rows (sub-K*): 5 in the fold table" in text and "sub-K0" not in text
    with np.load(out, allow_pickle=True) as p, np.load(tmp_path / "anatomy.npz") as a:
        files = [str(f) for f in p["files"]]
        assert sorted(files) == sorted(kch)
        np.testing.assert_array_equal(p["Z"], Z[[names.index(f) for f in files]])   # the fold file's Ztr rows
        order = [list(a["files"]).index(f) for f in files]
        np.testing.assert_array_equal(p["overlaps"], a["overlaps"][order])
        np.testing.assert_array_equal(p["volumes"], a["volumes"][order])
        assert int(p["n_main"]) == 0 and int(p["n_extra"]) == 5 and int(p["fold"]) == 0
        assert str(p["channel"]) == "disconnectome" and float(p["threshold"]) == 0.5
    # the same pool as its own reference: same keys and scalars
    out2 = tmp_path / "pool2.npz"
    assert bsp.main(["--fold-file", str(tmp_path / "fold0.npz"), "--fold-table", str(tmp_path / "fold_table.csv"),
                     "--anatomy-cache", str(tmp_path / "anatomy.npz"), "--reference", str(out),
                     "--no-names", "--out", str(out2)]) == 0
    with np.load(out2, allow_pickle=True) as p:
        assert "files" not in p.files and "images_dir" not in p.files and len(p["Z"]) == 5


def test_site_rows_outside_fold_minus_one_are_refused(tmp_path):
    bsp = _load("scripts/paperB/build_site_pool.py")
    _site_inputs(tmp_path, kch_fold=3)
    with pytest.raises(SystemExit, match="must all be -1"):
        bsp.main(["--fold-file", str(tmp_path / "fold0.npz"), "--fold-table", str(tmp_path / "fold_table.csv"),
                  "--anatomy-cache", str(tmp_path / "anatomy.npz"), "--out", str(tmp_path / "p.npz")])


def test_all_rows_pool_takes_every_image_of_the_fold_file(tmp_path, capsys):
    """--all-rows (30 Dec): the training side from Ztr and the held-out images
    from Zte, all from the same fold encoder; counts by site and side."""
    bsp = _load("scripts/paperB/build_site_pool.py")
    names, kch, Z, tr = _site_inputs(tmp_path, anat_all=True)
    out = tmp_path / "all.npz"
    assert bsp.main(["--fold-file", str(tmp_path / "fold0.npz"), "--fold-table", str(tmp_path / "fold_table.csv"),
                     "--anatomy-cache", str(tmp_path / "anatomy.npz"), "--all-rows", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "all rows: 11 of 11 images" in text
    assert "by site: KCH 5, UCLH 6 (total 11)" in text
    assert "by side: held out (fold 0) 3, training side 8 (total 11)" in text
    assert "sub-K0" not in text
    with np.load(out, allow_pickle=True) as p:
        files = [str(f) for f in p["files"]]
        assert sorted(files) == sorted(names) and len(p["Z"]) == 11
        np.testing.assert_array_equal(p["Z"], Z[[names.index(f) for f in files]])   # Ztr and Zte rows
        assert str(p["site_prefix"]) == "all"


def test_all_rows_refuses_a_table_of_other_images(tmp_path):
    bsp = _load("scripts/paperB/build_site_pool.py")
    _site_inputs(tmp_path, anat_all=True)
    t = (tmp_path / "fold_table.csv").read_text().splitlines()
    (tmp_path / "fold_table.csv").write_text("\n".join(t[:-1]) + "\n")            # one image fewer
    with pytest.raises(SystemExit, match="must be the same images"):
        bsp.main(["--fold-file", str(tmp_path / "fold0.npz"), "--fold-table", str(tmp_path / "fold_table.csv"),
                  "--anatomy-cache", str(tmp_path / "anatomy.npz"), "--all-rows", "--out", str(tmp_path / "p.npz")])


# ---------------------------------------------------------------- toy check

def test_toy_precision_switch():
    tt = _load("scripts/toy_prior/train_toy.py")
    assert tt.toy_config(50, "loguniform", 0, 1000, "o")["amp"] is False            # job J's float32
    cfg = tt.toy_config(50, "loguniform", 0, 1000, "o", precision="amp")
    assert cfg["amp"] is True and cfg["pfn"]["curriculum"] == "loguniform"
