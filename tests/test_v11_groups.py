"""V11's two network groups (rule approved by César, 11 Dec 2026): the overlap
table, the clusters, the seeded draw, the fallback, the flags and the checks.
CPU only, small synthetic atlases."""
import json
import os

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")

from neurocausalpfn.phase1b import v11_groups as vg
from neurocausalpfn.phase1b.v11_groups import GroupsError
from tests.phase1b_synth import SHAPE

Z0 = {"receptor": 0, "genetics": 8}


def _block(a, slot, z0, label_lo=1, label_hi=2):
    i, j = divmod(slot, 4)
    a[4 * i:4 * i + 4, 4 * j:4 * j + 4, z0:z0 + 2] = label_lo
    a[4 * i:4 * i + 4, 4 * j:4 * j + 4, z0 + 2:z0 + 4] = label_hi


def _atlas(root, slots=None, cover=None):
    """Network n of a split sits in its own 4x4x4 block (``slot``), cut in two
    halves along z; networks given the same slot are identical (overlap 1).
    ``slots[split][n]`` overrides the slot (default n-1); ``cover`` =
    (split, n, other_split) makes that network cover the whole region of the
    other split, so it overlaps strongly all 16 of its networks."""
    slots = slots or {}
    for split in vg.SPLITS:
        d = os.path.join(root, "2mm_parcellations", split)
        os.makedirs(d)
        for n in range(1, 17):
            a = np.zeros(SHAPE, dtype=np.int16)
            if cover and cover[:2] == (split, n):
                z0 = Z0[cover[2]]
                a[0:16, 0:16, z0:z0 + 2] = 1
                a[0:16, 0:16, z0 + 2:z0 + 4] = 2
            else:
                _block(a, slots.get(split, {}).get(n, n - 1), Z0[split])
            nib.save(nib.Nifti1Image(a, np.eye(4)), os.path.join(d, f"{n}_net{n}.nii.gz"))
    return root


def _table(tmp_path, **kw):
    atlas = _atlas(str(tmp_path / "atlas"), **kw)
    out = str(tmp_path / "table.csv")
    md5 = vg.write_overlap_table(atlas, out)
    return out, md5


def test_seed_is_fixed_and_stated():
    import hashlib
    assert vg.GROUPS_SEED == 667738721
    assert vg.GROUPS_SEED == int(hashlib.sha256(b"V11 groups 11 Dec 2026").hexdigest(), 16) % 2 ** 32
    from neurocausalpfn.experiments.registry import V11_GROUPS_FILE
    assert V11_GROUPS_FILE == vg.DEFAULT_GROUPS_FILE


def test_no_overlap_gives_a_reproducible_8_8_draw(tmp_path):
    table, md5 = _table(tmp_path)
    rows = vg.read_overlap_table(table, md5)
    assert len(rows) == 32 * 31 // 2 and not vg.strong_pairs(rows)
    assert open(table + ".md5").read().split()[0] == md5
    g1 = vg.draw_groups(table, md5)
    g2 = vg.draw_groups(table, md5)
    assert g1 == g2
    for s in vg.SPLITS:
        a, b = g1["groups"]["A"][s], g1["groups"]["B"][s]
        assert len(a) == len(b) == 8 and sorted(a + b) == list(range(1, 17))
        assert g1["per_split"][s]["choices_kept"] == 12870 and not g1["per_split"][s]["fallback"]
        assert g1["excluded"]["V11a"][s] == [] and g1["excluded"]["V11b"][s] == []
    assert g1["train_networks"]["V11b"] == g1["held_out"]["V11a"]
    assert g1["seed"] == vg.GROUPS_SEED and g1["table_md5"] == md5
    # the two splits are drawn apart (different picks from the same 12,870)
    assert g1["groups"]["A"]["receptor"] != g1["groups"]["A"]["genetics"]


def test_overlap_coefficient_is_shared_over_smaller_half(tmp_path):
    table, md5 = _table(tmp_path, slots={"receptor": {2: 0}})      # receptor 2 = receptor 1
    rows = vg.read_overlap_table(table, md5)
    r = [x for x in rows if (x["split_a"], x["network_a"], x["split_b"], x["network_b"])
         == ("receptor", "1", "receptor", "2")][0]
    assert float(r["max_overlap"]) == 1.0 and int(r["shared_voxels"]) == 32 and int(r["strong"]) == 1
    other = [x for x in rows if x["network_a"] == "1" and x["network_b"] == "3"
             and x["split_a"] == x["split_b"] == "receptor"][0]
    assert float(other["max_overlap"]) == 0.0 and int(other["strong"]) == 0


def test_cluster_of_three_is_kept_whole(tmp_path):
    # receptor 2 = receptor 1 (same block); receptor 3's half 1 lies half inside it -> chain 1-2-3
    atlas = _atlas(str(tmp_path / "atlas"), slots={"receptor": {2: 0}})
    p = os.path.join(atlas, "2mm_parcellations", "receptor", "3_net3.nii.gz")
    a = np.zeros(SHAPE, dtype=np.int16)
    a[0:4, 2:6, 0:2] = 1                # 32 voxels, 16 of them inside receptor 2's half 1
    a[0:4, 2:6, 2:4] = 2
    nib.save(nib.Nifti1Image(a, np.eye(4)), p)
    out = str(tmp_path / "t.csv")
    md5 = vg.write_overlap_table(atlas, out)
    g = vg.draw_groups(out, md5)
    ps = g["per_split"]["receptor"]
    assert ps["clusters"] == [[1, 2, 3]] and not ps["fallback"]
    assert ps["choices_kept"] == 1287 + 1287         # C(13,5) with the cluster in A + C(13,8) out
    a_ = set(g["groups"]["A"]["receptor"])
    assert {1, 2, 3} <= a_ or not {1, 2, 3} & a_
    assert g["excluded"]["V11a"]["receptor"] == [] and g["excluded"]["V11b"]["receptor"] == []


def test_cluster_of_nine_falls_back_and_flags(tmp_path):
    table, md5 = _table(tmp_path, slots={"receptor": {n: 0 for n in range(1, 10)}})
    g = vg.draw_groups(table, md5)
    ps = g["per_split"]["receptor"]
    assert ps["clusters"] == [list(range(1, 10))] and ps["fallback"]
    assert ps["strong_pairs_split"] == 8 and ps["choices_kept"] == 18     # 8|1 or 1|8 of the nine
    A, B = set(g["groups"]["A"]["receptor"]), set(g["groups"]["B"]["receptor"])
    assert len(A) == len(B) == 8
    nine = set(range(1, 10))
    lone_in_b, lone_in_a = len(nine & B) == 1, len(nine & A) == 1
    assert lone_in_a or lone_in_b
    if lone_in_b:     # V11a trains on 8 of the nine: the ninth (held out) is flagged
        assert g["excluded"]["V11a"]["receptor"] == sorted(nine & B)
        assert g["excluded"]["V11b"]["receptor"] == sorted(nine & A)
    else:
        assert g["excluded"]["V11a"]["receptor"] == sorted(nine & B)
        assert g["excluded"]["V11b"]["receptor"] == sorted(nine & A)
    for run in ("V11a", "V11b"):
        dec = g["decisive_networks"][run]["receptor"]
        assert set(dec) == set(g["held_out"][run]["receptor"]) - set(g["excluded"][run]["receptor"])
    assert vg.draw_groups(table, md5) == g


def test_cross_split_overlap_flags(tmp_path):
    # genetics 1 covers the whole receptor region: it overlaps all 16 receptor networks
    table, md5 = _table(tmp_path, cover=("genetics", 1, "receptor"))
    g = vg.draw_groups(table, md5)
    assert not g["per_split"]["receptor"]["clusters"] and not g["per_split"]["genetics"]["clusters"]
    g1_in_a = 1 in g["groups"]["A"]["genetics"]
    trains, holds = ("V11a", "V11b") if g1_in_a else ("V11b", "V11a")
    # the run that trains on genetics 1 has every held-out receptor network flagged ...
    assert g["excluded"][trains]["receptor"] == g["held_out"][trains]["receptor"]
    assert g["excluded"][trains]["genetics"] == []
    # ... and the run that holds genetics 1 out has it flagged
    assert g["excluded"][holds]["genetics"] == [1]
    why = [x for x in g["excluded_why"][holds] if x["split"] == "genetics"][0]
    assert {d["split"] for d in why["overlaps_trained"]} == {"receptor"}


def _good():
    def a():
        return {"receptor": list(range(1, 9)), "genetics": list(range(9, 17))}

    def b():
        return {"receptor": list(range(9, 17)), "genetics": list(range(1, 9))}
    return {"train_networks": {"V11a": a(), "V11b": b()}, "held_out": {"V11a": b(), "V11b": a()}}


@pytest.mark.parametrize("bad", ["seven", "shared", "union", "swap", "split"])
def test_checks_fire_on_bad_groups(bad):
    vg.check_groups(_good())
    g = _good()
    if bad == "seven":
        g["train_networks"]["V11a"]["receptor"] = list(range(1, 8))
    elif bad == "shared":
        g["train_networks"]["V11b"]["receptor"] = list(range(8, 16))
    elif bad == "union":
        g["train_networks"]["V11a"]["receptor"] = list(range(1, 8)) + [17]
    elif bad == "swap":
        g["held_out"]["V11a"]["genetics"] = list(range(9, 17))   # not V11b's group
    else:
        del g["train_networks"]["V11a"]["genetics"]
    with pytest.raises(GroupsError):
        vg.check_groups(g)


def test_draw_refuses_without_the_posted_md5(tmp_path):
    table, md5 = _table(tmp_path)
    with pytest.raises(GroupsError):
        vg.draw_groups(table, "")
    with pytest.raises(GroupsError):
        vg.draw_groups(table, "0" * 32)
    with pytest.raises(GroupsError):
        vg.draw_groups(str(tmp_path / "missing.csv"), md5)
    with pytest.raises(GroupsError):
        vg.draw_groups(table, md5, seed=1)
    with open(table, "a") as f:                       # the table changed after it was posted
        f.write("receptor,1,receptor,2,1.0,1,1,1,1,1\n")
    with pytest.raises(GroupsError):
        vg.draw_groups(table, md5)


def test_scripts_run_in_order(tmp_path):
    import importlib.util

    def load(name):
        path = os.path.join(os.path.dirname(__file__), "..", "scripts", "phase1b", name)
        spec = importlib.util.spec_from_file_location(name[:-3], path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    atlas = _atlas(str(tmp_path / "atlas"))
    table = str(tmp_path / "out" / "table.csv")
    md5 = load("v11_overlap_check.py").main(["--atlas-dir", atlas, "--out", table])
    out = str(tmp_path / "out" / "groups.json")
    with pytest.raises(SystemExit):                   # no md5, no draw
        load("v11_draw_groups.py").main(["--table", table, "--out", out])
    load("v11_draw_groups.py").main(["--table", table, "--table-md5", md5, "--out", out])
    g = vg.load_groups(out)
    assert g["table_md5"] == md5 and g["seed"] == vg.GROUPS_SEED


def test_coverage_head_reads_the_groups_file(tmp_path):
    """V11a/V11b take their networks from the groups file; without it they refuse."""
    import torch  # noqa: F401
    from neurocausalpfn.experiments.registry import get_experiment
    from neurocausalpfn.phase1b.addons import OpenChoiceError, make_element
    from neurocausalpfn.vae.conv3d_vae import ConvVAE3D
    from tests.phase1b_synth import CHANNELS

    atlas = _atlas(str(tmp_path / "atlas"))
    table = str(tmp_path / "table.csv")
    md5 = vg.write_overlap_table(atlas, table)
    groups_file = str(tmp_path / "groups.json")

    def vae():
        return ConvVAE3D(1, zdim=4, in_shape=SHAPE, channels=tuple(CHANNELS), backbone="resnet")

    for eid in ("V11a", "V11b"):
        p = get_experiment(eid).params
        assert p["settings"]["train_networks"] == "groups_file" and p["settings"]["groups_run"] == eid
        s = dict(p["settings"], groups_file=groups_file, atlas_dir=atlas)
        with pytest.raises(OpenChoiceError):          # before the draw
            make_element(p["element"], s, eid).setup(vae(), SHAPE, 4, tuple(CHANNELS), "resnet")
    g = vg.draw_groups(table, md5)
    vg.write_groups(g, groups_file)
    for eid in ("V11a", "V11b"):
        p = get_experiment(eid).params
        s = dict(p["settings"], groups_file=groups_file, atlas_dir=atlas)
        el = make_element(p["element"], s, eid)
        el.setup(vae(), SHAPE, 4, tuple(CHANNELS), "resnet")
        nets = g["train_networks"][eid]
        assert len(el.keys) == 2 * 16
        assert {(k.split(":")[0], int(k.split(":")[1])) for k in el.keys} == \
            {(sp, n) for sp in vg.SPLITS for n in nets[sp]}
        st = el.state()["groups"]
        assert st["md5"] == vg.md5_file(groups_file) and st["seed"] == vg.GROUPS_SEED
        assert st["table_md5"] == md5
    # a groups file that breaks the checks stops the run
    bad = json.load(open(groups_file))
    bad["train_networks"]["V11b"] = bad["train_networks"]["V11a"]
    json.dump(bad, open(groups_file, "w"))
    p = get_experiment("V11b").params
    with pytest.raises(GroupsError):
        make_element(p["element"], dict(p["settings"], groups_file=groups_file, atlas_dir=atlas),
                     "V11b").setup(vae(), SHAPE, 4, tuple(CHANNELS), "resnet")


# --------------------------------------------------------------------------- #
# The joint draw (César, 22 Dec 2026)
# --------------------------------------------------------------------------- #
def _write_table(path, strong):
    """An overlap table with the given strong pairs ((split, n), (split, m))
    and every other pair at 0; returns its md5."""
    import csv
    import itertools

    strong = {frozenset(p) for p in strong}
    nets = [(s, n) for s in vg.SPLITS for n in range(1, 17)]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=vg.TABLE_COLUMNS, lineterminator="\n")
        w.writeheader()
        for a, b in itertools.combinations(nets, 2):
            hit = frozenset((a, b)) in strong
            w.writerow({"split_a": a[0], "network_a": a[1], "split_b": b[0], "network_b": b[1],
                        "max_overlap": 0.8 if hit else 0.0, "half_a": 1, "half_b": 1,
                        "shared_voxels": 80 if hit else 0, "smaller_half_voxels": 100,
                        "strong": int(hit)})
    return vg.md5_file(path)


def _n_split(groups, pairs):
    A = groups["groups"]["A"]
    return sum((a[1] in A[a[0]]) != (b[1] in A[b[0]]) for a, b in pairs)


def test_joint_draw_keeps_cross_split_pairs_whole(tmp_path):
    """The atlas's case: receptor n overlaps genetics n strongly, for every n.
    The joint draw puts each such pair in the same group; the per-split draw
    would split some of them."""
    import hashlib
    import itertools

    pairs = [(("receptor", n), ("genetics", n)) for n in range(1, 17)]
    table = str(tmp_path / "t.csv")
    md5 = _write_table(table, pairs)
    g = vg.draw_groups(table, md5)
    assert g["draw"] == "joint" and not g["joint"]["fallback"]
    assert g["groups"]["A"]["receptor"] == g["groups"]["A"]["genetics"]
    assert _n_split(g, pairs) == 0 and g["joint"]["strong_pairs_split"] == 0
    assert g["joint"]["choices_kept"] == 12870 and g["joint"]["choices_total"] == 12870 ** 2
    assert len(g["joint"]["clusters"]) == 16
    assert g["excluded"] == {"V11a": {"receptor": [], "genetics": []},
                             "V11b": {"receptor": [], "genetics": []}}
    for run in ("V11a", "V11b"):
        assert g["decisive_networks"][run] == g["held_out"][run]
    # the pick, written out independently: the kept pairs are (c, c) in
    # lexicographic order, so the h-th kept pair is the h-th choice of 8 of 16
    h = int(hashlib.sha256(f"{vg.GROUPS_SEED}:joint".encode()).hexdigest(), 16) % 12870
    assert tuple(g["groups"]["A"]["receptor"]) == list(itertools.combinations(range(1, 17), 8))[h]
    assert vg.draw_groups(table, md5) == g                                   # reproducible
    old = vg.draw_groups(table, md5, mode="per_split")                       # the 11 Dec wording
    assert old["draw"] == "per_split" and _n_split(old, pairs) > 0
    with pytest.raises(GroupsError):
        vg.draw_groups(table, md5, mode="both")


def test_joint_draw_keeps_within_and_cross_clusters_together(tmp_path):
    """A chain receptor 1 - receptor 2 - genetics 5: one cluster of three,
    kept whole across the splits."""
    pairs = [(("receptor", 1), ("receptor", 2)), (("receptor", 2), ("genetics", 5))]
    table = str(tmp_path / "t.csv")
    md5 = _write_table(table, pairs)
    g = vg.draw_groups(table, md5)
    A = g["groups"]["A"]
    ins = [1 in A["receptor"], 2 in A["receptor"], 5 in A["genetics"]]
    assert len(set(ins)) == 1 and not g["joint"]["fallback"]
    assert g["joint"]["clusters"] == [["receptor:1", "receptor:2", "genetics:5"]]
    # whole: (C(14,6) or C(14,8)) receptor choices times (C(15,7) or C(15,8)) genetics choices
    assert g["joint"]["choices_kept"] == 3003 * 6435 + 3003 * 6435


def test_joint_draw_falls_back_when_no_choice_keeps_clusters_whole(tmp_path):
    """Genetics 1 overlaps all 16 receptor networks: no 8/8 choice keeps the
    cluster whole, so the joint draw keeps the choices that split the fewest
    strong pairs (8) and flags the held-out networks that overlap a trained one."""
    pairs = [(("genetics", 1), ("receptor", n)) for n in range(1, 17)]
    table = str(tmp_path / "t.csv")
    md5 = _write_table(table, pairs)
    g = vg.draw_groups(table, md5)
    j = g["joint"]
    assert j["fallback"] and j["strong_pairs_split"] == 8 and _n_split(g, pairs) == 8
    assert j["choices_kept"] == 12870 ** 2                                    # every pair splits 8
    for s in vg.SPLITS:
        assert len(g["groups"]["A"][s]) == len(g["groups"]["B"][s]) == 8
    trains = "V11a" if 1 in g["groups"]["A"]["genetics"] else "V11b"
    assert g["excluded"][trains]["receptor"] == g["held_out"][trains]["receptor"]


def test_committed_groups_file_is_the_joint_draw_of_the_posted_table():
    """configs/phase1b/v11_groups.json, which V11a/V11b read by default, is
    exactly the joint draw of the overlap table posted on 12 Dec (md5
    f5446e0c4bfed11b37b9432d81b85513) with the fixed seed."""
    from neurocausalpfn.experiments.registry import V11_GROUPS_FILE

    path = vg.resolve_groups_file(V11_GROUPS_FILE)
    table = os.path.join(os.path.dirname(path), "v11_overlap_table.csv")
    assert vg.md5_file(table) == "f5446e0c4bfed11b37b9432d81b85513"
    g = vg.load_groups(path)
    assert g == json.loads(json.dumps(vg.draw_groups(table, "f5446e0c4bfed11b37b9432d81b85513")))
    assert g["draw"] == "joint" and g["seed"] == vg.GROUPS_SEED
    assert g["n_strong_pairs"] == 16 and g["joint"]["strong_pairs_split"] == 0
    assert g["groups"]["A"]["receptor"] == g["groups"]["A"]["genetics"]
    assert all(not v for run in g["excluded"].values() for v in run.values())



def test_committed_groups_file_has_the_same_bytes_on_every_platform(tmp_path):
    """Both committed files are read by md5: they carry "\n" line ends only
    (.gitattributes: no conversion on checkout), and a fresh write of the
    draw is byte-identical to the committed groups file."""
    from neurocausalpfn.experiments.registry import V11_GROUPS_FILE

    path = vg.resolve_groups_file(V11_GROUPS_FILE)
    table = os.path.join(os.path.dirname(path), "v11_overlap_table.csv")
    for f in (path, table):
        assert b"\r" not in open(f, "rb").read()
    fresh = str(tmp_path / "g.json")
    vg.write_groups(vg.draw_groups(table, "f5446e0c4bfed11b37b9432d81b85513"), fresh)
    assert vg.md5_file(fresh) == vg.md5_file(path)
